use super::*;
use anyhow::bail;

pub struct Builder {
    src: Option<Weights>,
    pub params: Weights,
    pub device: Device,
    pub train: bool,
}

impl Builder {
    pub fn fresh(&self) -> bool {
        self.src.is_none()
    }
    pub fn new(src: Option<Weights>, device: Device, train: bool) -> Self {
        Self {
            src,
            params: Weights::new(),
            device,
            train,
        }
    }
    pub fn param(
        &mut self,
        key: &str,
        shape: &[i64],
        init: impl FnOnce(Device) -> Tensor,
    ) -> Result<Tensor> {
        let tensor = if let Some(src) = &mut self.src {
            let Some(t) = src.remove(key) else {
                bail!("missing model parameter {key}")
            };
            ensure!(
                t.size() == shape,
                "{key} shape {:?}, expected {shape:?}",
                t.size()
            );
            t.to_kind(Kind::Float).to_device(self.device)
        } else {
            init(self.device)
        };
        if self.train {
            let _ = tensor.set_requires_grad(true);
            self.params.insert(key.into(), tensor.shallow_clone());
        }
        Ok(tensor)
    }
    pub fn constant(&mut self, key: &str, shape: &[i64], value: f64) -> Result<Tensor> {
        self.param(key, shape, |d| Tensor::full(shape, value, (Kind::Float, d)))
    }
    pub fn normal(&mut self, key: &str, shape: &[i64], std: f64) -> Result<Tensor> {
        self.param(key, shape, |d| Tensor::randn(shape, (Kind::Float, d)) * std)
    }
    fn uniform(&mut self, key: &str, shape: &[i64], limit: f64) -> Result<Tensor> {
        self.param(key, shape, |d| {
            Tensor::empty(shape, (Kind::Float, d)).uniform_(-limit, limit)
        })
    }
    pub fn linear(&mut self, path: &str, input: i64, output: i64, bias: bool) -> Result<Layer> {
        self.layer(path, &[output, input], bias.then_some(output), false)
    }
    pub fn conv(
        &mut self,
        path: &str,
        input: i64,
        output: i64,
        kernel: i64,
        normalized: bool,
    ) -> Result<Layer> {
        self.layer(path, &[output, input, kernel], Some(output), normalized)
    }
    pub fn layer(
        &mut self,
        path: &str,
        shape: &[i64],
        bias: Option<i64>,
        normalized: bool,
    ) -> Result<Layer> {
        let fan_in = shape[1..].iter().product::<i64>() as f64;
        let limit = fan_in.sqrt().recip();
        let plain = format!("{path}.weight");
        let (weight, scale) =
            if normalized && !self.src.as_ref().is_some_and(|s| s.contains_key(&plain)) {
                let v = self.uniform(&format!("{path}.weight_v"), shape, limit)?;
                let mut size = vec![1; shape.len()];
                size[0] = shape[0];
                let g = self.param(&format!("{path}.weight_g"), &size, |_| {
                    v.detach()
                        .flatten(1, -1)
                        .norm_scalaropt_dim(2., [1], true)
                        .view(size.as_slice())
                })?;
                if self.train {
                    (v, Some(g))
                } else {
                    (Tensor::internal_weight_norm(&v, &g, 0), None)
                }
            } else {
                (self.uniform(&plain, shape, limit)?, None)
            };
        let bias = bias
            .map(|n| self.uniform(&format!("{path}.bias"), &[n], limit))
            .transpose()?;
        Ok(Layer {
            weight,
            scale,
            bias,
        })
    }
    pub fn norm(&mut self, path: &str, channels: i64) -> Result<Norm> {
        Ok(Norm {
            gamma: self.constant(&format!("{path}.gamma"), &[channels], 1.)?,
            beta: self.constant(&format!("{path}.beta"), &[channels], 0.)?,
        })
    }
}

/// Weight normalization remains part of the autograd graph in training. In
/// inference the builder folds the magnitude and direction once at load time.
pub struct Layer {
    pub weight: Tensor,
    pub scale: Option<Tensor>,
    pub bias: Option<Tensor>,
}
impl Layer {
    pub fn w(&self) -> Tensor {
        match &self.scale {
            Some(g) => Tensor::internal_weight_norm(&self.weight, g, 0),
            None => self.weight.shallow_clone(),
        }
    }
    pub fn linear(&self, x: &Tensor) -> Tensor {
        x.linear(&self.w(), self.bias.as_ref())
    }
    pub fn apply(&self, x: &Tensor) -> Tensor {
        self.dilated(x, 1)
    }
    pub fn dilated(&self, x: &Tensor, d: i64) -> Tensor {
        self.conv(x, 1, d * (self.weight.size()[2] - 1) / 2, d, 1)
    }
    pub fn conv(&self, x: &Tensor, s: i64, p: i64, d: i64, groups: i64) -> Tensor {
        x.conv1d(&self.w(), self.bias.as_ref(), s, p, d, groups)
    }
    pub fn up(&self, x: &Tensor, stride: i64) -> Tensor {
        let pad = if stride % 2 == 0 {
            (self.weight.size()[2] - stride) / 2
        } else {
            stride / 2 + 1
        };
        x.conv_transpose1d(&self.w(), self.bias.as_ref(), stride, pad, stride % 2, 1, 1)
    }
}

pub struct Norm {
    pub gamma: Tensor,
    pub beta: Tensor,
}
impl Norm {
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.transpose(1, 2)
            .layer_norm(
                self.gamma.size(),
                Some(&self.gamma),
                Some(&self.beta),
                1e-5,
                true,
            )
            .transpose(1, 2)
    }
}

pub fn leaky(x: &Tensor, slope: f64) -> Tensor {
    unsafe extern "C" {
        fn applio_leaky_relu(
            input: *const torch_sys::C_tensor,
            slope: f64,
        ) -> *mut torch_sys::C_tensor;
    }
    // SAFETY: x remains alive throughout the call. A non-null return is
    // a newly allocated ATen tensor whose ownership transfers to tch.
    let ptr = unsafe { applio_leaky_relu(x.as_ptr(), slope) };
    if ptr.is_null() {
        x.where_self(&x.gt(0.), &(x * slope))
    } else {
        unsafe { Tensor::from_ptr(ptr) }
    }
}
