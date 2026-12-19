//! Extract fixed inference weights once. Models own their tensors directly,
//! with no per-frame parameter name resolution.
use super::{Device, Kind, Tensor, Weights, layers::Layer};
use anyhow::{Context, Result, ensure};

pub struct Frozen {
    pub values: Weights,
    pub device: Device,
}
impl Frozen {
    pub fn take(&mut self, key: &str) -> Result<Tensor> {
        Ok(self
            .values
            .remove(key)
            .with_context(|| format!("missing parameter {key}"))?
            .to_kind(Kind::Float)
            .to_device(self.device))
    }
    pub fn layer(&mut self, name: &str) -> Result<Layer> {
        let weight = if self.values.contains_key(&format!("{name}.weight_g")) {
            let g = self.take(&format!("{name}.weight_g"))?;
            let v = self.take(&format!("{name}.weight_v"))?;
            let dim = if name.ends_with("pos_conv_embed.conv") {
                2
            } else {
                0
            };
            Tensor::f_internal_weight_norm(&v, &g, dim)?
        } else {
            self.take(&format!("{name}.weight"))?
        };
        let key = format!("{name}.bias");
        let bias = if self.values.contains_key(&key) {
            Some(self.take(&key)?)
        } else {
            None
        };
        Ok(Layer {
            weight,
            bias,
            scale: None,
        })
    }
    pub fn norm(&mut self, name: &str, eps: f64) -> Result<Affine> {
        let weight = self.take(&format!("{name}.weight"))?;
        let bias = self.take(&format!("{name}.bias"))?;
        ensure!(
            weight.dim() == 1 && bias.size() == weight.size(),
            "invalid normalization parameters {name}"
        );
        Ok(Affine { weight, bias, eps })
    }
    pub fn bn(&mut self, name: &str, eps: f64) -> Result<BatchNorm> {
        Ok(BatchNorm {
            affine: self.norm(name, eps)?,
            mean: self.take(&format!("{name}.running_mean"))?,
            var: self.take(&format!("{name}.running_var"))?,
        })
    }
}
pub struct Affine {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}
impl Affine {
    pub fn norm(&self, x: &Tensor) -> Tensor {
        x.layer_norm(
            self.weight.size(),
            Some(&self.weight),
            Some(&self.bias),
            self.eps,
            true,
        )
    }
    pub fn group(&self, x: &Tensor, groups: i64) -> Tensor {
        x.group_norm(groups, Some(&self.weight), Some(&self.bias), self.eps, true)
    }
}
pub struct BatchNorm {
    affine: Affine,
    mean: Tensor,
    var: Tensor,
}
impl BatchNorm {
    pub fn norm(&self, x: &Tensor) -> Tensor {
        x.batch_norm(
            Some(&self.affine.weight),
            Some(&self.affine.bias),
            Some(&self.mean),
            Some(&self.var),
            false,
            0.1,
            self.affine.eps,
            true,
        )
    }
}
