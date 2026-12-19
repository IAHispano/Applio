use super::data::Schedule;
use crate::checkpoint::Weights;
use anyhow::{Context, Result, ensure};
use std::ffi::c_void;
use tch::{Kind, Tensor};

#[repr(C)]
struct AdamParameter {
    weight: *const c_void,
    first: *const c_void,
    second: *const c_void,
}

unsafe extern "C" {
    fn applio_adamw(
        params: *const AdamParameter,
        count: usize,
        step: f64,
        lr: f64,
        b1: f64,
        b2: f64,
        eps: f64,
        scale: f64,
    ) -> f64;
}

pub use crate::runtime::Precision;
/// Back off and retry the same minibatch on FP16 overflow. This also keeps
/// tiny datasets from finishing their first epoch without a parameter update.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Scaler {
    pub scale: f64,
    pub successes: u32,
}
impl Scaler {
    pub fn new(precision: Precision) -> Self {
        Self {
            scale: if precision == Precision::Fp16 {
                65536.
            } else {
                1.
            },
            successes: 0,
        }
    }
    pub fn reduce(&mut self, precision: Precision) -> Result<()> {
        ensure!(
            precision == Precision::Fp16 && self.scale > 1. / 1024.,
            "non-finite gradient, reduce the learning rate or check the dataset and pretrained weights"
        );
        self.scale *= 0.5;
        self.successes = 0;
        Ok(())
    }
    pub fn success(&mut self, precision: Precision) {
        if precision == Precision::Fp16 {
            self.successes += 1;
            if self.successes >= 2000 {
                self.scale = (self.scale * 2.).min(16777216.);
                self.successes = 0;
            }
        }
    }
}

pub fn trainable(params: &Weights, active: bool) {
    for p in params.values() {
        let _ = p.set_requires_grad(active);
    }
}
pub fn zero(params: &mut Weights) {
    for p in params.values_mut() {
        p.zero_grad();
    }
}

/// AdamW with named moments so a resume cannot silently associate a tensor
/// with a different layer when model construction order changes.
pub struct Adam {
    pub state: Weights,
    pub steps: u64,
    pub betas: [f64; 2],
    pub eps: f64,
}
impl Adam {
    pub fn new(
        params: &Weights,
        schedule: &Schedule,
        mut saved: Weights,
        steps: u64,
    ) -> Result<Self> {
        let mut state = Weights::new();
        let fresh = saved.is_empty();
        for (name, p) in params {
            for prefix in ["m", "v"] {
                let key = format!("{prefix}.{name}");
                let val = if fresh {
                    p.zeros_like()
                } else {
                    let t = saved
                        .remove(&key)
                        .with_context(|| format!("missing optimizer state {key}"))?;
                    ensure!(t.size() == p.size(), "optimizer shape mismatch for {key}");
                    t.to_device(p.device()).to_kind(Kind::Float)
                };
                state.insert(key, val);
            }
        }
        ensure!(saved.is_empty(), "unexpected optimizer weights");
        Ok(Self {
            state,
            steps: if fresh { 0 } else { steps },
            betas: schedule.betas,
            eps: schedule.eps,
        })
    }
    /// Return the unscaled global gradient norm. A non-finite result leaves
    /// weights, moments and the optimizer step untouched.
    pub fn step(&mut self, params: &mut Weights, lr: f64, scale: f64) -> Result<f64> {
        let _guard = tch::no_grad_guard();
        // ATen stores its CUDA step scalar in float32.
        if self.steps < (1 << 24)
            && params
                .values()
                .next()
                .is_some_and(|p| crate::runtime::nvidia(p.device()))
            && std::env::var_os("APPLIO_DISABLE_FUSED_ADAMW").is_none()
        {
            let group: Vec<_> = params
                .iter()
                .map(|(key, p)| AdamParameter {
                    weight: p.as_ptr().cast(),
                    first: self.state[&format!("m.{key}")].as_ptr().cast(),
                    second: self.state[&format!("v.{key}")].as_ptr().cast(),
                })
                .collect();
            // The maps own all tensor handles throughout the synchronous call.
            // Never retry on an ATen error, as some tensors may have changed.
            let norm = unsafe {
                applio_adamw(
                    group.as_ptr(),
                    group.len(),
                    (self.steps + 1) as f64,
                    lr,
                    self.betas[0],
                    self.betas[1],
                    self.eps,
                    scale,
                )
            };
            ensure!(norm != -1., "training graph produced no gradients");
            ensure!(norm != -2., "CUDA AdamW failed");
            if norm.is_finite() {
                self.steps += 1;
            }
            return Ok(norm);
        }
        let norms: Vec<_> = params
            .values()
            .map(Tensor::grad)
            .filter(Tensor::defined)
            .map(|g| g.norm())
            .collect();
        ensure!(!norms.is_empty(), "training graph produced no gradients");
        let norm = Tensor::stack(&norms, 0).norm().double_value(&[]) / scale;
        if !norm.is_finite() {
            return Ok(norm);
        }
        self.steps += 1;
        let [b1, b2] = self.betas;
        let t = self.steps as f64;
        let step_size = lr / (1. - b1.powf(t));
        let correction = (1. - b2.powf(t)).sqrt();
        for (key, p) in params {
            let g = p.grad();
            if !g.defined() {
                continue;
            }
            let g = if scale == 1. { g } else { g / scale };
            let m = self
                .state
                .get_mut(&format!("m.{key}"))
                .unwrap()
                .lerp_(&g, 1. - b1);
            let v = self.state.get_mut(&format!("v.{key}")).unwrap();
            let _ = v.g_mul_scalar_(b2);
            let _ = v.g_add_(&(g.square() * (1. - b2)));
            let denom = v.sqrt() / correction + self.eps;
            let _ = p.g_mul_scalar_(1. - lr * 0.01);
            let _ = p.g_add_(&(m / denom * (-step_size)));
        }
        Ok(norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gpu_adamw_matches_portable_after_resume_and_overflow() -> Result<()> {
        if !tch::Cuda::is_available() {
            return Ok(());
        }
        let h: super::super::data::Hyper = serde_json::from_value(super::super::template(40000)?)?;
        let run = |device| -> Result<_> {
            let p = Tensor::from_slice(&[0.5f32, -2., 1.])
                .to_device(device)
                .set_requires_grad(true);
            let mut params = Weights::from([
                ("w".into(), p.shallow_clone()),
                ("unused".into(), p.ones_like()),
            ]);
            let mut adam = Adam::new(&params, &h.train, Weights::new(), 0)?;
            let mut norms = Vec::new();
            for scale in [1., 65536., 0.5, 256.] {
                zero(&mut params);
                (p.square().sum(Kind::Float) * scale).backward();
                norms.push(adam.step(&mut params, 0.002, scale)?);
                adam = Adam::new(&params, &h.train, adam.state, adam.steps)?;
            }
            zero(&mut params);
            let before = p.copy();
            let m = adam.state["m.w"].copy();
            let v = adam.state["v.w"].copy();
            (p.sum(Kind::Float) * f64::INFINITY).backward();
            assert!(!adam.step(&mut params, 0.002, 256.)?.is_finite());
            assert_eq!(adam.steps, 4);
            assert!(p.equal(&before) && m.equal(&adam.state["m.w"]) && v.equal(&adam.state["v.w"]));
            assert!(params["unused"].equal(&p.ones_like()));
            assert_eq!(adam.state["m.unused"].abs().max().double_value(&[]), 0.);
            Ok((
                Tensor::from_slice(&norms),
                Tensor::cat(&[p, m, v], 0).to_device(tch::Device::Cpu),
            ))
        };
        let (norm, state) = run(tch::Device::Cpu)?;
        let (gpu_norm, gpu_state) = run(tch::Device::Cuda(0))?;
        assert!(gpu_norm.allclose(&norm, 1e-6, 1e-6, false));
        assert!(gpu_state.allclose(&state, 1e-6, 1e-6, false));
        Ok(())
    }

    #[test]
    fn adamw_and_nonfinite() -> Result<()> {
        let h: super::super::data::Hyper = serde_json::from_value(super::super::template(40000)?)?;
        let p = Tensor::from_slice(&[0.5f32, -2.]).set_requires_grad(true);
        let mut params = Weights::from([("w".to_string(), p.shallow_clone())]);
        let mut adam = Adam::new(&params, &h.train, Weights::new(), 0)?;
        (p.square().sum(Kind::Float) * 4.).backward();
        let norm = adam.step(&mut params, 0.01, 4.)?;
        assert!((norm - 17f64.sqrt()).abs() < 1e-6);
        assert!(p.allclose(
            &Tensor::from_slice(&[0.48995f32, -1.9898]),
            1e-6,
            1e-6,
            false
        ));
        zero(&mut params);
        let before = p.copy();
        (p.sum(Kind::Float) * f64::NAN).backward();
        assert!(!adam.step(&mut params, 0.01, 1.)?.is_finite());
        assert_eq!(adam.steps, 1);
        assert!(p.equal(&before));
        Ok(())
    }
}
