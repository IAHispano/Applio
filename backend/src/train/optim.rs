use super::data::Schedule;
use crate::checkpoint::Weights;
use anyhow::{Context, Result, ensure};
use tch::{Kind, Tensor};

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
        eprintln!("Retrying with loss scale {}", self.scale);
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
