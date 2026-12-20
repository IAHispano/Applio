use super::{
    data::{Batch, Dataset, Hyper, Loader},
    optim::{self, Precision},
};
use crate::{
    checkpoint::Weights,
    model::{self, Config, Synthesizer, Vocoder, discriminator::MultiPeriod},
    spectral::{self, Mel, Scale},
};
use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor};

/// One independent copy of the trainable networks and data cache per device.
pub struct Worker {
    pub generator: Synthesizer,
    pub discriminator: MultiPeriod,
    pub device: Device,
    precision: Precision,
    checkpointing: bool,
    loader: Loader,
    scales: Vec<Mel>,
    graph: Option<Generated>,
}

pub struct Step<'a> {
    pub h: &'a Hyper,
    pub dataset: &'a Dataset,
    pub indices: &'a [usize],
    pub scale: f64,
}

struct Generated {
    real: Tensor,
    fake: Tensor,
    kl: Tensor,
}

#[derive(Default, Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Loss {
    pub discriminator: f64,
    pub adv: f64,
    pub fm: f64,
    pub mel: f64,
    pub kl: f64,
}
impl Loss {
    pub fn total(self) -> f64 {
        self.adv + self.fm + self.mel + self.kl
    }
    pub fn add(&mut self, other: Self, weight: f64) {
        self.discriminator += other.discriminator * weight;
        self.adv += other.adv * weight;
        self.fm += other.fm * weight;
        self.mel += other.mel * weight;
        self.kl += other.kl * weight;
    }
}

fn section(signal: &Tensor, start: &Tensor, size: i64) -> Tensor {
    let idx = (start.unsqueeze(1) + Tensor::arange(size, (Kind::Int64, signal.device())))
        .unsqueeze(1)
        .expand([-1, signal.size()[1], -1], false);
    signal.gather(2, &idx, false)
}
fn kl(zp: &Tensor, logs_q: &Tensor, mean: &Tensor, logs_p: &Tensor, mask: &Tensor) -> Tensor {
    let logs_p = logs_p.to_kind(Kind::Float);
    let kl = &logs_p - logs_q - 0.5 + (zp - mean).square() * (&logs_p * (-2.)).exp() * 0.5;
    (kl * mask).sum(Kind::Float) / mask.sum(Kind::Float)
}

impl Worker {
    pub fn uses_fp16(&self) -> bool {
        self.precision == Precision::Fp16
    }
    pub fn new(
        generator: Synthesizer,
        discriminator: MultiPeriod,
        h: &Hyper,
        device: Device,
        precision: Precision,
        checkpointing: bool,
        cache: bool,
    ) -> Self {
        let scales = if generator.config.vocoder == Vocoder::Refine {
            (0..7)
                .map(|i| {
                    let fft = 32 << i;
                    let sr = h.data.sample_rate;
                    Mel::new(
                        fft,
                        fft / 4,
                        fft,
                        spectral::filters(sr, fft, 5 << i, 0., sr as f64 / 2., Scale::Slaney),
                        device,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            generator,
            discriminator,
            device,
            precision,
            checkpointing,
            loader: Loader::new(h, device, cache),
            scales,
            graph: None,
        }
    }

    pub fn replica(&self, cfg: Config, h: &Hyper, device: Device, cache: bool) -> Result<Self> {
        let copy = |p: &Weights| {
            p.iter()
                .map(|(k, t)| (k.clone(), t.detach().to_device(device)))
                .collect()
        };
        let g = Synthesizer::new(
            cfg.clone(),
            Some(copy(&self.generator.params)),
            device,
            true,
        )?;
        let d = MultiPeriod::new(cfg.vocoder, Some(copy(&self.discriminator.params)), device)?;
        Ok(Self::new(
            g,
            d,
            h,
            device,
            self.precision,
            self.checkpointing,
            cache,
        ))
    }

    fn forward(&self, batch: Batch, h: &Hyper) -> Result<Generated> {
        let model = &self.generator;
        let hop = h.data.hop_length;
        let frames = h.train.segment_size / hop;
        let mask = model::mask(&batch.lengths, batch.width);
        let (mean, lp, zp, lq, real, fake) = self.precision.autocast(|| {
            let g = model.speaker(&batch.speakers);
            let (mean, lp) = model
                .text
                .forward(&batch.phone, Some(&batch.pitch), &mask, true);
            let (z, _, lq) = model
                .posterior
                .as_ref()
                .unwrap()
                .forward(&batch.spec, &mask, &g);
            let zp = model.flow.forward(&z, &mask, &g, false);
            let available = (&batch.lengths - frames + 1).clamp_min(1);
            let start = (available
                * Tensor::rand(batch.lengths.size(), (Kind::Float, self.device)))
            .to_kind(Kind::Int64);
            let latent = section(&z, &start, frames);
            let f0 = section(&batch.hz.unsqueeze(1), &start, frames).squeeze_dim(1);
            let real = section(&batch.wave, &(start * hop), h.train.segment_size);
            let fake = model.decoder.forward(&latent, Some(&f0), &g);
            (mean, lp, zp, lq, real, fake.to_kind(Kind::Float))
        });
        ensure!(
            real.size() == fake.size(),
            "decoder yielded {:?}, expected {:?}",
            fake.size(),
            real.size()
        );
        let kl = kl(&zp, &lq, &mean, &lp, &mask) * h.train.c_kl;
        Ok(Generated { real, fake, kl })
    }

    fn mel_loss(&self, real: &Tensor, fake: &Tensor, h: &Hyper) -> Tensor {
        let difference = |mel: &Mel, center| {
            let transform = |y: &Tensor| mel.log(&mel.magnitude(&y.squeeze_dim(1), center, 1e-6));
            (transform(real) - transform(fake)).abs().mean(Kind::Float)
        };
        if self.scales.is_empty() {
            difference(&self.loader.mel, false) * h.train.c_mel
        } else {
            self.scales
                .iter()
                .map(|mel| difference(mel, true))
                .reduce(|a, b| a + b)
                .unwrap()
                * (h.train.c_mel / (3. * std::f64::consts::LN_10))
        }
    }

    pub fn discriminator_grad(&mut self, step: &Step) -> Result<Loss> {
        optim::zero(&mut self.discriminator.params);
        optim::trainable(&self.discriminator.params, true);
        self.graph = None;
        let size = if self.checkpointing {
            1
        } else {
            step.indices.len()
        };
        let mut total = Tensor::zeros([], (Kind::Float, self.device));
        for ids in step.indices.chunks(size) {
            let ratio = ids.len() as f64 / step.indices.len() as f64;
            let batch = self.loader.batch(step.dataset, ids, step.h)?;
            let out = if self.checkpointing {
                tch::no_grad(|| self.forward(batch, step.h))?
            } else {
                self.forward(batch, step.h)?
            };
            // These discriminators have no cross-example normalization.
            // Combine real and detached audio in one convolution per layer.
            let paired = Tensor::cat(&[&out.real, &out.fake.detach()], 0);
            // Each branch has its own parameters. Release its activations
            // immediately instead of retaining nine graphs at once.
            for branch in &self.discriminator.branches {
                let loss = self
                    .precision
                    .autocast(|| branch.forward(&paired).paired_loss());
                total += loss.detach() * ratio;
                (loss * (step.scale * ratio)).backward();
            }
            if !self.checkpointing {
                self.graph = Some(out);
            }
        }
        Ok(Loss {
            discriminator: total.double_value(&[]),
            ..Default::default()
        })
    }

    fn backward_generator(&self, out: Generated, h: &Hyper, scale: f64) -> Tensor {
        let mut adv = Tensor::zeros([], (Kind::Float, self.device));
        let mut fm = Tensor::zeros([], (Kind::Float, self.device));
        let bridge = out.fake.detach().set_requires_grad(true);
        for branch in &self.discriminator.branches {
            let (a, f) = self.precision.autocast(|| {
                let reference = branch.forward(&out.real);
                let response = branch.forward(&bridge);
                (response.adversarial(true), response.matching(&reference))
            });
            adv += a.detach();
            fm += f.detach();
            ((a + f) * scale).backward();
        }
        let mel = self.mel_loss(&out.real, &out.fake, h);
        let losses = Tensor::stack(&[adv, fm, mel.detach(), out.kl.detach()], 0);
        // Uphold the chain rule at the waveform while bounding peak VRAM.
        let disc_grad = (out.fake * bridge.grad().detach()).sum(Kind::Float);
        (disc_grad + (mel + out.kl) * scale).backward();
        losses
    }

    pub fn generator_grad(&mut self, step: &Step) -> Result<Loss> {
        optim::zero(&mut self.generator.params);
        optim::trainable(&self.discriminator.params, false);
        let mut totals = Tensor::zeros([4], (Kind::Float, self.device));
        let size = if self.checkpointing {
            1
        } else {
            step.indices.len()
        };
        for ids in step.indices.chunks(size) {
            let ratio = ids.len() as f64 / step.indices.len() as f64;
            let scale = ratio * step.scale;
            // Under checkpointing (or after an overflow), replay the same
            // seeded forward pass only after the discriminator update.
            let out = if let Some(out) = self.graph.take() {
                out
            } else {
                let batch = self.loader.batch(step.dataset, ids, step.h)?;
                self.forward(batch, step.h)?
            };
            totals += self.backward_generator(out, step.h, scale) * ratio;
        }
        let v = Vec::<f64>::try_from(totals.to_device(Device::Cpu))?;
        Ok(Loss {
            adv: v[0],
            fm: v[1],
            mel: v[2],
            kl: v[3],
            discriminator: 0.,
        })
    }
}

#[cfg(test)]
mod parity;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn per_example_slices() {
        let x = Tensor::arange(24, (Kind::Int64, Device::Cpu)).view([2, 2, 6]);
        let y = section(&x, &Tensor::from_slice(&[0i64, 3]), 3);
        assert!(y.equal(
            &Tensor::from_slice(&[0i64, 1, 2, 6, 7, 8, 15, 16, 17, 21, 22, 23]).view([2, 2, 3])
        ));
    }
    #[test]
    fn kl_masks_padding() {
        let z = Tensor::from_slice(&[1f32, 1., 2., 9.]).view([1, 2, 2]);
        let mask = Tensor::from_slice(&[1f32, 0.]).view([1, 1, 2]);
        let zeros = z.zeros_like();
        assert_eq!(kl(&z, &zeros, &zeros, &zeros, &mask).double_value(&[]), 1.5);
    }
}
