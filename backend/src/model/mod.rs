//! RVC generators shared by offline conversion, streaming, and training.
mod config;
mod encoder;
pub(crate) mod layers;
mod vocoder;
use crate::checkpoint::{self, Weights};
use anyhow::{Result, ensure};
pub use config::{Config, ModelConfig, Vocoder, sample_rate};
use layers::Builder;
use tch::{Device, Kind, Tensor};
pub(crate) use vocoder::decimation_kernel;

pub enum Decoder {
    Hifi(vocoder::Hifi),
    Refine(vocoder::Refine),
}
impl Decoder {
    pub fn forward(&self, z: &Tensor, f0: Option<&Tensor>, g: &Tensor) -> Tensor {
        match self {
            Self::Hifi(net) => net.forward(z, f0, g),
            Self::Refine(net) => net.forward(z, f0.expect("RefineGAN requires f0"), g),
        }
    }
}

pub struct Synthesizer {
    pub config: Config,
    pub text: encoder::TextEncoder,
    pub flow: encoder::Flow,
    pub posterior: Option<encoder::Posterior>,
    pub decoder: Decoder,
    speakers: Tensor,
    pub params: Weights,
}

pub fn mask(lengths: &Tensor, n: i64) -> Tensor {
    Tensor::arange(n, (Kind::Int64, lengths.device()))
        .unsqueeze(0)
        .lt_tensor(&lengths.unsqueeze(-1))
        .unsqueeze(1)
        .to_kind(Kind::Float)
}

impl Synthesizer {
    pub fn load(path: impl AsRef<std::path::Path>, device: Device) -> Result<Self> {
        let ck = checkpoint::load(path, Device::Cpu)?;
        Self::new(
            Config::from_checkpoint(&ck)?,
            Some(ck.weights),
            device,
            false,
        )
    }
    pub fn new(config: Config, src: Option<Weights>, device: Device, train: bool) -> Result<Self> {
        config.validate()?;
        let m = &config.model;
        let mut b = Builder::new(src, device, train);
        let text = encoder::TextEncoder::new(&mut b, &config)?;
        let decoder = match config.vocoder {
            Vocoder::Hifi | Vocoder::Mrf => Decoder::Hifi(vocoder::Hifi::new(&mut b, &config)?),
            Vocoder::Refine => Decoder::Refine(vocoder::Refine::new(&mut b, &config)?),
        };
        let posterior = if train {
            Some(encoder::Posterior::new(&mut b, &config)?)
        } else {
            None
        };
        let flow = encoder::Flow::new(&mut b, m)?;
        let speakers = b.normal("emb_g.weight", &[m.spk_embed_dim, m.gin_channels], 1.)?;
        Ok(Self {
            config,
            text,
            flow,
            posterior,
            decoder,
            speakers,
            params: b.params,
        })
    }
    pub fn speaker(&self, ids: &Tensor) -> Tensor {
        Tensor::embedding(&self.speakers, ids, -1, false, false).unsqueeze(-1)
    }
    pub fn infer(
        &self,
        phone: &Tensor,
        coarse: Option<&Tensor>,
        hz: Option<&Tensor>,
        sid: i64,
        skip: i64,
    ) -> Result<Tensor> {
        let _guard = tch::no_grad_guard();
        let (latent, f0, g) = self.latent(phone, coarse, hz, sid, skip)?;
        Ok(self.decoder.forward(&latent, f0.as_ref(), &g))
    }
    pub(crate) fn latent(
        &self,
        phone: &Tensor,
        coarse: Option<&Tensor>,
        hz: Option<&Tensor>,
        sid: i64,
        skip: i64,
    ) -> Result<(Tensor, Option<Tensor>, Tensor)> {
        let (b, n, d) = phone.size3()?;
        ensure!(
            b == 1 && d == self.config.model.text_enc_hidden_dim && (0..n).contains(&skip),
            "invalid feature dimensions or crop"
        );
        ensure!(
            (0..self.config.model.spk_embed_dim).contains(&sid),
            "speaker ID {sid} out of range"
        );
        if self.config.f0 {
            ensure!(
                coarse.is_some_and(|t| t.size() == [1, n])
                    && hz.is_some_and(|t| t.size() == [1, n]),
                "pitch frames must match phone frames"
            );
        }
        let _guard = tch::no_grad_guard();
        let mask = Tensor::ones([1, 1, n], (Kind::Float, phone.device()));
        let g = self.speakers.narrow(0, sid, 1).unsqueeze(-1);
        let (mean, log) = self.text.forward(phone, coarse, &mask, false);
        let z = (&mean + log.exp() * mean.randn_like() * 0.66666).narrow(2, skip, n - skip);
        let mask = mask.narrow(2, skip, n - skip);
        let latent = self.flow.forward(&z, &mask, &g, true);
        let f0 = hz.map(|v| v.narrow(1, skip, n - skip));
        Ok((latent, f0, g))
    }
}
pub mod discriminator;
pub(crate) mod frozen;
