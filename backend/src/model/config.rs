use super::*;
use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, Default, PartialEq, Eq)]
pub enum Vocoder {
    #[default]
    #[serde(rename = "HiFi-GAN")]
    Hifi,
    #[serde(rename = "MRF HiFi-GAN")]
    Mrf,
    #[serde(rename = "RefineGAN")]
    Refine,
}

impl std::str::FromStr for Vocoder {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "hi-fi-gan" | "hifi-gan" | "hifigan" => Ok(Self::Hifi),
            "mrf hifi-gan" | "mrf" => Ok(Self::Mrf),
            "refinegan" => Ok(Self::Refine),
            _ => Err(format!("unknown vocoder {s}")),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelConfig {
    pub inter_channels: i64,
    pub hidden_channels: i64,
    pub filter_channels: i64,
    pub text_enc_hidden_dim: i64,
    pub n_heads: i64,
    pub n_layers: usize,
    pub kernel_size: i64,
    pub p_dropout: f64,
    pub resblock: String,
    pub resblock_kernel_sizes: Vec<i64>,
    pub resblock_dilation_sizes: Vec<Vec<i64>>,
    pub upsample_rates: Vec<i64>,
    pub upsample_initial_channel: i64,
    pub upsample_kernel_sizes: Vec<i64>,
    pub gin_channels: i64,
    pub spk_embed_dim: i64,
    #[serde(default)]
    pub use_spectral_norm: bool,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub model: ModelConfig,
    pub sr: i64,
    pub spec_channels: i64,
    pub f0: bool,
    pub vocoder: Vocoder,
}

pub fn sample_rate(v: &Value) -> Result<i64> {
    if let Some(sr) = v.as_i64() {
        return Ok(sr);
    }
    let s = v
        .as_str()
        .context("missing sample rate")?
        .trim()
        .to_lowercase();
    if let Some(s) = s.strip_suffix('k') {
        let k: f64 = s.parse()?;
        Ok((k * 1000.).round() as i64)
    } else {
        Ok(s.parse()?)
    }
}

impl Config {
    pub fn from_checkpoint(ck: &checkpoint::Checkpoint) -> Result<Self> {
        let meta = &ck.meta;
        let c = meta["config"].as_array().context(
            "missing RVC config; use an exported voice model, not a G/D training checkpoint",
        )?;
        ensure!(c.len() >= 18, "incomplete RVC model config");
        let (speakers, gin) = ck
            .weights
            .get("emb_g.weight")
            .context("missing speaker embedding")?
            .size2()?;
        let (_, channels) = ck
            .weights
            .get("enc_p.emb_phone.weight")
            .context("missing phone embedding")?
            .size2()?;
        let model = serde_json::from_value(json!({
            "inter_channels":c[2],"hidden_channels":c[3],"filter_channels":c[4],
            "text_enc_hidden_dim":channels,"n_heads":c[5],"n_layers":c[6],"kernel_size":c[7],"p_dropout":c[8],
            "resblock":c[9].as_str().unwrap_or("1"),"resblock_kernel_sizes":c[10],"resblock_dilation_sizes":c[11],
            "upsample_rates":c[12],"upsample_initial_channel":c[13],"upsample_kernel_sizes":c[14],
            "spk_embed_dim":speakers,"gin_channels":gin
        }))?;
        let f0 = meta["f0"]
            .as_bool()
            .or_else(|| meta["f0"].as_i64().map(|n| n != 0))
            .unwrap_or_else(|| ck.weights.contains_key("enc_p.emb_pitch.weight"));
        let vocoder = meta["vocoder"]
            .as_str()
            .unwrap_or("HiFi-GAN")
            .parse()
            .map_err(anyhow::Error::msg)?;
        let config = Self {
            model,
            sr: sample_rate(&c[17])?,
            spec_channels: c[0].as_i64().context("invalid spectrogram size")?,
            f0,
            vocoder,
        };
        config.validate()?;
        Ok(config)
    }
    pub fn as_array(&self) -> Value {
        let m = &self.model;
        json!([
            self.spec_channels,
            32,
            m.inter_channels,
            m.hidden_channels,
            m.filter_channels,
            m.n_heads,
            m.n_layers,
            m.kernel_size,
            m.p_dropout,
            m.resblock,
            m.resblock_kernel_sizes,
            m.resblock_dilation_sizes,
            m.upsample_rates,
            m.upsample_initial_channel,
            m.upsample_kernel_sizes,
            m.spk_embed_dim,
            m.gin_channels,
            self.sr
        ])
    }
    pub fn hop(&self) -> i64 {
        self.model.upsample_rates.iter().product()
    }
    pub fn validate(&self) -> Result<()> {
        let m = &self.model;
        ensure!(
            (8000..=96000).contains(&self.sr) && (1..=4097).contains(&self.spec_channels),
            "invalid audio dimensions"
        );
        ensure!(
            (1..=32).contains(&m.n_heads)
                && (1..=32).contains(&m.n_layers)
                && (2..=1024).contains(&m.hidden_channels)
                && m.hidden_channels % m.n_heads == 0
                && (2..=1024).contains(&m.inter_channels)
                && m.inter_channels % 2 == 0
                && (1..=4096).contains(&m.filter_channels)
                && (1..=2048).contains(&m.text_enc_hidden_dim)
                && (1..=1024).contains(&m.gin_channels)
                && (1..=65536).contains(&m.spk_embed_dim)
                && (0.0..1.0).contains(&m.p_dropout)
                && (1..=31).contains(&m.kernel_size)
                && m.kernel_size % 2 == 1,
            "invalid encoder config"
        );
        let n = m.upsample_rates.len();
        ensure!(
            (1..=6).contains(&n)
                && n == m.upsample_kernel_sizes.len()
                && (1 << n..=2048).contains(&m.upsample_initial_channel)
                && m.upsample_rates
                    .iter()
                    .zip(&m.upsample_kernel_sizes)
                    .all(|(&u, &k)| {
                        (1..=64).contains(&u)
                            && (u..=128).contains(&k)
                            && (if u % 2 == 1 {
                                k == u * 2
                            } else {
                                (k - u) % 2 == 0
                            })
                    })
                && self.hop() == self.sr / 100,
            "upsampling must yield one 10 ms frame"
        );
        ensure!(
            (1..=8).contains(&m.resblock_kernel_sizes.len())
                && m.resblock_kernel_sizes.len() == m.resblock_dilation_sizes.len()
                && m.resblock_kernel_sizes
                    .iter()
                    .all(|&k| (1..=63).contains(&k) && k % 2 == 1)
                && m.resblock_dilation_sizes
                    .iter()
                    .all(|ds| (1..=12).contains(&ds.len())
                        && ds.iter().all(|d| (1..=64).contains(d))),
            "invalid residual block config"
        );
        if !self.f0 && self.vocoder != Vocoder::Hifi {
            bail!("this vocoder requires pitch guidance")
        }
        if self.vocoder == Vocoder::Refine {
            ensure!(
                n == 4 && m.gin_channels == 256,
                "RefineGAN requires 4 upsample stages and 256 conditioning channels"
            );
        }
        Ok(())
    }
}
