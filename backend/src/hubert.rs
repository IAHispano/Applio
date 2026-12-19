//! HuBERT / ContentVec feature extraction, accepting Hugging Face model folders.
use crate::{
    checkpoint,
    model::{
        frozen::{Affine, Frozen},
        layers::Layer,
    },
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::Path;
use tch::{Device, Tensor};

#[derive(Deserialize)]
struct Config {
    conv_stride: Vec<i64>,
    hidden_size: i64,
    num_attention_heads: i64,
    num_hidden_layers: usize,
    num_conv_pos_embedding_groups: i64,
    #[serde(default)]
    do_stable_layer_norm: bool,
    #[serde(default)]
    feat_extract_norm: String,
    #[serde(default = "eps")]
    layer_norm_eps: f64,
}
fn eps() -> f64 {
    1e-5
}

struct Attention {
    q: Layer,
    k: Layer,
    v: Layer,
    out: Layer,
    n1: Affine,
    n2: Affine,
    fc1: Layer,
    fc2: Layer,
}
impl Attention {
    fn new(w: &mut Frozen, i: usize, eps: f64) -> Result<Self> {
        let p = format!("encoder.layers.{i}");
        let a = format!("{p}.attention");
        Ok(Self {
            q: w.layer(&format!("{a}.q_proj"))?,
            k: w.layer(&format!("{a}.k_proj"))?,
            v: w.layer(&format!("{a}.v_proj"))?,
            out: w.layer(&format!("{a}.out_proj"))?,
            n1: w.norm(&format!("{p}.layer_norm"), eps)?,
            n2: w.norm(&format!("{p}.final_layer_norm"), eps)?,
            fc1: w.layer(&format!("{p}.feed_forward.intermediate_dense"))?,
            fc2: w.layer(&format!("{p}.feed_forward.output_dense"))?,
        })
    }
    fn forward(&self, x: &Tensor, c: &Config) -> Tensor {
        let (b, n, _) = x.size3().unwrap();
        let hidden = if c.do_stable_layer_norm {
            self.n1.norm(x)
        } else {
            x.shallow_clone()
        };
        let proj = |l: &Layer| {
            l.linear(&hidden)
                .view([b, n, c.num_attention_heads, -1])
                .transpose(1, 2)
        };
        let y = Tensor::scaled_dot_product_attention(
            &proj(&self.q),
            &proj(&self.k),
            &proj(&self.v),
            None::<&Tensor>,
            0.,
            false,
            None,
            false,
        );
        let x = x + self
            .out
            .linear(&y.transpose(1, 2).reshape([b, n, c.hidden_size]));
        let feed = |v: &Tensor| self.fc2.linear(&self.fc1.linear(v).gelu("none"));
        if c.do_stable_layer_norm {
            &x + feed(&self.n2.norm(&x))
        } else {
            let x = self.n1.norm(&x);
            self.n2.norm(&(&x + feed(&x)))
        }
    }
}

pub struct Hubert {
    conv: Vec<(Layer, Option<Affine>)>,
    projection_norm: Option<Affine>,
    projection: Layer,
    position: Layer,
    norm: Affine,
    blocks: Vec<Attention>,
    final_proj: Option<Layer>,
    config: Config,
    minimum_samples: i64,
    pub device: Device,
}

impl Hubert {
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        let dir = dir.as_ref();
        let c: Config = serde_json::from_slice(
            &std::fs::read(dir.join("config.json"))
                .with_context(|| format!("reading embedder in {}", dir.display()))?,
        )?;
        ensure!(
            !c.conv_stride.is_empty()
                && c.conv_stride.len() <= 16
                && c.conv_stride.iter().all(|n| (1..=16).contains(n))
                && (1..=64).contains(&c.num_hidden_layers)
                && c.num_attention_heads > 0
                && c.hidden_size % c.num_attention_heads == 0
                && c.num_conv_pos_embedding_groups > 0,
            "invalid HuBERT config"
        );
        let file = if dir.join("model.safetensors").exists() {
            "model.safetensors"
        } else {
            "pytorch_model.bin"
        };
        let weights = checkpoint::load(dir.join(file), Device::Cpu)?.weights;
        let values = weights
            .into_iter()
            .map(|(k, t)| (k.strip_prefix("hubert.").unwrap_or(&k).to_owned(), t))
            .collect();
        let mut w = Frozen { device, values };
        let mut conv = Vec::new();
        for i in 0..c.conv_stride.len() {
            let p = format!("feature_extractor.conv_layers.{i}");
            let norm = if i == 0 || c.feat_extract_norm == "layer" {
                Some(w.norm(&format!("{p}.layer_norm"), eps())?)
            } else {
                None
            };
            conv.push((w.layer(&format!("{p}.conv"))?, norm));
        }
        let mut minimum_samples = 1i64;
        for ((l, _), s) in conv.iter().zip(&c.conv_stride).rev() {
            minimum_samples = (minimum_samples - 1)
                .checked_mul(*s)
                .and_then(|a| a.checked_add(*l.weight.size().get(2)?))
                .context("invalid feature convolution")?;
        }
        let projection_norm = if w
            .values
            .contains_key("feature_projection.layer_norm.weight")
        {
            Some(w.norm("feature_projection.layer_norm", c.layer_norm_eps)?)
        } else {
            None
        };
        let projection = w.layer("feature_projection.projection")?;
        let position = w.layer("encoder.pos_conv_embed.conv")?;
        let norm = w.norm("encoder.layer_norm", c.layer_norm_eps)?;
        let blocks = (0..c.num_hidden_layers)
            .map(|i| Attention::new(&mut w, i, c.layer_norm_eps))
            .collect::<Result<_>>()?;
        let final_proj = if w.values.contains_key("final_proj.weight") {
            Some(w.layer("final_proj")?)
        } else {
            None
        };
        Ok(Self {
            conv,
            projection_norm,
            projection,
            position,
            norm,
            blocks,
            final_proj,
            config: c,
            device,
            minimum_samples,
        })
    }
    pub fn encode(&self, audio: &Tensor, v1: bool) -> Result<Tensor> {
        let _guard = tch::no_grad_guard();
        let c = &self.config;
        ensure!(
            audio.dim() == 1 && audio.size()[0] >= self.minimum_samples,
            "HuBERT needs at least {} samples at 16 kHz",
            self.minimum_samples
        );
        let mut x = audio.to_device(self.device).view([1, 1, -1]);
        for ((layer, norm), stride) in self.conv.iter().zip(&c.conv_stride) {
            x = layer.conv(&x, *stride, 0, 1, 1);
            if let Some(n) = norm {
                x = if c.feat_extract_norm == "layer" {
                    n.norm(&x.transpose(1, 2)).transpose(1, 2)
                } else {
                    n.group(&x, x.size()[1])
                };
            }
            x = x.gelu("none");
        }
        x = x.transpose(1, 2);
        if let Some(norm) = &self.projection_norm {
            x = norm.norm(&x)
        }
        x = self.projection.linear(&x);
        let pad = self.position.weight.size()[2] / 2;
        let position = self
            .position
            .conv(
                &x.transpose(1, 2),
                1,
                pad,
                1,
                c.num_conv_pos_embedding_groups,
            )
            .narrow(2, 0, x.size()[1])
            .gelu("none")
            .transpose(1, 2);
        x += position;
        if !c.do_stable_layer_norm {
            x = self.norm.norm(&x)
        }
        for block in &self.blocks {
            x = block.forward(&x, c)
        }
        if c.do_stable_layer_norm {
            x = self.norm.norm(&x)
        }
        if v1 {
            x = self
                .final_proj
                .as_ref()
                .context("the selected embedder has no v1 projection")?
                .linear(&x)
        }
        Ok(x)
    }
}
