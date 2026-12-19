use super::*;
use layers::{Builder, Layer, Norm, leaky};

pub struct TextEncoder {
    phone: Layer,
    pitch: Option<Tensor>,
    blocks: Vec<Attention>,
    proj: Layer,
    hidden: i64,
}

impl TextEncoder {
    pub fn new(b: &mut Builder, c: &Config) -> Result<Self> {
        let m = &c.model;
        let h = m.hidden_channels;
        Ok(Self {
            phone: b.linear("enc_p.emb_phone", m.text_enc_hidden_dim, h, true)?,
            pitch: if c.f0 {
                Some(b.normal("enc_p.emb_pitch.weight", &[256, h], 1.)?)
            } else {
                None
            },
            blocks: (0..m.n_layers)
                .map(|i| Attention::new(b, m, i))
                .collect::<Result<_>>()?,
            proj: b.conv("enc_p.proj", h, 2 * m.inter_channels, 1, false)?,
            hidden: h,
        })
    }

    pub fn forward(
        &self,
        phone: &Tensor,
        pitch: Option<&Tensor>,
        mask: &Tensor,
        train: bool,
    ) -> (Tensor, Tensor) {
        let mut x = self.phone.linear(phone);
        if let (Some(w), Some(p)) = (&self.pitch, pitch) {
            x += Tensor::embedding(w, p, -1, false, false);
        }
        let mut x = leaky(&(x * (self.hidden as f64).sqrt()), 0.1).transpose(1, 2) * mask;
        let pad = (mask.unsqueeze(2) * mask.unsqueeze(-1)).eq(0);
        for layer in &self.blocks {
            x = layer.forward(&x, mask, &pad, train)
        }
        split(&(self.proj.apply(&(x * mask)) * mask))
    }
}

struct Attention {
    q: Layer,
    k: Layer,
    v: Layer,
    out: Layer,
    rel_k: Tensor,
    rel_v: Tensor,
    norm1: Norm,
    norm2: Norm,
    ff1: Layer,
    ff2: Layer,
    heads: i64,
    dropout: f64,
}
impl Attention {
    fn new(b: &mut Builder, c: &ModelConfig, i: usize) -> Result<Self> {
        let h = c.hidden_channels;
        let head = h / c.n_heads;
        let prefix = "enc_p.encoder";
        let a = format!("{prefix}.attn_layers.{i}");
        let ff = format!("{prefix}.ffn_layers.{i}");
        let proj =
            |b: &mut Builder, name: &str| b.conv(&format!("{a}.conv_{name}"), h, h, 1, false);
        let rel = |b: &mut Builder, name: &str| {
            b.normal(
                &format!("{a}.emb_rel_{name}"),
                &[1, 21, head],
                (head as f64).sqrt().recip(),
            )
        };
        Ok(Self {
            q: proj(b, "q")?,
            k: proj(b, "k")?,
            v: proj(b, "v")?,
            out: proj(b, "o")?,
            rel_k: rel(b, "k")?,
            rel_v: rel(b, "v")?,
            norm1: b.norm(&format!("{prefix}.norm_layers_1.{i}"), h)?,
            norm2: b.norm(&format!("{prefix}.norm_layers_2.{i}"), h)?,
            ff1: b.conv(
                &format!("{ff}.conv_1"),
                h,
                c.filter_channels,
                c.kernel_size,
                false,
            )?,
            ff2: b.conv(
                &format!("{ff}.conv_2"),
                c.filter_channels,
                h,
                c.kernel_size,
                false,
            )?,
            heads: c.n_heads,
            dropout: c.p_dropout,
        })
    }
    fn forward(&self, x: &Tensor, mask: &Tensor, pad: &Tensor, train: bool) -> Tensor {
        let (batch, dim, n) = x.size3().unwrap();
        let h = self.heads;
        let d = dim / h;
        let project = |l: &Layer| l.apply(x).view([batch, h, d, n]).transpose(2, 3);
        let q = project(&self.q) / (d as f64).sqrt();
        let k = project(&self.k);
        let v = project(&self.v);
        let relative = |t: &Tensor| {
            let p = n - 11;
            if p >= 0 {
                t.constant_pad_nd([0, 0, p, p])
            } else {
                t.narrow(1, -p, 2 * n - 1)
            }
        };
        // Skew relative logits into absolute coordinates with a one-column
        // shift per row. The inverse skew maps probabilities back for values.
        let rel = q
            .matmul(&relative(&self.rel_k).transpose(-1, -2))
            .constant_pad_nd([0, 1])
            .flatten(2, 3)
            .constant_pad_nd([0, n - 1])
            .view([batch, h, n + 1, 2 * n - 1])
            .narrow(2, 0, n)
            .narrow(3, n - 1, n);
        let prob = (q.matmul(&k.transpose(-1, -2)) + rel)
            .masked_fill(pad, -1e4)
            .softmax(-1, None)
            .dropout(self.dropout, train);
        let weights = prob
            .constant_pad_nd([0, n - 1])
            .flatten(2, 3)
            .constant_pad_nd([n, 0])
            .view([batch, h, n, 2 * n])
            .narrow(3, 1, 2 * n - 1);
        let y = prob.matmul(&v) + weights.matmul(&relative(&self.rel_v));
        let y = self
            .out
            .apply(&y.transpose(2, 3).contiguous().view([batch, dim, n]));
        let x = self.norm1.forward(&(x + y.dropout(self.dropout, train)));
        let y = self
            .ff1
            .apply(&(&x * mask))
            .relu()
            .dropout(self.dropout, train);
        let y = self.ff2.apply(&(y * mask)) * mask;
        self.norm2.forward(&(x + y.dropout(self.dropout, train)))
    }
}

pub fn split(x: &Tensor) -> (Tensor, Tensor) {
    let h = x.size()[1] / 2;
    (x.narrow(1, 0, h), x.narrow(1, h, h))
}

struct WaveNet {
    cond: Layer,
    blocks: Vec<(Layer, Layer)>,
}
impl WaveNet {
    fn new(b: &mut Builder, p: &str, m: &ModelConfig, n: i64) -> Result<Self> {
        let h = m.hidden_channels;
        let mut blocks = Vec::new();
        for i in 0..n {
            blocks.push((
                b.conv(&format!("{p}.in_layers.{i}"), h, h * 2, 5, true)?,
                b.conv(
                    &format!("{p}.res_skip_layers.{i}"),
                    h,
                    if i == n - 1 { h } else { 2 * h },
                    1,
                    true,
                )?,
            ));
        }
        Ok(Self {
            blocks,
            cond: b.conv(
                &format!("{p}.cond_layer"),
                m.gin_channels,
                h * 2 * n,
                1,
                true,
            )?,
        })
    }
    fn forward(&self, mut x: Tensor, mask: &Tensor, g: &Tensor) -> Tensor {
        let cond = self.cond.apply(g);
        let h = x.size()[1];
        let mut out = x.zeros_like();
        for (i, (input, res)) in self.blocks.iter().enumerate() {
            let (t, s) = split(&(input.apply(&x) + cond.narrow(1, i as i64 * 2 * h, 2 * h)));
            let y = res.apply(&(t.tanh() * s.sigmoid()));
            if i + 1 == self.blocks.len() {
                out += y
            } else {
                let (r, skip) = split(&y);
                x = (x + r) * mask;
                out += skip;
            }
        }
        out * mask
    }
}
pub struct Posterior {
    pre: Layer,
    enc: WaveNet,
    proj: Layer,
}
impl Posterior {
    pub fn new(b: &mut Builder, c: &Config) -> Result<Self> {
        let m = &c.model;
        Ok(Self {
            pre: b.conv("enc_q.pre", c.spec_channels, m.hidden_channels, 1, false)?,
            enc: WaveNet::new(b, "enc_q.enc", m, 16)?,
            proj: b.conv(
                "enc_q.proj",
                m.hidden_channels,
                m.inter_channels * 2,
                1,
                false,
            )?,
        })
    }
    pub fn forward(&self, spec: &Tensor, mask: &Tensor, g: &Tensor) -> (Tensor, Tensor, Tensor) {
        let x = self.enc.forward(self.pre.apply(spec) * mask, mask, g);
        let (mean, log) = split(&(self.proj.apply(&x) * mask));
        let z = (&mean + mean.randn_like() * log.exp()) * mask;
        (z, mean, log)
    }
}

struct Coupling {
    pre: Layer,
    enc: WaveNet,
    post: Layer,
}
pub struct Flow(Vec<Coupling>);
impl Flow {
    pub fn new(b: &mut Builder, m: &ModelConfig) -> Result<Self> {
        let mut blocks = Vec::new();
        for i in [0, 2, 4, 6] {
            let p = format!("flow.flows.{i}");
            let half = m.inter_channels / 2;
            let pre = b.conv(&format!("{p}.pre"), half, m.hidden_channels, 1, false)?;
            let enc = WaveNet::new(b, &format!("{p}.enc"), m, 3)?;
            let mut post = b.conv(&format!("{p}.post"), m.hidden_channels, half, 1, false)?;
            if b.fresh() {
                tch::no_grad(|| {
                    let _ = post.weight.zero_();
                    let _ = post.bias.as_mut().unwrap().zero_();
                });
            }
            blocks.push(Coupling { pre, enc, post });
        }
        Ok(Self(blocks))
    }
    pub fn forward(&self, z: &Tensor, mask: &Tensor, g: &Tensor, reverse: bool) -> Tensor {
        let mut x = z.shallow_clone();
        for i in 0..self.0.len() {
            let layer = &self.0[if reverse { self.0.len() - 1 - i } else { i }];
            if reverse {
                x = x.flip([1])
            }
            let (a, b) = split(&x);
            let h = layer.enc.forward(layer.pre.apply(&a) * mask, mask, g);
            let shift = layer.post.apply(&h) * mask;
            x = if reverse {
                Tensor::cat(&[a, (b - shift) * mask], 1)
            } else {
                Tensor::cat(&[a, shift + b * mask], 1).flip([1])
            };
        }
        x
    }
}
