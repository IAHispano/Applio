use super::*;
use layers::{Builder, Layer, leaky};
use std::f64::consts::{PI, TAU};

/// NSF excitation at audio sample resolution. Integrating a reduced phase
/// once per frame avoids precision loss on long recordings.
fn nsf(f0: &Tensor, hop: i64, sr: i64) -> Tensor {
    let (b, n) = f0.size2().unwrap();
    let opts = (Kind::Float, f0.device());
    let grid = Tensor::arange_start(1, hop + 1, opts);
    let phase = f0.unsqueeze(-1) / sr as f64 * grid;
    let rem = (phase.narrow(1, 0, n - 1).narrow(2, hop - 1, 1) + 0.5).fmod(1.) - 0.5;
    let offset = rem
        .cumsum(1, Kind::Float)
        .fmod(1.)
        .constant_pad_nd([0, 0, 1, 0]);
    let _phase_draw = Tensor::rand([1, 1, 1], opts); // Match the fundamental-only generator's RNG.
    let sine = ((phase + offset).reshape([b, -1, 1]) * TAU).sin() * 0.1;
    let mask = f0
        .gt(0.)
        .to_kind(Kind::Float)
        .unsqueeze(1)
        .upsample_nearest1d([n * hop], None)
        .transpose(1, 2);
    let noise = (&mask * 0.003 + (1. - &mask) * (0.1 / 3.)) * sine.randn_like();
    sine * mask + noise
}

fn harmonics(f0: &Tensor, sr: i64, channels: i64) -> Tensor {
    let (b, n, _) = f0.size3().unwrap();
    let opts = (Kind::Float, f0.device());
    let scales = Tensor::arange_start(1, channels + 1, opts);
    let rad = (f0 * scales / sr as f64).remainder(1.);
    let phase = Tensor::rand([b, channels], opts);
    let _ = phase.narrow(1, 0, 1).zero_();
    let first = rad.select(1, 0);
    rad.select(1, 0).copy_(&(first + phase));
    let cumulative = rad.cumsum(1, Kind::Float).remainder(1.);
    let wraps = (cumulative.narrow(1, 1, n - 1) - cumulative.narrow(1, 0, n - 1))
        .lt(0.)
        .to_kind(Kind::Float)
        .constant_pad_nd([0, 0, 1, 0]);
    let sines = ((rad - wraps).cumsum(1, Kind::Float) * 2. * PI).sin() * 0.1;
    let mask = f0.gt(0.).to_kind(Kind::Float);
    let noise = (&mask * 0.003 + (1. - &mask) * 0.1 / 3.) * sines.randn_like();
    sines * mask + noise
}

struct Residual {
    convs: Vec<(Layer, Layer, i64)>,
    adaptive: Option<(Tensor, Tensor)>,
}
impl Residual {
    fn new(b: &mut Builder, p: &str, ch: i64, k: i64, ds: &[i64], v: Vocoder) -> Result<Self> {
        let mut convs = Vec::new();
        for (i, &d) in ds.iter().enumerate() {
            let name = |n: i64| match v {
                Vocoder::Hifi => format!("{p}.convs{n}.{i}"),
                Vocoder::Mrf => format!("{p}.layers.{i}.conv{n}"),
                Vocoder::Refine => format!("{p}.1.convs{n}.{i}"),
            };
            convs.push((
                b.conv(&name(1), ch, ch, k, true)?,
                b.conv(&name(2), ch, ch, k, true)?,
                d,
            ));
        }
        let adaptive = if v == Vocoder::Refine {
            Some((
                b.constant(&format!("{p}.0.weight"), &[ch], 1e-4)?,
                b.constant(&format!("{p}.2.weight"), &[ch], 1e-4)?,
            ))
        } else {
            None
        };
        Ok(Self { convs, adaptive })
    }

    fn forward(&self, input: &Tensor) -> Tensor {
        let adapt = |x: &Tensor, w: &Tensor| leaky(&(x + x.randn_like() * w.view([1, -1, 1])), 0.2);
        let mut x = match &self.adaptive {
            Some((w, _)) => adapt(input, w),
            None => input.shallow_clone(),
        };
        let slope = if self.adaptive.is_some() { 0.2 } else { 0.1 };
        for (one, two, d) in &self.convs {
            let y = one.dilated(&leaky(&x, slope), *d);
            x = two.apply(&leaky(&y, slope)) + x;
        }
        match &self.adaptive {
            Some((_, w)) => adapt(&x, w),
            None => x,
        }
    }
}
struct Up {
    stride: i64,
    conv: Layer,
    excitation: Option<(Layer, i64)>,
    residuals: Vec<Residual>,
}
impl Up {
    fn process(&self, x: &Tensor) -> Tensor {
        let mut res = self.residuals[0].forward(x);
        for block in &self.residuals[1..] {
            res = block.forward(x) + res
        }
        res / self.residuals.len() as f64
    }
}
pub struct Hifi {
    sr: i64,
    hop: i64,
    mrf: bool,
    context: i64,
    source: Option<Layer>,
    pre: Layer,
    cond: Layer,
    ups: Vec<Up>,
    post: Layer,
}
impl Hifi {
    pub fn new(b: &mut Builder, c: &Config) -> Result<Self> {
        let m = &c.model;
        let mrf = c.vocoder == Vocoder::Mrf;
        let mut ch = m.upsample_initial_channel;
        let source = if c.f0 {
            Some(b.linear("dec.m_source.l_linear", if mrf { 9 } else { 1 }, 1, true)?)
        } else {
            None
        };
        let pre = b.conv("dec.conv_pre", m.inter_channels, ch, 7, mrf)?;
        let cond = b.conv("dec.cond", m.gin_channels, ch, 1, false)?;
        let mut ups = Vec::new();
        for (i, (&stride, &k)) in m
            .upsample_rates
            .iter()
            .zip(&m.upsample_kernel_sizes)
            .enumerate()
        {
            let name = if mrf { "upsamples" } else { "ups" };
            let conv = b.layer(
                &format!("dec.{name}.{i}"),
                &[ch, ch / 2, k],
                Some(ch / 2),
                true,
            )?;
            ch /= 2;
            let excitation = if c.f0 {
                let s = m.upsample_rates[i + 1..].iter().product::<i64>();
                let kernel = 2 * s - s % 2;
                Some((
                    b.conv(&format!("dec.noise_convs.{i}"), 1, ch, kernel, false)?,
                    s,
                ))
            } else {
                None
            };
            let mut residuals = Vec::new();
            for (j, (&k, ds)) in m
                .resblock_kernel_sizes
                .iter()
                .zip(&m.resblock_dilation_sizes)
                .enumerate()
            {
                let name = if mrf {
                    format!("dec.mrfs.{i}.{j}")
                } else {
                    format!("dec.resblocks.{}", i * m.resblock_kernel_sizes.len() + j)
                };
                residuals.push(Residual::new(b, &name, ch, k, ds, c.vocoder)?);
            }
            ups.push(Up {
                stride,
                conv,
                excitation,
                residuals,
            });
        }
        let post = b.layer("dec.conv_post", &[1, ch, 7], mrf.then_some(1), mrf)?;
        Ok(Self {
            sr: c.sr,
            hop: c.hop(),
            mrf,
            context: Self::context_frames(m),
            source,
            pre,
            cond,
            ups,
            post,
        })
    }

    // Bound the receptive field on each side, working back from conv_post
    // through the widest residual path and each transposed convolution.
    // The full kernel allowance also covers the source branch boundaries.
    fn context_frames(m: &ModelConfig) -> i64 {
        let residual = m
            .resblock_kernel_sizes
            .iter()
            .zip(&m.resblock_dilation_sizes)
            .map(|(k, ds)| (k / 2) * ds.iter().map(|d| d + 1).sum::<i64>())
            .max()
            .unwrap_or(0);
        let mut radius = 3;
        for (&stride, &kernel) in m.upsample_rates.iter().zip(&m.upsample_kernel_sizes).rev() {
            radius = (radius + residual + kernel + stride - 1) / stride;
        }
        radius + 3 // conv_pre
    }

    pub(crate) fn excitation(&self, f0: Option<&Tensor>) -> Option<Tensor> {
        self.source.as_ref().map(|l| {
            let f = f0.expect("pitch required");
            let wave = tch::no_grad(|| {
                if self.mrf {
                    let up = f
                        .unsqueeze(1)
                        .upsample_nearest1d([f.size()[1] * self.hop], None)
                        .transpose(1, 2);
                    harmonics(&up, self.sr, 9)
                } else {
                    nsf(f, self.hop, self.sr)
                }
            });
            l.linear(&wave).tanh().transpose(1, 2)
        })
    }
    pub fn forward(&self, z: &Tensor, f0: Option<&Tensor>, g: &Tensor) -> Tensor {
        self.decode(z, self.excitation(f0), g)
    }

    pub(crate) fn forward_file(
        &self,
        z: &Tensor,
        f0: Option<&Tensor>,
        g: &Tensor,
    ) -> Result<Tensor> {
        // Excitation integrates phase and draws noise across the full window.
        // Trim only after those operations and the non-local encoder/flow.
        self.decode_file(z, self.excitation(f0), g)
    }

    fn decode_file(&self, z: &Tensor, source: Option<Tensor>, g: &Tensor) -> Result<Tensor> {
        let cut = (self.sr / self.hop - self.context).max(0);
        let frames = z.size()[2] - 2 * cut;
        let trim = self.sr - cut * self.hop;
        ensure!(
            frames * self.hop > 2 * trim,
            "voice produced no usable samples"
        );
        let z = z.narrow(2, cut, frames);
        let source = source.map(|x| x.narrow(2, cut * self.hop, frames * self.hop));
        let out = self.decode(&z, source, g);
        Ok(out.narrow(2, trim, out.size()[2] - 2 * trim))
    }

    fn decode(&self, z: &Tensor, source: Option<Tensor>, g: &Tensor) -> Tensor {
        let mut x = self.pre.apply(z) + self.cond.apply(g);
        for up in &self.ups {
            x = up.conv.up(&leaky(&x, 0.1), up.stride);
            if let (Some((layer, stride)), Some(wave)) = (&up.excitation, &source) {
                x += layer.conv(wave, *stride, (layer.weight.size()[2] - stride) / 2, 1, 1);
            }
            x = up.process(&x)
        }
        self.post.apply(&x.leaky_relu()).tanh()
    }
}

// Kaiser-windowed sinc filter used by the RefineGAN downsampling branch.
// Each stage is an integer decimator so a single fixed kernel suffices.
struct Down {
    rate: i64,
    width: i64,
    kernel: Tensor,
    layer: Layer,
}
pub(crate) fn decimation_kernel(rate: i64) -> (i64, Tensor) {
    let base = 0.9475937167399596;
    let width = (64. * rate as f64 / base).ceil() as i64;
    let t = (Tensor::arange_start(-width, width + rate, (Kind::Float, Device::Cpu)) / rate as f64
        * base)
        .clamp(-64., 64.);
    let beta = Tensor::from(14.769656_f32);
    let window = ((1f64 - (&t / 64.).square()).sqrt() * &beta).i0() / beta.i0();
    let angle = t * PI;
    let kernel = angle
        .ones_like()
        .where_self(&angle.eq(0.), &(angle.sin() / &angle))
        * (window * (base / rate as f64));
    (width, kernel.view([1, 1, -1]))
}
impl Down {
    fn new(rate: i64, layer: Layer, device: Device) -> Self {
        let (width, kernel) = decimation_kernel(rate);
        Self {
            rate,
            width,
            kernel: kernel.to_device(device),
            layer,
        }
    }
    fn forward(&self, x: &Tensor) -> Tensor {
        let (b, c, n) = x.size3().unwrap();
        let y = x
            .reshape([-1, 1, n])
            .constant_pad_nd([self.width, self.width + self.rate])
            .conv1d(&self.kernel, None::<&Tensor>, self.rate, 0, 1, 1)
            .narrow(2, 0, n / self.rate)
            .reshape([b, c, -1]);
        self.layer.apply(&y)
    }
}
pub struct Refine {
    sr: i64,
    hop: i64,
    source: Layer,
    pre: Layer,
    downs: Vec<Down>,
    mel: Layer,
    cond: Layer,
    ups: Vec<Up>,
    post: Layer,
}
impl Refine {
    pub fn new(b: &mut Builder, c: &Config) -> Result<Self> {
        let m = &c.model;
        let source = b.linear("dec.m_source.merge.0", 1, 1, false)?;
        let pre = b.conv("dec.pre_conv", 1, 16, 7, true)?;
        let mut downs = Vec::new();
        let mut ch = 16;
        for (i, &rate) in m.upsample_rates.iter().rev().enumerate() {
            downs.push(Down::new(
                rate,
                b.conv(&format!("dec.downsample_blocks.{i}"), ch, ch * 2, 7, true)?,
                b.device,
            ));
            ch *= 2;
        }
        let mel = b.conv("dec.mel_conv", m.inter_channels, 256, 7, true)?;
        let cond = b.conv("dec.cond", 256, 256, 1, false)?;
        ch = 512;
        let mut ups = Vec::new();
        for (i, &stride) in m.upsample_rates.iter().enumerate() {
            let p = format!("dec.upsample_conv_blocks.{i}");
            let conv = b.conv(&format!("{p}.input_conv"), ch + ch / 4, ch / 2, 7, false)?;
            ch /= 2;
            let mut residuals = Vec::new();
            for (j, k) in [3, 7, 11].into_iter().enumerate() {
                residuals.push(Residual::new(
                    b,
                    &format!("{p}.blocks.{j}"),
                    ch,
                    k,
                    &[1, 3, 5],
                    Vocoder::Refine,
                )?);
            }
            ups.push(Up {
                conv,
                stride,
                excitation: None,
                residuals,
            });
        }
        let post = b.layer("dec.conv_post", &[1, ch, 7], None, true)?;
        Ok(Self {
            sr: c.sr,
            hop: c.hop(),
            source,
            pre,
            downs,
            mel,
            cond,
            ups,
            post,
        })
    }
    pub fn forward(&self, z: &Tensor, f0: &Tensor, g: &Tensor) -> Tensor {
        let up = f0
            .unsqueeze(1)
            .upsample_linear1d([z.size()[2] * self.hop], false, None)
            .transpose(1, 2);
        let source = self
            .source
            .linear(&tch::no_grad(|| harmonics(&up, self.sr, 1)))
            .tanh()
            .transpose(1, 2);
        let mut x = self.pre.apply(&source);
        let mut skips = Vec::new();
        for down in &self.downs {
            let skip = leaky(&x, 0.2);
            x = down.forward(&skip);
            skips.push(skip);
        }
        x = Tensor::cat(&[self.mel.apply(z) + self.cond.apply(g), x], 1);
        for (up, skip) in self.ups.iter().zip(skips.into_iter().rev()) {
            let y = leaky(&x, 0.2).upsample_linear1d([x.size()[2] * up.stride], false, None);
            x = up.process(&up.conv.apply(&Tensor::cat(&[y, skip], 1)));
        }
        self.post.apply(&leaky(&x, 0.2)).tanh()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_decode_keeps_both_edges_of_the_full_waveform() -> Result<()> {
        let cpu = (Kind::Float, Device::Cpu);
        let config: serde_json::Value =
            serde_json::from_str(include_str!("../../configs/48000.json"))?;
        let mut model: ModelConfig = serde_json::from_value(config["model"].clone())?;
        model.inter_channels = 4;
        model.gin_channels = 4;
        model.upsample_initial_channel = 16;
        for (sr, vocoder) in [(48000, Vocoder::Hifi), (44100, Vocoder::Mrf)] {
            if sr == 44100 {
                model.upsample_rates = vec![7, 7, 3, 3];
                model.upsample_kernel_sizes = vec![14, 14, 6, 6];
            }
            let cfg = Config {
                sr,
                vocoder,
                f0: true,
                model: model.clone(),
                spec_channels: 1025,
            };
            cfg.validate()?;
            let net = Hifi::new(&mut Builder::new(None, Device::Cpu, false), &cfg)?;
            let z = Tensor::randn([1, 4, 207], cpu);
            let g = Tensor::randn([1, 4, 1], cpu);
            let hz = Tensor::rand([1, 207], cpu) * 200. + 100.;
            let source = net.excitation(Some(&hz)).unwrap();
            let full = net.decode(&z, Some(source.shallow_clone()), &g);
            let cropped = net.decode_file(&z, Some(source), &g)?;
            assert_eq!(cropped.size(), [1, 1, 7 * cfg.hop()]);
            assert!(cropped.allclose(&full.narrow(2, sr, 7 * cfg.hop()), 1e-5, 1e-5, false));
            assert!(
                net.forward_file(&z.narrow(2, 0, 200), Some(&hz.narrow(1, 0, 200)), &g)
                    .is_err()
            );
        }
        Ok(())
    }
}
