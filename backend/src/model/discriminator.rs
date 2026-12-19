//! Multi-period discriminator. RefineGAN replaces the three longest periods
//! with discriminators over STFT magnitudes at three resolutions.
use super::*;
use layers::{Builder, Layer, leaky};

#[derive(Clone, Copy)]
enum Domain {
    Wave,
    Period(i64),
    Spectrum(i64, i64, i64),
}
struct Conv {
    layer: Layer,
    stride: [i64; 2],
    padding: [i64; 2],
    groups: i64,
}
pub struct Discriminator {
    domain: Domain,
    convs: Vec<Conv>,
}

pub struct Response {
    pub score: Tensor,
    pub features: Vec<Tensor>,
}
impl Response {
    pub(crate) fn paired_loss(&self) -> Tensor {
        let pair = self.score.to_kind(Kind::Float).chunk(2, 0);
        (&pair[0] - 1.).square().mean(Kind::Float) + pair[1].square().mean(Kind::Float)
    }
    pub fn adversarial(&self, real: bool) -> Tensor {
        (self.score.to_kind(Kind::Float) - if real { 1. } else { 0. })
            .square()
            .mean(Kind::Float)
    }
    pub fn matching(&self, target: &Self) -> Tensor {
        self.features
            .iter()
            .zip(&target.features)
            .map(|(a, b)| (a - b).abs().mean(Kind::Float))
            .reduce(|a, b| a + b)
            .unwrap()
            * 2.
    }
}
pub struct MultiPeriod {
    pub branches: Vec<Discriminator>,
    pub params: Weights,
}
impl MultiPeriod {
    pub fn new(vocoder: Vocoder, src: Option<Weights>, device: Device) -> Result<Self> {
        let mut b = Builder::new(src, device, true);
        let mut domains = vec![Domain::Wave];
        domains.extend([2, 3, 5, 7, 11].map(Domain::Period));
        if vocoder == Vocoder::Refine {
            domains.extend([
                Domain::Spectrum(1024, 120, 600),
                Domain::Spectrum(2048, 240, 1200),
                Domain::Spectrum(512, 50, 240),
            ]);
        } else {
            domains.extend([17, 23, 37].map(Domain::Period))
        }
        let branches = domains
            .into_iter()
            .enumerate()
            .map(|(i, d)| Discriminator::new(&mut b, i, d))
            .collect::<Result<_>>()?;
        Ok(Self {
            branches,
            params: b.params,
        })
    }
}
impl Discriminator {
    fn new(b: &mut Builder, index: usize, domain: Domain) -> Result<Self> {
        // out channels, kernel height and width, strides, groups
        let spec: &[(i64, i64, i64, i64, i64, i64)] = match domain {
            Domain::Wave => &[
                (16, 15, 1, 1, 1, 1),
                (64, 41, 1, 4, 1, 4),
                (256, 41, 1, 4, 1, 16),
                (1024, 41, 1, 4, 1, 64),
                (1024, 41, 1, 4, 1, 256),
                (1024, 5, 1, 1, 1, 1),
                (1, 3, 1, 1, 1, 1),
            ],
            Domain::Period(_) => &[
                (32, 5, 1, 3, 1, 1),
                (128, 5, 1, 3, 1, 1),
                (512, 5, 1, 3, 1, 1),
                (1024, 5, 1, 3, 1, 1),
                (1024, 5, 1, 1, 1, 1),
                (1, 3, 1, 1, 1, 1),
            ],
            Domain::Spectrum(..) => &[
                (32, 3, 9, 1, 1, 1),
                (32, 3, 9, 1, 2, 1),
                (32, 3, 9, 1, 2, 1),
                (32, 3, 9, 1, 2, 1),
                (32, 3, 3, 1, 1, 1),
                (1, 3, 3, 1, 1, 1),
            ],
        };
        let mut convs = Vec::new();
        let mut ch = 1;
        for (i, &(out, h, w, s1, s2, groups)) in spec.iter().enumerate() {
            let name = if i + 1 == spec.len() {
                "conv_post".to_owned()
            } else {
                format!("convs.{i}")
            };
            let mut shape = vec![out, ch / groups, h];
            if !matches!(domain, Domain::Wave) {
                shape.push(w)
            }
            let layer = b.layer(
                &format!("discriminators.{index}.{name}"),
                &shape,
                Some(out),
                true,
            )?;
            convs.push(Conv {
                layer,
                stride: [s1, s2],
                padding: [h / 2, w / 2],
                groups,
            });
            ch = out;
        }
        Ok(Self { domain, convs })
    }
    pub fn forward(&self, wave: &Tensor) -> Response {
        let mut x = match self.domain {
            Domain::Wave => wave.shallow_clone(),
            Domain::Period(p) => {
                let (b, c, n) = wave.size3().unwrap();
                let pad = (p - n % p) % p;
                wave.reflection_pad1d([0, pad]).view([b, c, -1, p])
            }
            Domain::Spectrum(fft, hop, win) => {
                let pad = (fft - hop) / 2;
                let window = Tensor::ones([win], (Kind::Float, wave.device()));
                wave.to_kind(Kind::Float)
                    .reflection_pad1d([pad, pad])
                    .squeeze_dim(1)
                    .stft_center(
                        fft,
                        hop,
                        win,
                        Some(&window),
                        false,
                        "reflect",
                        false,
                        true,
                        true,
                        false,
                    )
                    .abs()
                    .unsqueeze(1)
            }
        };
        let mut features = Vec::with_capacity(self.convs.len());
        for (i, conv) in self.convs.iter().enumerate() {
            let layer = &conv.layer;
            x = match self.domain {
                Domain::Wave => layer.conv(&x, conv.stride[0], conv.padding[0], 1, conv.groups),
                _ => x.conv2d(
                    &layer.w(),
                    layer.bias.as_ref(),
                    conv.stride,
                    conv.padding,
                    [1, 1],
                    1,
                ),
            };
            if i + 1 != self.convs.len() {
                x = leaky(&x, 0.1)
            }
            features.push(x.shallow_clone());
        }
        Response {
            score: x.flatten(1, -1),
            features,
        }
    }
}
