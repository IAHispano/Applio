use super::{
    graph::{Graph, V},
    proto::{Attribute as A, FLOAT, FRAMES, HALF, SAMPLES},
};
use crate::model::{Vocoder, decimation_kernel};
use anyhow::{Result, ensure};
use std::f32::consts::TAU;

impl Graph {
    fn noisy_sine(&self, radians: V, frequency: V) -> V {
        let voiced = self.cast(self.binary("Greater", frequency, self.float(0.)), FLOAT);
        let sine = self.scale(self.unary("Sin", radians), 0.1);
        let noise = self.unary("RandomNormalLike", sine);
        let strength = self.add(
            self.scale(voiced, 0.003),
            self.scale(self.sub(self.float(1.), voiced), 0.1 / 3.),
        );
        self.add(self.mul(sine, voiced), self.mul(noise, strength))
    }
    fn excitation(&self, f0: V) -> Result<V> {
        let c = &self.config;
        let hop = c.hop();
        let hz = self.swap(self.resize(self.unsqueeze(f0, 1), hop, c.vocoder == Vocoder::Refine));
        let cumsum = |x: V, exclusive: i64| {
            self.op(
                "CumSum",
                &[x, self.int(1)],
                vec![A::int("exclusive", exclusive)],
            )
        };
        let one = self.float(1.);
        let sr = self.float(c.sr as f32);
        let wave = if c.vocoder == Vocoder::Hifi {
            let grid = self.floats(&(1..=hop).map(|x| x as f32).collect::<Vec<_>>());
            let phase = self.mul(self.binary("Div", self.unsqueeze(f0, 2), sr), grid);
            let fmod = |x: V| self.op("Mod", &[x, one], vec![A::int("fmod", 1)]);
            let last = self.slice(phase, 2, hop - 1, hop);
            let rem = self.sub(fmod(self.add(last, self.float(0.5))), self.float(0.5));
            let offset = fmod(cumsum(rem, 1));
            let phase = self.reshape(self.add(phase, offset), &[0, -1, 1]);
            self.noisy_sine(self.scale(phase, TAU), hz)
        } else {
            let count = if c.vocoder == Vocoder::Mrf { 9 } else { 1 };
            let harmonics = self.floats(&(1..=count).map(|i| i as f32).collect::<Vec<_>>());
            let phase = self.binary("Div", self.mul(hz, harmonics), sr);
            let phase = self.sub(phase, self.unary("Floor", phase));
            let phase = if count == 1 {
                phase
            } else {
                let first = self.slice(phase, 1, 0, 1);
                let mut scales = vec![1.; count];
                scales[0] = 0.;
                let initial =
                    self.mul(self.unary("RandomUniformLike", first), self.floats(&scales));
                self.concat(
                    &[self.add(first, initial), self.slice(phase, 1, 1, i64::MAX)],
                    1,
                )
            };
            let sum = cumsum(phase, 0);
            let fraction = self.sub(sum, self.unary("Floor", sum));
            let wraps = self.binary(
                "Less",
                self.slice(fraction, 1, 1, i64::MAX),
                self.slice(fraction, 1, 0, -1),
            );
            let wraps = self.pad(self.cast(wraps, FLOAT), &[0, 1, 0, 0, 0, 0]);
            self.noisy_sine(self.scale(cumsum(self.sub(phase, wraps), 0), TAU), hz)
        };
        let merge = if c.vocoder == Vocoder::Refine {
            "dec.m_source.merge.0"
        } else {
            "dec.m_source.l_linear"
        };
        Ok(self.swap(self.unary("Tanh", self.linear(wave, merge)?)))
    }

    fn adaptive(&self, x: V, path: &str) -> Result<V> {
        let w = self.reshape(self.param(path)?, &[1, -1, 1]);
        Ok(self.leaky(
            self.add(x, self.mul(self.unary("RandomNormalLike", x), w)),
            0.2,
        ))
    }
    fn residual(&self, x: V, p: &str, dilations: &[i64]) -> Result<V> {
        let vocoder = self.config.vocoder;
        let refine = vocoder == Vocoder::Refine;
        let slope = if refine { 0.2 } else { 0.1 };
        let mut x = if refine {
            self.adaptive(x, &format!("{p}.0.weight"))?
        } else {
            x
        };
        for (i, &d) in dilations.iter().enumerate() {
            let name = |n| match vocoder {
                Vocoder::Hifi => format!("{p}.convs{n}.{i}"),
                Vocoder::Mrf => format!("{p}.layers.{i}.conv{n}"),
                Vocoder::Refine => format!("{p}.1.convs{n}.{i}"),
            };
            let y = self.filter(self.leaky(x, slope), &name(1), 1, d, false)?;
            x = self.add(x, self.conv(self.leaky(y, slope), &name(2))?);
        }
        if refine {
            self.adaptive(x, &format!("{p}.2.weight"))
        } else {
            Ok(x)
        }
    }

    fn hifi(&self, z: V, source: Option<V>, g: V) -> Result<V> {
        let m = &self.config.model;
        let mrf = self.config.vocoder == Vocoder::Mrf;
        let mut x = self.add(self.conv(z, "dec.conv_pre")?, self.conv(g, "dec.cond")?);
        for (i, &stride) in m.upsample_rates.iter().enumerate() {
            let path = if mrf { "upsamples" } else { "ups" };
            x = self.filter(
                self.leaky(x, 0.1),
                &format!("dec.{path}.{i}"),
                stride,
                1,
                true,
            )?;
            if let Some(src) = source {
                let step = m.upsample_rates[i + 1..].iter().product();
                x = self.add(
                    x,
                    self.filter(src, &format!("dec.noise_convs.{i}"), step, 1, false)?,
                );
            }
            let mut blocks = Vec::new();
            for (j, ds) in m.resblock_dilation_sizes.iter().enumerate() {
                let p = if mrf {
                    format!("dec.mrfs.{i}.{j}")
                } else {
                    format!("dec.resblocks.{}", i * m.resblock_kernel_sizes.len() + j)
                };
                blocks.push(self.residual(x, &p, ds)?);
            }
            x = self.op("Mean", &blocks, vec![]);
        }
        Ok(self.unary("Tanh", self.conv(self.leaky(x, 0.01), "dec.conv_post")?))
    }

    fn refine(&self, z: V, source: V, g: V) -> Result<V> {
        let mut x = self.conv(source, "dec.pre_conv")?;
        let mut skips = Vec::new();
        let rates = &self.config.model.upsample_rates;
        for (i, &rate) in rates.iter().rev().enumerate() {
            let skip = self.leaky(x, 0.2);
            skips.push(skip);
            // Flatten the batch and channels for a shared sinc kernel rather
            // than duplicating a potentially large filter per channel.
            let (width, kernel) = decimation_kernel(rate);
            let original = self.unary("Shape", skip);
            let dims = self.concat(&[self.ints(&[-1, 1]), self.slice(original, 0, 2, 3)], 0);
            let flat = self.binary("Reshape", skip, dims);
            let down = self.op(
                "Conv",
                &[flat, self.tensor(&kernel, false)?],
                vec![
                    A::ints("pads", &[width, width + rate]),
                    A::ints("strides", &[rate]),
                ],
            );
            let dims = self.concat(&[self.slice(original, 0, 0, 2), self.ints(&[-1])], 0);
            let down = self.binary("Reshape", self.slice(down, 2, 0, -1), dims);
            x = self.conv(down, &format!("dec.downsample_blocks.{i}"))?;
        }
        x = self.concat(
            &[
                self.add(self.conv(z, "dec.mel_conv")?, self.conv(g, "dec.cond")?),
                x,
            ],
            1,
        );
        for (i, (&rate, skip)) in rates.iter().zip(skips.iter().rev()).enumerate() {
            let p = format!("dec.upsample_conv_blocks.{i}");
            let resized = self.resize(self.leaky(x, 0.2), rate, true);
            x = self.conv(
                self.concat(&[resized, *skip], 1),
                &format!("{p}.input_conv"),
            )?;
            let blocks = (0..3)
                .map(|j| self.residual(x, &format!("{p}.blocks.{j}"), &[1, 3, 5]))
                .collect::<Result<Vec<_>>>()?;
            x = self.op("Mean", &blocks, vec![]);
        }
        Ok(self.unary("Tanh", self.conv(self.leaky(x, 0.2), "dec.conv_post")?))
    }

    pub fn decode(&self, z: V, f0: Option<V>, g: V) -> Result<V> {
        let source = f0.map(|hz| self.excitation(hz)).transpose()?;
        match self.config.vocoder {
            Vocoder::Hifi | Vocoder::Mrf => self.hifi(z, source, g),
            Vocoder::Refine => self.refine(z, source.expect("checked by config"), g),
        }
    }

    /// The low-latency decoder variant keeps the encoder, flow and
    /// stochastic excitation in LibTorch, sharing their exact random draws.
    pub fn decoder_only(&self) -> Result<V> {
        ensure!(
            self.config.vocoder == Vocoder::Hifi && self.config.f0,
            "a decoder-only ONNX graph requires a pitch-guided HiFi-GAN checkpoint"
        );
        let m = &self.config.model;
        let input = |name: &str, dims: &[i64]| {
            let x = self.input(name, if self.half { HALF } else { FLOAT }, dims);
            if self.half { self.cast(x, FLOAT) } else { x }
        };
        let z = input("latent", &[1, m.inter_channels, FRAMES]);
        let source = input("source", &[1, 1, SAMPLES]);
        let g = input("speaker", &[1, m.gin_channels, 1]);
        let y = self.hifi(z, Some(source), g)?;
        Ok(if self.half { self.cast(y, HALF) } else { y })
    }
}
