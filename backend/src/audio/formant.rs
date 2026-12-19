//! Phase-preserving cepstral envelope warping, overlap-add at 75% overlap.
use anyhow::{Result, ensure};
use rustfft::{Fft, FftPlanner, num_complex::Complex64};
use std::collections::VecDeque;
use std::f64::consts::TAU;
use std::sync::Arc;

const N: usize = 1024;
const H: usize = 256;

pub struct Formant {
    rate: u32,
    fft: Arc<dyn Fft<f64>>,
    ifft: Arc<dyn Fft<f64>>,
    window: Vec<f64>,
    signal: VecDeque<f64>,
    output: VecDeque<f32>,
    overlap: Vec<f64>,
    weights: Vec<f64>,
    spectrum: Vec<Complex64>,
    cepstrum: Vec<Complex64>,
}
impl Formant {
    pub fn new(rate: u32) -> Self {
        let mut planner = FftPlanner::new();
        Self {
            rate,
            fft: planner.plan_fft_forward(N),
            ifft: planner.plan_fft_inverse(N),
            window: (0..N)
                .map(|i| 0.5 - 0.5 * (TAU * i as f64 / N as f64).cos())
                .collect(),
            signal: vec![0.; N - H].into(),
            output: vec![0.; H].into(),
            overlap: vec![0.; N],
            weights: vec![0.; N],
            spectrum: vec![Complex64::default(); N],
            cepstrum: vec![Complex64::default(); N],
        }
    }
    fn frame(&mut self, cutoff: usize, timbre: f64) {
        for (i, s) in self.spectrum.iter_mut().enumerate() {
            *s = Complex64::from(self.signal[i] * self.window[i])
        }
        self.fft.process(&mut self.spectrum);
        for (c, v) in self.cepstrum.iter_mut().zip(&self.spectrum) {
            *c = Complex64::from(v.norm().max(1e-12).ln())
        }
        self.ifft.process(&mut self.cepstrum);
        for (i, c) in self.cepstrum.iter_mut().enumerate() {
            let scale = if i > cutoff {
                0.
            } else if i == 0 || i == cutoff {
                1.
            } else {
                2.
            };
            *c = Complex64::from(c.re * scale / N as f64);
        }
        self.fft.process(&mut self.cepstrum);
        for c in &mut self.cepstrum {
            c.re = c.re.exp()
        }
        let env = |i: usize| self.cepstrum[i].re;
        for (j, s) in self.spectrum.iter_mut().enumerate() {
            let i = j.min(N - j);
            let pos = i as f64 / timbre;
            if pos > N as f64 / 2. {
                *s = Complex64::default();
                continue;
            }
            let p = pos as usize;
            let warped = env(p) + pos.fract() * (env(p + 1) - env(p));
            *s *= warped / env(i).max(1e-12);
        }
        self.ifft.process(&mut self.spectrum);
        for i in 0..N {
            self.overlap[i] += self.spectrum[i].re * self.window[i] / N as f64;
            self.weights[i] += self.window[i].powi(2);
        }
        for i in 0..H {
            self.output
                .push_back((self.overlap[i] / self.weights[i].max(1e-12)) as f32);
        }
        for buf in [&mut self.overlap, &mut self.weights] {
            buf.copy_within(H.., 0);
            buf[N - H..].fill(0.);
        }
        self.signal.drain(..H);
    }
    pub fn process(&mut self, x: &[f32], quefrency: f64, timbre: f64) -> Result<Vec<f32>> {
        ensure!(
            quefrency.is_finite() && quefrency >= 0. && timbre.is_finite() && timbre > 0.,
            "invalid formant parameters"
        );
        let cutoff = ((quefrency * 1e-3 * self.rate as f64) as usize).min(N / 2);
        if timbre == 1. || cutoff == 0 {
            self.signal.clear();
            self.signal.resize(N - H, 0.);
            self.output.clear();
            self.output.resize(H, 0.);
            self.weights.fill(0.);
            self.overlap.fill(0.);
            return Ok(x.to_vec());
        }
        let mut out = Vec::with_capacity(x.len());
        for &sample in x {
            self.signal.push_back(sample as f64);
            if self.signal.len() >= N {
                self.frame(cutoff, timbre)
            }
            out.push(self.output.pop_front().unwrap());
        }
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "non-finite formant output"
        );
        Ok(out)
    }
    pub fn file(x: &[f32], rate: u32, quefrency: f64, timbre: f64) -> Result<Vec<f32>> {
        let mut dsp = Self::new(rate);
        let mut result = dsp.process(x, quefrency, timbre)?;
        if timbre == 1. || quefrency * 1e-3 * (rate as f64) < 1. {
            return Ok(result);
        }
        result.extend(dsp.process(&[0.; N], quefrency, timbre)?);
        Ok(result.split_off(N))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunks_and_neutral() -> Result<()> {
        let x = (0..4301)
            .map(|i| (i as f32 * 0.1).sin())
            .collect::<Vec<_>>();
        let mut dsp = Formant::new(16000);
        let whole = dsp.process(&x, 1.3, 1.2)?;
        assert_eq!(dsp.process(&x, 1., 1.)?, x);
        let mut chunks = Vec::new();
        for v in x.chunks(73) {
            chunks.extend(dsp.process(v, 1.3, 1.2)?)
        }
        assert_eq!(whole, chunks);
        Ok(())
    }
}
