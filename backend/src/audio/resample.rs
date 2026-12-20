//! Windowed sinc resampling with reusable polyphase kernels.
use std::f64::consts::PI;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b)
    }
    a
}
fn i0(x: f64) -> f64 {
    let mut sum = 1.;
    let mut term = 1.;
    for k in 1..=42 {
        term *= (x * 0.5 / k as f64).powi(2);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

#[derive(Clone, Copy)]
pub enum Quality {
    High,
    Training,
    Realtime,
}
pub struct Resampler {
    input: usize,
    output: usize,
    radius: usize,
    phases: Vec<Vec<f32>>,
}
impl Resampler {
    pub fn new(from: u32, to: u32, quality: Quality) -> Self {
        assert!(from > 0 && to > 0);
        let divisor = gcd(from as usize, to as usize);
        let (input, output) = (from as usize / divisor, to as usize / divisor);
        let (width, rolloff, beta) = match quality {
            Quality::High => (64., 0.9475937167399596, Some(14.769656459379492)),
            Quality::Training => (128., 0.99, None),
            Quality::Realtime => (6., 0.99, None),
        };
        let cutoff = rolloff * (output as f64 / input as f64).min(1.);
        let radius = (width / cutoff).ceil() as usize;
        let phases = if input == output {
            vec![]
        } else {
            // Bound memory for unusual, relatively prime sample rates.
            let count = output.min((1_048_576 / radius).clamp(1, 4096));
            let norm = beta.map(i0).unwrap_or(1.);
            (0..count)
                .map(|p| {
                    let frac = p as f64 / count as f64;
                    (0..=2 * radius)
                        .map(|j| {
                            let x = (j as f64 - radius as f64 - frac) * cutoff;
                            let t = (x / width).clamp(-1., 1.);
                            let win = match beta {
                                None => (t * PI / 2.).cos().powi(2),
                                Some(beta) => i0(beta * (1. - t * t).sqrt()) / norm,
                            };
                            let sinc = if x == 0. {
                                1.
                            } else {
                                (x * PI).sin() / (x * PI)
                            };
                            (sinc * cutoff * win) as f32
                        })
                        .collect()
                })
                .collect()
        };
        Self {
            input,
            output,
            radius,
            phases,
        }
    }
    pub fn is_identity(&self) -> bool {
        self.input == self.output
    }
    pub fn process(&self, x: &[f32]) -> Vec<f32> {
        if self.is_identity() {
            return x.to_owned();
        }
        let len = (x.len() * self.output).div_ceil(self.input);
        let mut y = Vec::with_capacity(len);
        let mut padded = vec![0.; x.len() + 2 * self.radius];
        padded[self.radius..self.radius + x.len()].copy_from_slice(x);
        for i in 0..len {
            let t = i * self.input;
            let pos = t / self.output;
            let phase = (t % self.output) * self.phases.len() / self.output;
            let weights = &self.phases[phase];
            let wave = &padded[pos..pos + weights.len()];
            let mut sum = [0f32; 8];
            let aligned = weights.len() / 8 * 8;
            for (a, b) in wave
                .as_chunks::<8>()
                .0
                .iter()
                .zip(weights.as_chunks::<8>().0)
            {
                for j in 0..8 {
                    sum[j] += a[j] * b[j]
                }
            }
            let mut sample = sum.into_iter().sum::<f32>();
            for j in aligned..weights.len() {
                sample += wave[j] * weights[j]
            }
            y.push(sample);
        }
        y
    }
}
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from != to
        && let Some(y) = super::soxr::process(x, from, to, 6)
    {
        return y;
    }
    Resampler::new(from, to, Quality::High).process(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rates_and_alias_rejection() {
        let x: Vec<_> = (0..4800)
            .map(|i| (i as f64 * 2. * PI * 12000. / 48000.).sin() as f32)
            .collect();
        let y = resample(&x, 48000, 16000);
        assert_eq!(y.len(), 1600);
        assert!(y[100..1500].iter().all(|v| v.abs() < 1e-4));
        for rate in [32000, 40000, 44100, 48000] {
            let y = resample(&[1.; 1600], 16000, rate);
            assert_eq!(y.len(), rate as usize / 10);
            assert!((y[y.len() / 2] - 1.).abs() < 1e-5);
        }
    }
}
