//! Synchronous overlap-add on the output device's sample clock.
use rustfft::{Fft, FftPlanner, num_complex::Complex64 as C};
use std::{
    f64::consts::{PI, TAU},
    sync::Arc,
};

pub struct Sola {
    tail: Vec<f32>,
    remaining: usize,
    fade: Vec<f64>,
    correlation: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
    fft: Arc<dyn Fft<f64>>,
    ifft: Arc<dyn Fft<f64>>,
    search: usize,
    // Correlation and phase alignment run sequentially on each device block.
    a: Vec<C>,
    b: Vec<C>,
    scratch: Vec<C>,
    delta: Vec<f64>,
    phase: Vec<f64>,
    powers: Vec<f64>,
    window: Vec<f64>,
}
impl Sola {
    pub fn new(size: usize, search: usize) -> Self {
        let mut plan = FftPlanner::<f64>::new();
        let n = (size + search).next_power_of_two();
        let fade: Vec<_> = (0..size)
            .map(|i| {
                (0.5 * PI * i as f64 / (size - 1).max(1) as f64)
                    .sin()
                    .powi(2)
            })
            .collect();
        let correlation = plan.plan_fft_forward(n);
        let inverse = plan.plan_fft_inverse(n);
        let fft = plan.plan_fft_forward(size);
        let ifft = plan.plan_fft_inverse(size);
        let scratch = [&correlation, &inverse, &fft, &ifft]
            .into_iter()
            .map(|f| f.get_inplace_scratch_len())
            .max()
            .unwrap();
        Self {
            tail: vec![0.; size],
            remaining: 0,
            search,
            window: fade.iter().map(|&f| (f * (1. - f)).sqrt()).collect(),
            fade,
            correlation,
            inverse,
            fft,
            ifft,
            a: vec![C::default(); n],
            b: vec![C::default(); n],
            scratch: vec![C::default(); scratch],
            delta: vec![0.; size / 2 + 1],
            phase: vec![0.; size],
            powers: vec![1.; size],
        }
    }
    pub fn reset(&mut self) {
        self.tail.fill(0.);
        self.remaining = 0;
    }
    pub fn silence(&mut self, block: usize) -> Vec<f32> {
        let mut y = vec![0.; block];
        let count = self.remaining.min(block);
        let start = self.tail.len() - self.remaining;
        for (i, s) in y[..count].iter_mut().enumerate() {
            *s = self.tail[start + i] * (1. - self.fade[start + i]) as f32;
        }
        self.remaining -= count;
        if self.remaining == 0 {
            self.tail.fill(0.);
        }
        y
    }
    fn offset(&mut self, x: &[f32]) -> usize {
        let len = self.tail.len();
        let (a, b) = (&mut self.a, &mut self.b);
        a.fill(C::default());
        b.fill(C::default());
        for (z, &s) in a.iter_mut().zip(&self.tail) {
            z.re = s.into();
        }
        for (z, &s) in b.iter_mut().zip(&x[..len + self.search]) {
            z.re = s.into();
        }
        self.correlation.process_with_scratch(a, &mut self.scratch);
        self.correlation.process_with_scratch(b, &mut self.scratch);
        for (dot, v) in a.iter_mut().zip(b.iter()) {
            *dot = dot.conj() * v;
        }
        self.inverse.process_with_scratch(a, &mut self.scratch);
        let power = |s: f32| f64::from(s).powi(2);
        let mut energy = x[..len].iter().copied().map(power).sum::<f64>();
        let (mut best, mut position) = (f64::NEG_INFINITY, 0);
        for i in 0..=self.search {
            let score = a[i].re / (energy.max(0.) + 1e-8).sqrt();
            if score > best {
                best = score;
                position = i;
            }
            if i < self.search {
                energy += power(x[i + len]) - power(x[i]);
            }
        }
        position
    }

    /// Interpolate each frequency bin's shortest phase arc. Expanding
    /// exp(i*delta*(t-1/2)) about the middle of the fade bounds the argument
    /// by pi/2. Pack two real Taylor terms per complex inverse FFT.
    /// The even and odd terms use the real and imaginary channels.
    fn phase_blend(&mut self, x: &mut [f32]) {
        let n = x.len();
        let (a, b) = (&mut self.a[..n], &mut self.b[..n]);
        for (i, &sample) in x.iter().enumerate() {
            a[i] = C::new(self.tail[i] as f64 * self.window[i], 0.);
            b[i] = C::new(sample as f64 * self.window[i], 0.);
        }
        self.fft.process_with_scratch(a, &mut self.scratch);
        self.fft.process_with_scratch(b, &mut self.scratch);
        let delta = &mut self.delta;
        for i in 0..=n / 2 {
            let shift = b[i].arg() - a[i].arg();
            delta[i] = shift - TAU * (shift / TAU + 0.5).floor();
            let mult = if i == 0 || i * 2 == n { 1. } else { 2. };
            a[i] = C::from_polar(
                (a[i].norm() + b[i].norm()) * mult,
                a[i].arg() + 0.5 * delta[i],
            );
        }
        a[n / 2 + 1..].fill(C::default());
        let (phase, powers) = (&mut self.phase, &mut self.powers);
        phase.fill(0.);
        powers.fill(1.);
        for k in (0..12).step_by(2) {
            // Recover each real spectrum by conjugate symmetry. The next
            // coefficient is i*d/(k+1) times the current one.
            for (i, &d) in delta.iter().enumerate() {
                let r = d / (k + 1) as f64;
                let v = a[i];
                if i == 0 || 2 * i == n {
                    b[i] = C::new(v.re, -v.im * r);
                } else {
                    b[i] = v * (0.5 * (1. - r));
                    b[n - i] = v.conj() * (0.5 * (1. + r));
                }
                a[i] = v * (-r * d / (k + 2) as f64);
            }
            self.ifft.process_with_scratch(b, &mut self.scratch);
            for j in 0..n {
                let t = j as f64 / n as f64 - 0.5;
                phase[j] += (b[j].re + t * b[j].im) * powers[j];
                powers[j] *= t * t;
            }
        }
        // The last (twelfth-order) term has no partner.
        self.ifft.process_with_scratch(a, &mut self.scratch);
        for i in 0..n {
            phase[i] += a[i].re * powers[i];
        }
        for i in 0..n {
            let f = self.fade[i];
            x[i] = (self.tail[i] as f64 * (1. - f).powi(2)
                + x[i] as f64 * f * f
                + self.window[i] * phase[i] / n as f64) as f32;
        }
    }

    pub fn process(&mut self, mut x: Vec<f32>, block: usize, phase: bool) -> Vec<f32> {
        let n = self.tail.len();
        let size = block + self.search + n;
        x.resize(size, 0.);
        if self.remaining != n {
            self.reset();
        }
        let onset = self.tail.iter().all(|&s| s == 0.);
        let offset = if onset { 0 } else { self.offset(&x) };
        x.copy_within(offset..offset + n + block, 0);
        if phase {
            self.phase_blend(&mut x[..n]);
        } else if onset {
            let hop = (self.search / 3).max(1);
            let peak = crate::audio::peak(&x[..block]);
            let start = if peak > 1e-4 {
                x[..block]
                    .chunks(hop)
                    .position(|v| crate::audio::peak(v) > peak * 0.1)
                    .unwrap_or(0)
                    * hop
            } else {
                0
            };
            x[..start].fill(0.);
            for (s, &f) in x[start..block].iter_mut().zip(&self.fade) {
                *s *= f as f32;
            }
        } else {
            for (i, sample) in x.iter_mut().take(n).enumerate() {
                *sample = *sample * self.fade[i] as f32 + self.tail[i] * (1. - self.fade[i]) as f32;
            }
        }
        self.tail.copy_from_slice(&x[block..block + n]);
        self.remaining = n;
        x.truncate(block);
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn align_and_drain() {
        let mut s = Sola::new(481, 48);
        s.tail = (0..481).map(|i| ((i * i) as f32 * 0.0032).sin()).collect();
        let mut x = vec![0.; 529];
        x[17..498].copy_from_slice(&s.tail);
        assert_eq!(s.offset(&x), 17);
        let mut same = s.tail.clone();
        s.phase_blend(&mut same);
        assert!(same.iter().zip(&s.tail).all(|(a, b)| (a - b).abs() < 2e-6));
        s.remaining = 481;
        for _ in 0..5 {
            s.silence(100);
        }
        assert!(s.silence(100).iter().all(|&s| s == 0.));
    }
    #[test]
    fn phase_matches_direct_sum() {
        for n in [28, 39] {
            let mut s = Sola::new(n, 3);
            s.tail = (0..n).map(|i| (i as f32 * 0.53).sin()).collect();
            let mut b = (0..n).map(|i| (i as f32 * 1.77).cos()).collect::<Vec<_>>();
            let spec = |x: &[f32]| {
                let mut z = x
                    .iter()
                    .zip(&s.fade)
                    .map(|(&v, &f)| C::new(v as f64 * (f * (1. - f)).sqrt(), 0.))
                    .collect::<Vec<_>>();
                s.fft.process(&mut z);
                z
            };
            let (fa, fb) = (spec(&s.tail), spec(&b));
            let original = b.clone();
            s.phase_blend(&mut b);
            for i in 0..n {
                let correction = (0..=n / 2)
                    .map(|k| {
                        let d = fb[k].arg() - fa[k].arg();
                        let delta = d - TAU * (d / TAU + 0.5).floor();
                        let mul = if k == 0 || k * 2 == n { 1. } else { 2. };
                        mul * (fa[k].norm() + fb[k].norm())
                            * ((TAU * k as f64 + delta) * i as f64 / n as f64 + fa[k].arg()).cos()
                    })
                    .sum::<f64>();
                let f = s.fade[i];
                let result = s.tail[i] as f64 * (1. - f).powi(2)
                    + original[i] as f64 * f * f
                    + correction * (f * (1. - f)).sqrt() / n as f64;
                assert!((b[i] as f64 - result).abs() < 1e-6);
            }
        }
    }
}
