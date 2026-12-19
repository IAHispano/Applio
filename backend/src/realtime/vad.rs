use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{f32::consts::TAU, sync::Arc};
use webrtc_vad::{SampleRate, Vad, VadMode};

pub struct VoiceActivity {
    vad: Vad,
    frame: usize,
    noise: f32,
    remaining: usize,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
}
impl VoiceActivity {
    pub fn new(mode: u8, ms: usize) -> Self {
        let mode = match mode {
            0 => VadMode::Quality,
            1 => VadMode::LowBitrate,
            2 => VadMode::Aggressive,
            _ => VadMode::VeryAggressive,
        };
        let frame = 16 * ms;
        let fft = FftPlanner::new().plan_fft_forward((2 * frame).next_power_of_two());
        let window = (0..frame)
            .map(|i| 0.5 - 0.5 * (i as f32 * TAU / (frame - 1) as f32).cos())
            .collect();
        Self {
            vad: Vad::new_with_rate_and_mode(SampleRate::Rate16kHz, mode),
            frame,
            remaining: 0,
            noise: 0.0001,
            fft,
            window,
        }
    }

    /// WebRTC is tuned for conversation and may reject sustained singing.
    /// Keep a periodic signal only when most energy is in the voice band.
    fn periodic(&self, samples: &[i16]) -> bool {
        let mean = samples.iter().map(|&s| f32::from(s)).sum::<f32>() / samples.len() as f32;
        let x = samples
            .iter()
            .map(|&s| (f32::from(s) - mean) / 32767.)
            .collect::<Vec<_>>();
        let mut energy = vec![0.];
        for &v in &x {
            energy.push(energy.last().unwrap() + v * v);
        }
        let total = energy[x.len()];
        if total < (x.len() as f32) * (3. * self.noise).max(0.001).powi(2) {
            return false;
        }
        let n = self.fft.len();
        let mut spectrum = vec![Complex32::default(); n];
        for ((z, &v), &w) in spectrum.iter_mut().zip(&x).zip(&self.window) {
            z.re = v * w;
        }
        self.fft.process(&mut spectrum);
        let energy_bins = |a: &[Complex32]| a.iter().map(Complex32::norm_sqr).sum::<f32>();
        let lo = (70 * n).div_ceil(16000);
        if energy_bins(&spectrum[lo..=n / 4]) < 0.75 * energy_bins(&spectrum[..=n / 2]) {
            return false;
        }
        (14..(x.len() - 1).min(228)).any(|lag| {
            let dot = x[lag..].iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
            let norm = (energy[x.len() - lag] * (total - energy[lag]))
                .sqrt()
                .max(1e-12);
            dot >= 0.8 * norm
        })
    }

    pub fn active(&mut self, x: &[f32], rms: f32) -> bool {
        let mut frame = vec![0; self.frame];
        for chunk in x.chunks(self.frame) {
            frame.fill(0);
            for (i, &sample) in chunk.iter().enumerate() {
                frame[i] = (sample.clamp(-1., 1.) * 32767.) as i16;
            }
            if self.vad.is_voice_segment(&frame).unwrap_or(false) || self.periodic(&frame) {
                self.remaining = 3200;
                return true;
            }
        }
        if self.remaining > 0 {
            self.remaining = self.remaining.saturating_sub(x.len());
            return true;
        }
        self.noise = self.noise * 0.95 + 0.05 * rms.min(0.01);
        false
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn vowel_and_tail() {
        let mut v = super::VoiceActivity::new(3, 30);
        assert!(!v.active(&[0.; 555], 0.));
        let x = (0..480)
            .map(|i| (i as f32 * 220. * std::f32::consts::TAU / 16000.).sin() * 0.1)
            .collect::<Vec<_>>();
        assert!(v.active(&x, 0.07));
        assert!(v.active(&[0.; 480], 0.));
        for _ in 0..30 {
            v.active(&[0.; 480], 0.);
        }
        assert!(!v.active(&[0.; 480], 0.));
    }
}
