use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{f32::consts::TAU, sync::Arc};
use webrtc_vad::{SampleRate, Vad, VadMode};

const SAMPLES_PER_MS: usize = 16;
const MIN_FRAME: usize = 10 * SAMPLES_PER_MS;
const MAX_FRAME: usize = 3 * MIN_FRAME;
const HOLD: usize = 200 * SAMPLES_PER_MS;

pub struct VoiceActivity {
    vad: Vad,
    frame: usize,
    noise: f32,
    remaining: usize,
    fft: Arc<dyn Fft<f32>>,
    windows: [Vec<f32>; 3],
    spectrum: Vec<Complex32>,
    scratch: Vec<Complex32>,
}
impl VoiceActivity {
    pub fn new(mode: u8, ms: usize) -> Self {
        let mode = match mode {
            0 => VadMode::Quality,
            1 => VadMode::LowBitrate,
            2 => VadMode::Aggressive,
            _ => VadMode::VeryAggressive,
        };
        let frame = SAMPLES_PER_MS * ms;
        assert!(matches!(ms, 10 | 20 | 30));
        let fft = FftPlanner::new().plan_fft_forward((2 * frame).next_power_of_two());
        let windows = std::array::from_fn(|i| {
            let len = (i + 1) * MIN_FRAME;
            (0..len)
                .map(|j| 0.5 - 0.5 * (j as f32 * TAU / (len - 1) as f32).cos())
                .collect()
        });
        Self {
            vad: Vad::new_with_rate_and_mode(SampleRate::Rate16kHz, mode),
            frame,
            remaining: 0,
            noise: 0.0001,
            spectrum: vec![Complex32::default(); fft.len()],
            scratch: vec![Complex32::default(); fft.get_inplace_scratch_len()],
            fft,
            windows,
        }
    }

    /// WebRTC is tuned for conversation and may reject sustained singing.
    /// Keep a periodic signal only when most energy is in the voice band.
    fn periodic(&mut self, samples: &[i16]) -> bool {
        if samples.len() < MIN_FRAME {
            return false;
        }
        let mean = samples.iter().map(|&s| f32::from(s)).sum::<f32>() / samples.len() as f32;
        let mut signal = [0.; MAX_FRAME];
        let x = &mut signal[..samples.len()];
        let mut energy = [0.; MAX_FRAME + 1];
        for (i, &sample) in samples.iter().enumerate() {
            x[i] = (f32::from(sample) - mean) / 32767.;
            energy[i + 1] = energy[i] + x[i] * x[i];
        }
        let total = energy[x.len()];
        if total < (x.len() as f32) * (3. * self.noise).max(0.001).powi(2) {
            return false;
        }
        let n = self.fft.len();
        let spectrum = &mut self.spectrum;
        spectrum.fill(Complex32::default());
        let window = &self.windows[(x.len() - 1) / MIN_FRAME];
        for ((z, &v), &w) in spectrum.iter_mut().zip(x.iter()).zip(window) {
            z.re = v * w;
        }
        self.fft.process_with_scratch(spectrum, &mut self.scratch);
        let energy_bins = |a: &[Complex32]| a.iter().map(Complex32::norm_sqr).sum::<f32>();
        let lo = (70 * n).div_ceil(16000);
        if energy_bins(&spectrum[lo..=n / 4]) < 0.75 * energy_bins(&spectrum[..=n / 2]) {
            return false;
        }
        // Require at least 5 ms of overlapping audio. A correlation over
        // just two samples often looks periodic even for background noise.
        let max_lag = x.len().saturating_sub(5 * SAMPLES_PER_MS).min(228);
        (14..=max_lag).any(|lag| {
            let dot = x[lag..]
                .iter()
                .zip(x.iter())
                .map(|(a, b)| a * b)
                .sum::<f32>();
            let norm = (energy[x.len() - lag] * (total - energy[lag]))
                .sqrt()
                .max(1e-12);
            dot >= 0.8 * norm
        })
    }

    pub fn active(&mut self, x: &[f32], rms: f32) -> bool {
        let mut active = false;
        for chunk in x.chunks(self.frame) {
            // WebRTC accepts 10, 20 and 30 ms. A 50 ms block should advance
            // the detector by 30 + 20 ms, even if speech starts immediately.
            let mut pcm = [0i16; MAX_FRAME];
            let frame = &mut pcm[..chunk.len().next_multiple_of(MIN_FRAME)];
            for (dst, &sample) in frame.iter_mut().zip(chunk) {
                *dst = (sample.clamp(-1., 1.) * 32767.) as i16;
            }
            if self.vad.is_voice_segment(frame).unwrap_or(false)
                || self.periodic(&frame[..chunk.len()])
            {
                self.remaining = HOLD;
                active = true;
            } else if self.remaining > 0 {
                self.remaining = self.remaining.saturating_sub(chunk.len());
                active = true;
            }
        }
        if !active {
            self.noise = self.noise * 0.95 + 0.05 * rms.min(0.01);
        }
        active
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn speech_at_the_start_does_not_extend_beyond_a_long_pause() {
        let mut v = super::VoiceActivity::new(3, 30);
        let mut block = vec![0.; 16000];
        for (i, s) in block.iter_mut().take(960).enumerate() {
            *s = (i as f32 * 220. * std::f32::consts::TAU / 16000.).sin() * 0.1;
        }
        assert!(v.active(&block, 0.017));
        assert!(!v.active(&[0.; 480], 0.));
    }

    #[test]
    fn short_noise_frames_need_more_than_two_matching_samples() {
        let mut v = super::VoiceActivity::new(3, 10);
        let mut seed = 7u32;
        let mut last = 0i16;
        for _ in 0..32 {
            let frame = std::array::from_fn::<_, 160, _>(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let next = (seed >> 16) as i16 / 4;
                let sample = last + next;
                last = next;
                sample
            });
            assert!(!v.periodic(&frame));
        }
    }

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
