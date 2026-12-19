//! Shared differentiable STFT and mel filter banks for training and F0.
use tch::{Device, Kind, Tensor};

#[derive(Clone, Copy)]
pub enum Scale {
    Slaney,
    Htk,
}
impl Scale {
    fn mel(self, hz: f64) -> f64 {
        match self {
            Self::Htk => 2595. * (1. + hz / 700.).log10(),
            Self::Slaney if hz >= 1000. => 15. + (hz / 1000.).ln() * 27. / 6.4f64.ln(),
            Self::Slaney => hz / (200. / 3.),
        }
    }
    fn hz(self, mel: f64) -> f64 {
        match self {
            Self::Htk => 700. * (10f64.powf(mel / 2595.) - 1.),
            Self::Slaney if mel >= 15. => 1000. * ((mel - 15.) * (6.4f64.ln() / 27.)).exp(),
            Self::Slaney => mel * (200. / 3.),
        }
    }
}

/// Slaney area normalization is also used with the HTK frequency scale by RMVPE.
pub fn filters(sr: i64, fft: i64, count: i64, lo: f64, hi: f64, scale: Scale) -> Tensor {
    let start = scale.mel(lo);
    let step = (scale.mel(hi) - start) / (count + 1) as f64;
    let edges: Vec<_> = (0..count + 2)
        .map(|i| scale.hz(start + i as f64 * step))
        .collect();
    let mut weights = Vec::with_capacity((count * (fft / 2 + 1)) as usize);
    for e in edges.windows(3) {
        let norm = 2. / (e[2] - e[0]);
        for i in 0..=fft / 2 {
            let hz = i as f64 * sr as f64 / fft as f64;
            let left = (hz - e[0]) / (e[1] - e[0]);
            let right = (e[2] - hz) / (e[2] - e[1]);
            let value = left.min(right).max(0.) as f32;
            weights.push((f64::from(value) * norm) as f32);
        }
    }
    Tensor::from_slice(&weights).view([count, -1])
}

pub struct Mel {
    pub fft: i64,
    pub hop: i64,
    pub window: Tensor,
    pub basis: Tensor,
}
impl Mel {
    pub fn new(fft: i64, hop: i64, win: i64, basis: Tensor, device: Device) -> Self {
        let d = if device == Device::Mps {
            Device::Cpu
        } else {
            device
        };
        Self {
            fft,
            hop,
            window: Tensor::hann_window(win, (Kind::Float, d)),
            basis: basis.to_device(device),
        }
    }
    pub fn magnitude(&self, y: &Tensor, center: bool, eps: f64) -> Tensor {
        let pad = if center {
            self.fft / 2
        } else {
            (self.fft - self.hop) / 2
        };
        let y = y.to_device(self.window.device()).to_kind(Kind::Float);
        let y = if y.size()[1] > pad {
            y.reflection_pad1d([pad, pad])
        } else {
            let end = pad.max(self.fft - y.size()[1] - pad);
            y.constant_pad_nd([pad, end])
        };
        let fft = y.stft_center(
            self.fft,
            self.hop,
            self.window.size()[0],
            Some(&self.window),
            false,
            "reflect",
            false,
            true,
            true,
            false,
        );
        (fft.real().square() + fft.imag().square() + eps)
            .sqrt()
            .to_device(self.basis.device())
    }
    pub fn log(&self, mag: &Tensor) -> Tensor {
        self.basis.matmul(mag).clamp_min(1e-5).log()
    }
    pub fn pitch(device: Device, rmvpe: bool) -> Self {
        let (lo, scale) = if rmvpe {
            (30., Scale::Htk)
        } else {
            (0., Scale::Slaney)
        };
        let mut mel = Self::new(
            1024,
            160,
            1024,
            filters(16000, 1024, 128, lo, 8000., scale),
            device,
        );
        // Python RMVPE creates the window on the CPU before transferring
        // it. GPU sin/cos rounding can change the winning pitch bin.
        if rmvpe && device.is_cuda() {
            mel.window = Tensor::hann_window(1024, (Kind::Float, Device::Cpu)).to_device(device);
        }
        mel
    }
}
