use super::*;
use anyhow::ensure;
use ort::{session::Session, value::Tensor as OrtTensor};

pub struct Swift(Session);
const HOP: usize = 256;
const WINDOW: usize = 1875;
impl Swift {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        Ok(Self(crate::runtime::ort_session(path, device)?))
    }
    pub fn infer(&mut self, audio: &[f32], threshold: f32) -> Result<Vec<f32>> {
        let n = audio.len() / HOP;
        if n == 0 {
            return Ok(vec![0.; audio.len() / 160]);
        }
        let mut pitch = Vec::with_capacity(n);
        let mut confidence = Vec::with_capacity(n);
        for start in (0..n).step_by(WINDOW) {
            let end = (start + WINDOW).min(n);
            let left = start.saturating_sub(11);
            let right = if end < n {
                ((end + 10) * HOP).min(audio.len())
            } else {
                audio.len()
            };
            let wave = &audio[left * HOP..right];
            let out = self.0.run(ort::inputs![
                "audio"=>OrtTensor::from_array(([1,wave.len()],wave.to_vec()))?,
                "fmin"=>OrtTensor::from_array((Vec::<usize>::new(),vec![50f32]))?,
                "fmax"=>OrtTensor::from_array((Vec::<usize>::new(),vec![1100f32]))?
            ])?;
            let pred = out["pitch"].try_extract_tensor::<f64>()?.1;
            let conf = out["confidence"].try_extract_tensor::<f32>()?.1;
            ensure!(
                pred.len() >= end - left && conf.len() >= end - left,
                "SWIFT returned too few frames"
            );
            for i in start - left..end - left {
                let silent = wave[i * HOP..(i + 1) * HOP].iter().all(|x| x.abs() < 1e-3);
                pitch.push(pred[i] as f32);
                confidence.push(if silent { 0. } else { conf[i] });
            }
        }
        repair(&mut pitch, &mut confidence, threshold);
        let voiced: Vec<_> = (0..n)
            .filter(|&i| confidence[i] >= threshold && pitch[i].is_finite() && pitch[i] > 0.)
            .collect();
        let mut result = vec![0.; audio.len() / 160];
        if voiced.is_empty() {
            return Ok(result);
        }
        let mut right = 0;
        for (frame, hz) in result.iter_mut().enumerate() {
            let t = frame as f64 * 160. / HOP as f64;
            if t > (n - 1) as f64 {
                break;
            }
            let i = t as usize;
            let alpha = t.fract() as f32;
            let c = confidence[i] * (1. - alpha) + confidence[(i + 1).min(n - 1)] * alpha;
            if c < threshold {
                continue;
            }
            while right + 1 < voiced.len() && (voiced[right] as f64) < t {
                right += 1
            }
            let (a, b) = (voiced[right.saturating_sub(1)], voiced[right]);
            if a == b || t >= b as f64 {
                *hz = pitch[b];
                continue;
            }
            let blend = (t - a as f64) / (b - a) as f64;
            *hz = ((pitch[a] as f64).log2() * (1. - blend) + (pitch[b] as f64).log2() * blend)
                .exp2() as f32;
        }
        Ok(result)
    }
}
fn repair(p: &mut [f32], c: &mut [f32], threshold: f32) {
    let error = |a: f32, b: f32| ((a / b).log2() * 1200.).abs();
    let mut i = 1;
    while i + 1 < p.len() {
        let mut j = i;
        let f = if error(p[i - 1], 2. * p[i]) < error(p[i - 1], 3. * p[i]) {
            2.
        } else {
            3.
        };
        if c[i - 1] >= 0.5 && p[i - 1] > 0. {
            while j < p.len() && j - i < 63 && p[j] > 0. && (0.3..0.95).contains(&c[j]) {
                let prev = if j == i { p[i - 1] } else { p[j - 1] * f };
                if error(p[j] * f, prev) > 100. {
                    break;
                }
                j += 1;
            }
        }
        if j > i
            && j < p.len()
            && c[j] >= 0.5
            && error(p[j], p[j - 1] * f) <= 100.
            && error(p[j], p[i - 1]) <= 150.
        {
            for k in i..j {
                if (50.0..=1100.).contains(&(p[k] * f)) {
                    p[k] *= f;
                    c[k] = c[k].max(threshold);
                }
            }
            i = j;
        }
        i += 1;
    }
}
