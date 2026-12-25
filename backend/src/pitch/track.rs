use super::*;
use crate::{audio, resources, settings};
use anyhow::{Context, bail, ensure};
use serde::Deserialize;

#[derive(Default, Clone, Copy)]
pub enum Purpose {
    #[default]
    Offline,
    Training,
    Realtime,
    Analysis,
}
enum Predictor {
    Rmvpe(Box<Rmvpe>),
    Fcpe(Box<Fcpe>),
    Crepe(Crepe),
    Swift(Swift),
}
#[derive(Deserialize)]
struct HighRegister {
    enabled: bool,
    mode: String,
    f0_ceil: f32,
}
pub struct PitchTracker {
    models: Vec<Predictor>,
    high: Option<HighRegister>,
    #[cfg(cuda_graphs)]
    side: Option<crate::runtime::graph::PitchStream>,
}
impl PitchTracker {
    pub fn load(method: &str, device: Device, purpose: Purpose) -> Result<Self> {
        let method = method.to_ascii_lowercase();
        let names = if let Some(inner) = method
            .strip_prefix("hybrid[")
            .and_then(|s| s.strip_suffix(']'))
        {
            let names = inner.split('+').collect::<Vec<_>>();
            ensure!(
                (2..=4).contains(&names.len()),
                "hybrid expects 2 to 4 predictors"
            );
            names
        } else {
            vec![method.as_str()]
        };
        let mut models = Vec::new();
        for name in names {
            models.push(match name {
                "rmvpe" => Predictor::Rmvpe(Box::new(Rmvpe::load(
                    &resources::predictor("rmvpe.pt")?,
                    device,
                )?)),
                "fcpe" => Predictor::Fcpe(Box::new(Fcpe::load(
                    &resources::predictor("fcpe.pt")?,
                    device,
                )?)),
                "crepe" | "crepe-tiny" => Predictor::Crepe(Crepe::load(
                    &settings::models().join("predictors"),
                    name == "crepe-tiny",
                    if device == Device::Mps {
                        Device::Cpu
                    } else {
                        device
                    },
                )?),
                "swift" | "swiftf0" | "swift-f0" => {
                    Predictor::Swift(Swift::load(&resources::predictor("swift.onnx")?, device)?)
                }
                _ => bail!("unknown F0 method {name}"),
            })
        }
        let high = match purpose {
            Purpose::Realtime | Purpose::Analysis => None,
            _ => {
                let mut cfg: HighRegister =
                    serde_json::from_value(settings::config()?["rmvpe_high_register"].clone())?;
                if matches!(purpose, Purpose::Training) {
                    cfg.mode = "true_pitch".into()
                }
                cfg.enabled.then_some(cfg)
            }
        };
        if matches!(purpose, Purpose::Realtime) && crate::runtime::graph::enabled(device) {
            for model in &mut models {
                if let Predictor::Rmvpe(rm) = model {
                    rm.enable_replay();
                }
            }
        }
        Ok(Self {
            models,
            high,
            #[cfg(cuda_graphs)]
            side: if matches!(purpose, Purpose::Realtime) && method == "rmvpe" {
                crate::runtime::graph::PitchStream::prepare(device)
            } else {
                None
            },
        })
    }
    #[cfg(cuda_graphs)]
    pub(crate) fn uses_side_stream(&self) -> bool {
        self.side.is_some()
    }

    pub(crate) fn deterministic(&self) -> bool {
        // CREPE dithers pitch estimates on every call, including hybrid runs.
        !self.models.iter().any(|m| matches!(m, Predictor::Crepe(_)))
    }

    pub fn extract(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
        Ok(self.extract_with_conf(audio)?.0)
    }

    /// Extract 100 Hz pitch (Hz) alongside continuous voicing confidence `[0, 1]`.
    pub fn extract_with_conf(&mut self, audio: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(!audio.is_empty(), "no audio for pitch extraction");
        #[cfg(cuda_graphs)]
        let _stream = self.side.as_mut().map(|side| side.enter());
        let mut tracks = Vec::new();
        let mut confs: Vec<Vec<f32>> = Vec::new();
        for model in &mut self.models {
            let (values, conf) = match model {
                Predictor::Swift(sw) => {
                    let v = sw.infer(audio, 0.5)?;
                    let c = v.iter().map(|&f| if f > 1.0 { 1.0 } else { 0.0 }).collect();
                    (v, c)
                }
                Predictor::Fcpe(fc) => {
                    let v = windows(audio, |x| fc.infer(x, 0.006))?;
                    let c = v.iter().map(|&f| if f > 1.0 { 1.0 } else { 0.0 }).collect();
                    (v, c)
                }
                Predictor::Crepe(cr) => {
                    let v = windows(audio, |x| cr.infer(x))?;
                    let c = v.iter().map(|&f| if f > 1.0 { 1.0 } else { 0.0 }).collect();
                    (v, c)
                }
                Predictor::Rmvpe(rm) => {
                    let (mut normal, conf) = windows_pair(audio, |x| rm.infer_with_conf(x, 0.03))?;
                    if let Some(cfg) = &self.high {
                        let guide = windows(audio, |x| {
                            let slower = audio::resample(x, 16000, 32000);
                            Ok(rm
                                .infer(&slower, 0.03)?
                                .into_iter()
                                .step_by(2)
                                .map(|p| 2. * p)
                                .collect())
                        })?;
                        for (v, g) in normal.iter_mut().zip(guide) {
                            *v = cfg.correct(*v, g);
                        }
                    }
                    (normal, conf)
                }
            };
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "non-finite F0 estimate"
            );
            tracks.push(values);
            confs.push(conf);
        }
        if tracks.len() == 1 {
            return Ok((tracks.pop().unwrap(), confs.pop().unwrap()));
        }
        let n = tracks
            .iter()
            .map(Vec::len)
            .min()
            .context("missing pitch model")?;
        let mut frame = vec![0.; tracks.len()];
        let f0 = (0..n)
            .map(|i| {
                for (dest, track) in frame.iter_mut().zip(&tracks) {
                    *dest = track[i]
                }
                median(&mut frame)
            })
            .collect();
        let conf = (0..n)
            .map(|i| confs.iter().map(|c| c[i]).sum::<f32>() / confs.len().max(1) as f32)
            .collect();
        Ok((f0, conf))
    }

    pub fn for_conversion(&mut self, x: &[f32], tuning: Tuning) -> Result<Vec<f32>> {
        let mut track = self.normalized_pitch(x)?;
        tuning.apply(&mut track);
        Ok(track)
    }

    pub(crate) fn normalized_pitch(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        Ok(self.normalized_pitch_with_conf(x)?.0)
    }

    pub(crate) fn normalized_pitch_with_conf(&mut self, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut levels: Vec<_> = x.iter().map(|x| x.abs()).collect();
        let pos = (levels.len().saturating_sub(1)) as f64 * 0.999;
        let i = pos.floor() as usize;
        ensure!(!levels.is_empty(), "empty audio");
        let (_, v, right) = levels.select_nth_unstable_by(i, f32::total_cmp);
        let next = right.iter().copied().min_by(f32::total_cmp).unwrap_or(*v);
        let scale = *v + (next - *v) * pos.fract() as f32;
        drop(levels);
        if scale > 0. {
            self.extract_with_conf(&x.iter().map(|v| v / scale).collect::<Vec<_>>())
        } else {
            self.extract_with_conf(x)
        }
    }
}

fn windows_pair(
    audio: &[f32],
    mut infer: impl FnMut(&[f32]) -> Result<(Vec<f32>, Vec<f32>)>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    const N: usize = 1000;
    const H: usize = 160;
    const PAD: usize = 100;
    if audio.len() <= N * H {
        return infer(audio);
    }
    let count = audio.len() / H + 1;
    let mut f0_out = Vec::with_capacity(count);
    let mut conf_out = Vec::with_capacity(count);
    for start in (0..count - 1).step_by(N) {
        let end = if start + N >= count - 1 {
            count
        } else {
            start + N
        };
        let left = start.saturating_sub(PAD);
        let right = ((end + PAD) * H).min(audio.len());
        let (values, confs) = infer(&audio[left * H..right])?;
        f0_out.extend_from_slice(
            values
                .get(start - left..end - left)
                .context("F0 window is too short")?,
        );
        conf_out.extend_from_slice(
            confs
                .get(start - left..end - left)
                .context("VUV window is too short")?,
        );
    }
    Ok((f0_out, conf_out))
}

/// Ten seconds plus one second of context at each internal boundary. The
/// overall frame clock must be independent of how many windows are needed.
fn windows(audio: &[f32], mut infer: impl FnMut(&[f32]) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
    const N: usize = 1000;
    const H: usize = 160;
    const PAD: usize = 100;
    if audio.len() <= N * H {
        return infer(audio);
    }
    let count = audio.len() / H + 1;
    let mut result = Vec::with_capacity(count);
    for start in (0..count - 1).step_by(N) {
        let end = if start + N >= count - 1 {
            count
        } else {
            start + N
        };
        let left = start.saturating_sub(PAD);
        let right = ((end + PAD) * H).min(audio.len());
        let values = infer(&audio[left * H..right])?;
        result.extend_from_slice(
            values
                .get(start - left..end - left)
                .context("F0 window is too short")?,
        );
    }
    Ok(result)
}
impl HighRegister {
    fn correct(&self, value: f32, guide: f32) -> f32 {
        if guide <= 0. {
            return value;
        }
        let close = |v: f32| (1200. * (v / guide).log2()).abs() < 150.;
        if close(value) {
            return value;
        }
        let double = close(2. * value);
        if self.mode == "fold" {
            if (!double && guide >= 990.) || (value == 0. && guide >= 900.) {
                return guide / 2.;
            }
        } else {
            if double && guide >= 460. && 2. * value <= self.f0_ceil {
                return 2. * value;
            }
            if !double && guide <= self.f0_ceil && (guide >= 990. || (value == 0. && guide >= 460.))
            {
                return guide;
            }
        }
        value
    }
}
fn median(v: &mut [f32]) -> f32 {
    let n = v.len();
    let (left, &mut middle, _) = v.select_nth_unstable_by(n / 2, f32::total_cmp);
    if n % 2 == 1 {
        middle
    } else {
        (middle + left.iter().copied().max_by(f32::total_cmp).unwrap()) / 2.
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Tuning {
    pub semitones: f32,
    pub autotune: Option<f32>,
    pub target: Option<f32>,
}
impl Tuning {
    pub fn apply(&self, f0: &mut [f32]) {
        if let Some(strength) = self.autotune {
            let notes: [f32; 54] = std::array::from_fn(|i| {
                ((440. * ((i as f64 - 38.) / 12.).exp2()) * 100.).round() as f32 / 100.
            });
            for hz in f0.iter_mut() {
                if *hz <= 0. {
                    continue;
                }
                let i = notes.partition_point(|v| v < hz);
                let a = notes[i.saturating_sub(1)];
                let b = notes[i.min(notes.len() - 1)];
                let nearest = if (*hz - a).abs() <= (b - *hz).abs() {
                    a
                } else {
                    b
                };
                *hz += (nearest - *hz) * strength;
            }
        }
        let mut shift = self.semitones;
        if let Some(target) = self.target {
            let valid: Vec<_> = f0
                .iter()
                .enumerate()
                .filter(|(_, hz)| **hz > 0.)
                .map(|(i, &v)| (i, v))
                .collect();
            if valid.len() >= 2 {
                let mut filled = vec![valid[0].1; f0.len()];
                for pair in valid.windows(2) {
                    let [(i, a), (j, b)] = [pair[0], pair[1]];
                    for (k, v) in filled[i..j].iter_mut().enumerate() {
                        *v = a + (b - a) * k as f32 / (j - i) as f32
                    }
                }
                let &(i, last) = valid.last().unwrap();
                filled[i..].fill(last);
                shift += (12. * (target / median(&mut filled)).log2())
                    .round_ties_even()
                    .clamp(-12., 12.);
            }
        }
        let factor = (shift / 12.).exp2();
        for hz in f0 {
            *hz *= factor
        }
    }
}
/// The original streaming worker applies the 50 and 1100 cutoffs
/// directly to mel values. Training and file inference use mel cutoffs.
pub fn stream_coarse(hz: &[f32]) -> Vec<i64> {
    hz.iter()
        .map(|&f| {
            let mel = 1127.0 * (1.0 + f / 700.0).ln();
            ((mel - 50.) * 254. / 1050. + 1.)
                .clamp(1., 255.)
                .round_ties_even() as i64
        })
        .collect()
}

/// RVC encodes 50–1100 Hz in 255 bins uniformly spaced in mel.
/// Convert both endpoints with the same transform as the samples. The
/// common mel scale factor cancels when normalizing to the interval.
pub fn coarse(hz: &[f32]) -> Vec<i64> {
    let mel = |f: f64| (1. + f / 700.).ln();
    let (low, high) = (mel(50.), mel(1100.));
    hz.iter()
        .map(|&f| {
            ((mel(f as f64) - low) * 254. / (high - low) + 1.)
                .clamp(1., 255.)
                .round_ties_even() as i64
        })
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_boundaries() -> Result<()> {
        for n in [159999, 160000, 160001, 320000, 321122] {
            let x = (0..n).map(|i| i as f32).collect::<Vec<_>>();
            let track = windows(&x, |v| {
                Ok((0..=v.len() / 160)
                    .map(|i| v[0] + (i * 160) as f32)
                    .collect())
            })?;
            assert_eq!(track.len(), 1 + n / 160);
            assert!(
                track
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == (i * 160) as f32)
            );
        }
        Ok(())
    }
    #[test]
    fn pitch_bins_round_trip_the_model_scale() {
        // Construct the frequencies independently via the inverse mel scale.
        let min = 2595. * (1. + 50. / 700_f64).log10();
        let max = 2595. * (1. + 1100. / 700_f64).log10();
        let frequencies: Vec<_> = (0..255)
            .map(|i| {
                let mel = min + (max - min) * i as f64 / 254.;
                (700. * (10_f64.powf(mel / 2595.) - 1.)) as f32
            })
            .collect();
        assert_eq!(coarse(&frequencies), (1..=255).collect::<Vec<_>>());
    }
    #[test]
    fn tuning_and_unvoiced() {
        let mut hz = [0., 219., 442., 120.];
        Tuning {
            semitones: 12.,
            autotune: Some(1.),
            target: None,
        }
        .apply(&mut hz);
        assert_eq!(&hz[..3], &[0., 440., 880.]);
        assert_eq!(coarse(&[0., 50., 1100., 1440.]), [1, 1, 255, 255]);
    }
}
