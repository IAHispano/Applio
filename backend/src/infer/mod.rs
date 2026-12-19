//! Shared model session and offline conversion.
mod options;
use crate::{
    audio::{self, Audio, Cleanup, Formant},
    hubert::Hubert,
    index::Index,
    model::Synthesizer,
    onnx::{Hybrid, Onnx},
    pitch::{self, PitchTracker, Purpose, Tuning},
    resources, settings,
};
use anyhow::{Context, Result, ensure};
pub use options::{Format, Options, Stage};
use std::path::{Path, PathBuf};
use tch::{Device, Tensor};

const HOP: usize = 160;
const PAD: usize = 16000;
pub enum Voice {
    Torch(Box<Synthesizer>),
    Hybrid(Box<Hybrid>),
    Onnx(Box<Onnx>),
}
impl Voice {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("onnx"))
        {
            Ok(Self::Onnx(Box::new(Onnx::load(path, device)?)))
        } else {
            Ok(Self::Torch(Box::new(Synthesizer::load(path, device)?)))
        }
    }
    pub fn rate(&self) -> u32 {
        match self {
            Self::Torch(n) => n.config.sr as u32,
            Self::Onnx(n) => n.rate,
            Self::Hybrid(n) => n.network.config.sr as u32,
        }
    }
    pub fn f0(&self) -> bool {
        match self {
            Self::Torch(n) => n.config.f0,
            Self::Onnx(n) => n.f0,
            Self::Hybrid(_) => true,
        }
    }
    pub fn v1(&self) -> bool {
        match self {
            Self::Torch(n) => n.config.model.text_enc_hidden_dim == 256,
            Self::Onnx(n) => n.v1,
            Self::Hybrid(n) => n.network.config.model.text_enc_hidden_dim == 256,
        }
    }
    pub fn render(
        &mut self,
        x: &Tensor,
        coarse: Option<&Tensor>,
        fine: Option<&Tensor>,
        sid: i64,
        skip: i64,
        decoder_fp16: bool,
    ) -> Result<Tensor> {
        match self {
            Self::Torch(n)
                if decoder_fp16
                    && x.device().is_cuda()
                    && n.config.vocoder != crate::model::Vocoder::Refine =>
            {
                let (z, hz, g) = n.latent(x, coarse, fine, sid, skip)?;
                Ok(crate::runtime::Precision::Fp16
                    .autocast(|| n.decoder.forward(&z, hz.as_ref(), &g))
                    .to_kind(tch::Kind::Float))
            }
            Self::Torch(n) => n.infer(x, coarse, fine, sid, skip),
            Self::Onnx(n) => n.infer(x, coarse, fine, sid, skip),
            Self::Hybrid(n) => n.infer(x, coarse, fine, sid, skip),
        }
    }
}

#[derive(Default)]
struct StreamGraphs {
    encoder: crate::runtime::graph::Replay,
    voice: crate::runtime::graph::Replay,
    render_key: Option<(i64, i64, bool)>,
}
pub struct Converter {
    graphs: Option<StreamGraphs>,
    pub(crate) voice: Voice,
    embedder: Hubert,
    pub predictor: Option<PitchTracker>,
    index: Option<Index>,
    stream_index: Option<crate::index::StreamIndex>,
    voice_stamp: Option<(u64, std::time::SystemTime)>,
    index_stamp: Option<(u64, std::time::SystemTime)>,
    pub options: Options,
    pub device: Device,
}
fn stamp(path: &Path) -> Option<(u64, std::time::SystemTime)> {
    let meta = settings::resolve(path).ok()?.metadata().ok()?;
    Some((meta.len(), meta.modified().ok()?))
}
pub fn load_index(path: Option<&Path>) -> Result<Option<Index>> {
    let Some(path) = path.filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(None);
    };
    let mut path = settings::resolve(path)?;
    if !path.is_file()
        && let Some(file) = path.file_name().and_then(|s| s.to_str())
    {
        path = path.with_file_name(file.replace("trained", "added"));
    }
    Ok(Some(Index::load(&path)?))
}
impl Converter {
    pub fn new(options: Options, device: Device, purpose: Purpose) -> Result<Self> {
        options.validate()?;
        let voice = Voice::from_options(&options, device)?;
        voice.validate_speaker(options.sid)?;
        let index = if options.index_rate > 0. {
            load_index(options.index_path.as_deref())?
        } else {
            None
        };
        let predictor = if voice.f0() {
            Some(PitchTracker::load(&options.f0_method, device, purpose)?)
        } else {
            None
        };
        let path = resources::embedder(
            &options.embedder_model,
            options.embedder_model_custom.as_deref(),
        )?;
        let embedder = Hubert::load(path, device)?;
        Ok(Self {
            graphs: (matches!(purpose, Purpose::Realtime)
                && crate::runtime::graph::enabled(device))
            .then(StreamGraphs::default),
            stream_index: if matches!(purpose, Purpose::Realtime) {
                index
                    .as_ref()
                    .and_then(|i| crate::index::StreamIndex::new(i, device))
            } else {
                None
            },
            voice_stamp: stamp(&options.pth_path),
            index_stamp: options.index_path.as_deref().and_then(stamp),
            voice,
            index,
            predictor,
            embedder,
            device,
            options,
        })
    }

    /// Prepare all changed dependencies before mutating a live session.
    pub fn reconfigure(&mut self, options: Options, purpose: Purpose) -> Result<()> {
        options.validate()?;
        let old = &self.options;
        let device = self.device;
        let voice_stamp = stamp(&options.pth_path);
        let index_stamp = options.index_path.as_deref().and_then(stamp);
        let voice = (options.pth_path != old.pth_path
            || self.voice_stamp != voice_stamp
            || options.inference_engine != old.inference_engine
            || options.onnx_precision != old.onnx_precision)
            .then(|| Voice::from_options(&options, device))
            .transpose()?;
        let next = voice.as_ref().unwrap_or(&self.voice);
        next.validate_speaker(options.sid)?;
        let enable_index = options.index_rate > 0.;
        let index = if enable_index
            && (old.index_path != options.index_path
                || self.index_stamp != index_stamp
                || self.index.is_none())
        {
            Some(load_index(options.index_path.as_deref())?)
        } else if !enable_index {
            Some(None)
        } else {
            None
        };
        let predictor = if !next.f0() {
            Some(None)
        } else if old.f0_method != options.f0_method || self.predictor.is_none() {
            Some(Some(PitchTracker::load(
                &options.f0_method,
                device,
                purpose,
            )?))
        } else {
            None
        };
        let embedder = if old.embedder_model != options.embedder_model
            || old.embedder_model_custom != options.embedder_model_custom
        {
            Some(Hubert::load(
                resources::embedder(
                    &options.embedder_model,
                    options.embedder_model_custom.as_deref(),
                )?,
                device,
            )?)
        } else {
            None
        };
        if (voice.is_some() || embedder.is_some())
            && let Some(cache) = &mut self.graphs
        {
            *cache = StreamGraphs::default();
        }
        if let Some(v) = voice {
            self.voice = v;
        }
        if let Some(v) = index {
            self.stream_index = if matches!(purpose, Purpose::Realtime) {
                v.as_ref()
                    .and_then(|i| crate::index::StreamIndex::new(i, device))
            } else {
                None
            };
            self.index = v;
        }
        if let Some(v) = predictor {
            self.predictor = v;
        }
        if let Some(v) = embedder {
            self.embedder = v;
        }
        self.voice_stamp = voice_stamp;
        self.index_stamp = index_stamp;
        self.options = options;
        Ok(())
    }

    /// Convert one contiguous 16 kHz window. The caller owns context padding
    /// and maps pitch frames onto the same 10 ms clock.
    pub fn segment(&mut self, x: &[f32], track: Option<&[f32]>, skip: i64) -> Result<Vec<f32>> {
        self.window(x, track, skip, false)
    }
    pub(crate) fn window(
        &mut self,
        x: &[f32],
        track: Option<&[f32]>,
        skip: i64,
        streaming: bool,
    ) -> Result<Vec<f32>> {
        let _guard = tch::no_grad_guard();
        let input = Tensor::from_slice(x).to_device(self.device);
        let v1 = self.voice.v1();
        let base = if streaming && let Some(cache) = &mut self.graphs {
            cache
                .encoder
                .run(&[&input], |x| self.embedder.encode(x[0], v1))?
        } else {
            self.embedder.encode(&input, v1)?
        };
        let base = if streaming {
            let last = base.narrow(1, base.size()[1] - 1, 1);
            Tensor::cat(&[base, last], 1)
        } else {
            base
        };
        let p = &self.options;
        let mut feats = if let Some(index) = &self.index
            && p.index_rate > 0.
        {
            let offset = if streaming {
                (skip / 2).min(base.size()[1] - 1).max(0)
            } else {
                0
            };
            let query = base.narrow(1, offset, base.size()[1] - offset);
            let neighbors = if streaming && let Some(table) = &self.stream_index {
                table.retrieve(&query.squeeze_dim(0))?
            } else {
                index.retrieve(&query.squeeze_dim(0))?
            }
            .unsqueeze(0);
            let blended = &query * (1. - p.index_rate as f64) + neighbors * p.index_rate as f64;
            if offset > 0 {
                Tensor::cat(&[base.narrow(1, 0, offset), blended], 1)
            } else {
                blended
            }
        } else {
            base.shallow_clone()
        };
        let frames = (feats.size()[1] * 2).min((x.len() / HOP) as i64);
        let up = |x: &Tensor| {
            x.transpose(1, 2)
                .upsample_nearest1d([x.size()[1] * 2], None)
                .transpose(1, 2)
                .narrow(1, 0, frames)
        };
        feats = up(&feats);
        let (coarse, hz) = if self.voice.f0() {
            let values = track
                .context("missing F0")?
                .get(..frames as usize)
                .context("F0 shorter than features")?;
            let bins = if streaming {
                pitch::stream_coarse(values)
            } else {
                pitch::coarse(values)
            };
            let coarse = Tensor::from_slice(&bins)
                .unsqueeze(0)
                .to_device(self.device);
            let hz = Tensor::from_slice(values)
                .unsqueeze(0)
                .to_device(self.device);
            if p.protect < 0.5 && self.index.is_some() && p.index_rate > 0. {
                let blend = hz
                    .ones_like()
                    .masked_fill(&hz.lt(1.), p.protect as f64)
                    .unsqueeze(-1);
                feats = feats * &blend + up(&base) * (1. - blend);
            }
            (Some(coarse), Some(hz))
        } else {
            (None, None)
        };
        // Preserve the Python worker's float32 rate rounding for the crop.
        let skip = if streaming {
            (frames as f64 * (1. - ((frames - skip) as f32 / frames as f32) as f64)) as i64
        } else {
            skip
        };
        let native = matches!(self.voice, Voice::Torch(_));
        let mut render = |x: &[&Tensor]| {
            self.voice.render(
                x[0],
                x.get(1).copied(),
                x.get(2).copied(),
                p.sid,
                skip,
                p.decoder_fp16,
            )
        };
        let mut inputs = vec![&feats];
        inputs.extend(coarse.as_ref());
        inputs.extend(hz.as_ref());
        let out = if streaming
            && let Some(cache) = &mut self.graphs
            && native
        {
            let key = (p.sid, skip, p.decoder_fp16);
            if cache.render_key != Some(key) {
                cache.voice = Default::default();
                cache.render_key = Some(key);
            }
            cache.voice.run(&inputs, render)?
        } else {
            render(&inputs)?
        };
        let samples = Vec::<f32>::try_from(out.to_device(Device::Cpu).flatten(0, -1))?;
        ensure!(
            samples.iter().all(|v| v.is_finite()),
            "voice produced non-finite samples"
        );
        Ok(samples)
    }

    pub fn convert(&mut self, mut input: Audio) -> Result<Audio> {
        let p = self.options.clone();
        if p.cleanup_stage == Stage::Input {
            input.cleanup(p.cleanup_mode, p.cleanup_strength)?;
        }
        let mut wave = input.at_rate(16000).samples;
        ensure!(
            wave.len() >= 400 && wave.iter().all(|s| s.is_finite()),
            "audio must contain at least 25 ms of finite samples"
        );
        if p.formant_shifting {
            wave = Formant::file(&wave, 16000, p.formant_qfrency, p.formant_timbre)?
        }
        audio::limit(&mut wave, 0.95);
        let wave = audio::zero_phase(&wave);
        let cuts = split_points(&wave, self.device);
        let padded = audio::reflect(&wave, PAD);
        let track = self
            .predictor
            .as_mut()
            .map(|tracker| tracker.for_conversion(&padded, p.tuning()))
            .transpose()?;
        let rate = self.voice.rate();
        let trim = rate as usize;
        let mut output = Vec::new();
        let mut start = 0;
        for end in cuts.into_iter().chain(std::iter::once(wave.len())) {
            let right = (end + 2 * PAD + HOP).min(padded.len());
            let hz = track.as_ref().map(|values| &values[start / HOP..]);
            let segment = self.segment(&padded[start..right], hz, 0)?;
            ensure!(segment.len() > 2 * trim, "voice produced no usable samples");
            output.extend_from_slice(&segment[trim..segment.len() - trim]);
            start = end;
        }
        audio::blend_rms(&wave, 16000, &mut output, rate, p.volume_envelope);
        audio::limit(&mut output, 0.99);
        let mut audio = Audio {
            samples: output,
            rate,
        };
        if p.cleanup_stage == Stage::Output {
            audio.cleanup(p.cleanup_mode, p.cleanup_strength)?
        }
        if p.resample_sr > 0 {
            audio = audio.at_rate(p.resample_sr)
        }
        Ok(audio)
    }
    pub fn file(&mut self, input: &Path, output: &Path) -> Result<PathBuf> {
        let path = output.with_extension(self.options.export_format.ext());
        ensure!(
            input != path && !(path.exists() && input.canonicalize()? == path.canonicalize()?),
            "output must differ from input"
        );
        let audio = self.convert(Audio::load(input)?)?;
        audio.save(&path)?;
        Ok(path)
    }
    pub fn batch(&mut self, input: &Path, output: &Path) -> Result<Vec<PathBuf>> {
        let mut files = std::fs::read_dir(input)?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        files.retain(|p| p.is_file() && audio::supported(p));
        files.sort();
        ensure!(!files.is_empty(), "no audio files in {}", input.display());
        let mut done = Vec::new();
        let progress = crate::progress::Progress::new("Converting", files.len());
        for file in &files {
            let stem = file.file_stem().unwrap_or_default().to_string_lossy();
            let dest = output.join(format!(
                "{stem}_output.{}",
                self.options.export_format.ext()
            ));
            if !dest.exists() {
                done.push(self.file(file, &dest)?);
            }
            progress.inc();
        }
        if done.len() != files.len() {
            eprintln!("Skipped {} existing outputs", files.len() - done.len());
        }
        Ok(done)
    }
}

/// Choose low-energy boundaries near the target chunk length. Keep two
/// seconds of reflected context and align every cut to the F0 hop.
fn split_points(wave: &[f32], device: Device) -> Vec<usize> {
    let (center, query, max) = if device == Device::Mps {
        (30, 5, 32)
    } else {
        (38, 6, 41)
    };
    if wave.len() + HOP <= max * 16000 {
        return vec![];
    }
    let mut cuts = Vec::new();
    let padded = audio::reflect(wave, HOP / 2);
    for mid in (center * 16000..wave.len()).step_by(center * 16000) {
        let start = mid - query * 16000;
        let stop = (mid + query * 16000).min(wave.len() - HOP * 3);
        if stop <= start {
            continue;
        }
        let mut sum = padded[start..start + HOP]
            .iter()
            .map(|&v| v as f64)
            .sum::<f64>();
        let mut best = (sum.abs(), start);
        for i in start + 1..stop {
            sum += f64::from(padded[i + HOP - 1]) - f64::from(padded[i - 1]);
            if sum.abs() < best.0 {
                best = (sum.abs(), i)
            }
        }
        cuts.push(best.1 / HOP * HOP);
    }
    cuts
}

impl Voice {
    fn from_options(options: &Options, device: Device) -> Result<Self> {
        let path = settings::resolve(&options.pth_path)?;
        let requested = match options.inference_engine.as_deref() {
            Some("onnx") => Some("auto".to_owned()),
            Some("torch") => None,
            None => std::env::var("APPLIO_EXPERIMENTAL_ONNX_INFERENCE")
                .ok()
                .filter(|s| !s.is_empty()),
            _ => anyhow::bail!("unknown inference engine"),
        };
        let voice = if let Some(request) = requested
            && !path
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("onnx"))
        {
            Voice::Hybrid(Box::new(Hybrid::load(
                &path,
                device,
                &request,
                &options.onnx_precision,
            )?))
        } else {
            Voice::load(&path, device)?
        };
        Ok(voice)
    }
    pub fn validate_speaker(&self, sid: i64) -> Result<()> {
        let n = match self {
            Voice::Torch(model) => model.config.model.spk_embed_dim,
            Voice::Hybrid(model) => model.network.config.model.spk_embed_dim,
            Voice::Onnx(onnx) => onnx.metadata["speakers_id"]
                .as_i64()
                .filter(|n| *n > 0)
                .unwrap_or(i64::MAX),
        };
        ensure!(
            (0..n).contains(&sid),
            "speaker ID {sid} outside the range 0..{n}"
        );
        Ok(())
    }
}
