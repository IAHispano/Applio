//! Shared model session and offline conversion.
mod hsvc;
mod options;
use crate::{
    audio::{self, Audio, Cleanup, Formant},
    hubert::Hubert,
    index::Index,
    model::{Decoder, Synthesizer},
    onnx::{Hybrid, Onnx},
    pitch::{self, PitchTracker, Purpose, Tuning},
    resources, settings,
};
use anyhow::{Context, Result, ensure};
pub use hsvc::HsvcVoice;
pub use options::{Format, Options, Stage};
use std::path::{Path, PathBuf};
use tch::{Device, Tensor};

const HOP: usize = 160;
const PAD: usize = 16000;
pub enum Voice {
    Torch(Box<Synthesizer>),
    Hybrid(Box<Hybrid>),
    Onnx(Box<Onnx>),
    Hsvc(Box<HsvcVoice>),
}
impl Voice {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("onnx"))
        {
            Ok(Self::Onnx(Box::new(Onnx::load(path, device)?)))
        } else if ::hsvc::is_hsvc_checkpoint(path) {
            Ok(Self::Hsvc(Box::new(HsvcVoice::load(path, device)?)))
        } else {
            Ok(Self::Torch(Box::new(Synthesizer::load(path, device)?)))
        }
    }
    pub fn rate(&self) -> u32 {
        match self {
            Self::Torch(n) => n.config.sr as u32,
            Self::Onnx(n) => n.rate,
            Self::Hybrid(n) => n.network.config.sr as u32,
            Self::Hsvc(n) => n.rate(),
        }
    }
    pub fn f0(&self) -> bool {
        match self {
            Self::Torch(n) => n.config.f0,
            Self::Onnx(n) => n.f0,
            Self::Hybrid(_) | Self::Hsvc(_) => true,
        }
    }
    pub fn v1(&self) -> bool {
        match self {
            Self::Torch(n) => n.config.model.text_enc_hidden_dim == 256,
            Self::Onnx(n) => n.v1,
            Self::Hybrid(n) => n.network.config.model.text_enc_hidden_dim == 256,
            Self::Hsvc(_) => false,
        }
    }
    pub fn preferred_embedder(&self) -> Option<&str> {
        match self {
            Self::Hsvc(n) => Some(n.embedder_model()),
            _ => None,
        }
    }
    fn render_file(
        &mut self,
        x: &Tensor,
        coarse: Option<&Tensor>,
        fine: Option<&Tensor>,
        p: &Options,
    ) -> Result<Tensor> {
        if let Self::Torch(n) = self
            && let Decoder::Hifi(net) = &n.decoder
        {
            let (z, hz, g) = n.latent(x, coarse, fine, p.sid, 0)?;
            let decode = || net.forward_file(&z, hz.as_ref(), &g);
            return if p.decoder_fp16 && x.device().is_cuda() {
                Ok(crate::runtime::Precision::Fp16
                    .autocast(decode)?
                    .to_kind(tch::Kind::Float))
            } else {
                decode()
            };
        }
        let trim = self.rate() as i64;
        let out = self
            .render(x, coarse, fine, p.sid, 0, p.decoder_fp16)?
            .flatten(0, -1);
        ensure!(out.size()[0] > 2 * trim, "voice produced no usable samples");
        Ok(out.narrow(0, trim, out.size()[0] - 2 * trim))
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
            Self::Hsvc(_) => anyhow::bail!("HSVC uses render_window directly"),
        }
    }
}

#[derive(Default)]
struct StreamGraphs {
    encoder: crate::runtime::graph::Replay,
    voice: crate::runtime::graph::Replay,
    render_key: Option<(i64, i64, bool)>,
}
// One short clip per worker. Cache before tuning and retrieval so controls
// can change freely. Never retain generated audio or streaming input.
struct Analysis {
    wave: Vec<f32>,
    pitch: Option<Vec<f32>>,
    vuv: Option<Vec<f32>>,
    features: Tensor,
}

enum Window<'a> {
    Segment,
    Stream(Option<&'a Tensor>),
    File(Option<&'a Tensor>),
}

pub struct Converter {
    analysis: Option<Analysis>,
    graphs: Option<StreamGraphs>,
    pub(crate) voice: Voice,
    embedder: Hubert,
    pub predictor: Option<PitchTracker>,
    index: Option<Index>,
    stream_index: Option<crate::index::StreamIndex>,
    legacy_pitch_bins: bool,
    voice_stamp: Option<(u64, std::time::SystemTime)>,
    index_stamp: Option<(PathBuf, u64, std::time::SystemTime)>,
    pub options: Options,
    pub device: Device,
}
fn stamp(path: &Path) -> Option<(u64, std::time::SystemTime)> {
    let meta = settings::resolve(path).ok()?.metadata().ok()?;
    Some((meta.len(), meta.modified().ok()?))
}
fn index_path(path: Option<&Path>) -> Result<Option<PathBuf>> {
    let Some(path) = path.filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(None);
    };
    let mut path = settings::resolve(path)?;
    if !path.is_file()
        && let Some(file) = path.file_name().and_then(|s| s.to_str())
    {
        path = path.with_file_name(file.replace("trained", "added"));
    }
    Ok(Some(path))
}
pub fn load_index(path: Option<&Path>) -> Result<Option<Index>> {
    index_path(path)?.as_deref().map(Index::load).transpose()
}
fn index_stamp(options: &Options) -> Result<Option<(PathBuf, u64, std::time::SystemTime)>> {
    if options.index_rate == 0. {
        return Ok(None);
    }
    // Legacy "trained" references can resolve to an "added" file.
    // Track the file actually used, including replacements and deletion.
    Ok(index_path(options.index_path.as_deref())?.and_then(|path| {
        let meta = path.metadata().ok()?;
        Some((path, meta.len(), meta.modified().ok()?))
    }))
}
impl Converter {
    fn resolve_embedder_name(voice: &Voice, requested: &str) -> String {
        if let Some(preferred) = voice.preferred_embedder()
            && !requested.eq_ignore_ascii_case("custom")
            && !requested.eq_ignore_ascii_case(preferred)
        {
            eprintln!(
                "[HSVC] Auto-selecting checkpoint embedder '{preferred}' (overriding '{requested}' to prevent feature mismatch)."
            );
            return preferred.to_owned();
        }
        requested.to_owned()
    }

    pub fn new(options: Options, device: Device, purpose: Purpose) -> Result<Self> {
        options.validate()?;
        let mut voice = Voice::from_options(&options, device)?;
        voice.validate_speaker(options.sid)?;
        if let Voice::Hsvc(h) = &mut voice {
            h.sync_reference(
                options.hsvc_ref_audio.as_deref(),
                options.hsvc_ref_encoder.as_deref(),
            )?;
        }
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
        let embedder_name = Self::resolve_embedder_name(&voice, &options.embedder_model);
        let path = resources::embedder(&embedder_name, options.embedder_model_custom.as_deref())?;
        let embedder = Hubert::load(path, device)?;
        let mut options = options;
        options.embedder_model = embedder_name;
        Ok(Self {
            analysis: None,
            graphs: (matches!(purpose, Purpose::Realtime)
                && crate::runtime::graph::enabled(device))
            .then(StreamGraphs::default),
            legacy_pitch_bins: std::env::var("APPLIO_LEGACY_PITCH_BINS").as_deref() == Ok("1"),
            stream_index: if matches!(purpose, Purpose::Realtime) {
                index
                    .as_ref()
                    .and_then(|i| crate::index::StreamIndex::new(i, device))
            } else {
                None
            },
            voice_stamp: stamp(&options.pth_path),
            index_stamp: index_stamp(&options)?,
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
        let index_stamp = index_stamp(&options)?;
        let mut voice = (options.pth_path != old.pth_path
            || self.voice_stamp != voice_stamp
            || options.inference_engine != old.inference_engine
            || options.onnx_precision != old.onnx_precision)
            .then(|| Voice::from_options(&options, device))
            .transpose()?;
        let next = voice.as_ref().unwrap_or(&self.voice);
        next.validate_speaker(options.sid)?;
        let resolved_embedder = Self::resolve_embedder_name(next, &options.embedder_model);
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
            self.predictor.is_some().then_some(None)
        } else if old.f0_method != options.f0_method || self.predictor.is_none() {
            Some(Some(PitchTracker::load(
                &options.f0_method,
                device,
                purpose,
            )?))
        } else {
            None
        };
        let embedder = if old.embedder_model != resolved_embedder
            || old.embedder_model_custom != options.embedder_model_custom
        {
            Some(Hubert::load(
                resources::embedder(&resolved_embedder, options.embedder_model_custom.as_deref())?,
                device,
            )?)
        } else {
            None
        };
        if let Some(Voice::Hsvc(h)) = &mut voice {
            h.sync_reference(
                options.hsvc_ref_audio.as_deref(),
                options.hsvc_ref_encoder.as_deref(),
            )?;
        }
        if voice.is_some() || embedder.is_some() || predictor.is_some() {
            self.analysis = None;
        }
        if (voice.is_some() || embedder.is_some())
            && let Some(cache) = &mut self.graphs
        {
            *cache = StreamGraphs::default();
        }
        if let Some(v) = voice {
            self.voice = v;
        } else if let Voice::Hsvc(h) = &mut self.voice {
            h.sync_reference(
                options.hsvc_ref_audio.as_deref(),
                options.hsvc_ref_encoder.as_deref(),
            )?;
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
        let mut options = options;
        options.embedder_model = resolved_embedder;
        self.options = options;
        Ok(())
    }

    /// Convert one contiguous 16 kHz window. The caller owns context padding
    /// and maps pitch frames onto the same 10 ms clock.
    pub fn segment(&mut self, x: &[f32], track: Option<&[f32]>, skip: i64) -> Result<Vec<f32>> {
        self.window(x, track, None, skip, Window::Segment)
    }
    pub(crate) fn stream_window(
        &mut self,
        x: &[f32],
        track: &[f32],
        vuv: Option<&[f32]>,
        skip: i64,
        encoded: Option<&Tensor>,
    ) -> Result<Vec<f32>> {
        self.window(x, Some(track), vuv, skip, Window::Stream(encoded))
    }
    #[cfg(cuda_graphs)]
    pub(crate) fn stream_features(&mut self, x: &[f32]) -> Result<Tensor> {
        let _guard = tch::no_grad_guard();
        self.encode(x, true)
    }
    fn encode(&mut self, x: &[f32], streaming: bool) -> Result<Tensor> {
        let input = Tensor::from_slice(x).to_device(self.device);
        let v1 = self.voice.v1();
        if streaming && let Some(cache) = &mut self.graphs {
            cache
                .encoder
                .run(&[&input], |x| self.embedder.encode(x[0], v1))
        } else {
            self.embedder.encode(&input, v1)
        }
    }
    fn window(
        &mut self,
        x: &[f32],
        track: Option<&[f32]>,
        vuv_track: Option<&[f32]>,
        skip: i64,
        mode: Window<'_>,
    ) -> Result<Vec<f32>> {
        let streaming = matches!(mode, Window::Stream(_));
        let _guard = tch::no_grad_guard();
        let base = if let Window::File(Some(base)) | Window::Stream(Some(base)) = mode {
            base.shallow_clone()
        } else {
            self.encode(x, streaming)?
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
            let bins = if streaming && self.legacy_pitch_bins {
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
        if let Voice::Hsvc(hsvc_voice) = &self.voice {
            let f0_vals = track
                .context("missing F0")?
                .get(..frames as usize)
                .context("F0 shorter than features")?;
            let fallback_vuv: Vec<f32>;
            let vuv_vals = match vuv_track.and_then(|v| v.get(..frames as usize)) {
                Some(v) => v,
                None => {
                    fallback_vuv = f0_vals
                        .iter()
                        .map(|&f| if f > 1.0 { 1.0 } else { 0.0 })
                        .collect();
                    &fallback_vuv
                }
            };
            let out = hsvc_voice.render_window(
                &feats,
                x,
                f0_vals,
                vuv_vals,
                p.sid,
                skip,
                streaming,
                matches!(mode, Window::File(_)),
            )?;
            let samples = Vec::<f32>::try_from(out.to_device(Device::Cpu).flatten(0, -1))?;
            ensure!(
                samples.iter().all(|v| v.is_finite()),
                "HSVC voice produced non-finite samples"
            );
            return Ok(samples);
        }
        // Preserve the Python worker's float32 rate rounding for the crop.
        let skip = if streaming {
            (frames as f64 * (1. - ((frames - skip) as f32 / frames as f32) as f64)) as i64
        } else {
            skip
        };
        let native = matches!(self.voice, Voice::Torch(_));
        let mut render = |x: &[&Tensor]| {
            if matches!(mode, Window::File(_)) {
                return self
                    .voice
                    .render_file(x[0], x.get(1).copied(), x.get(2).copied(), p);
            }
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
        let cacheable = cuts.is_empty()
            && wave.len() <= 30 * PAD
            && self
                .predictor
                .as_ref()
                .is_none_or(PitchTracker::deterministic);
        let cached = self.analysis.take().filter(|a| cacheable && a.wave == wave);
        let (mut track, vuv, features) = if let Some(a) = cached {
            (a.pitch, a.vuv, Some(a.features))
        } else {
            let (pitch, vuv) = match self.predictor.as_mut() {
                Some(tracker) => {
                    let (f0, conf) = tracker.normalized_pitch_with_conf(&padded)?;
                    (Some(f0), Some(conf))
                }
                None => (None, None),
            };
            let features = cacheable.then(|| self.encode(&padded, false)).transpose()?;
            (pitch, vuv, features)
        };
        let original = features.as_ref().and_then(|_| track.clone());
        let original_vuv = features.as_ref().and_then(|_| vuv.clone());
        if let Some(hz) = &mut track {
            p.tuning().apply(hz);
        }
        let rate = self.voice.rate();
        let mut output = Vec::new();
        let mut start = 0;
        for end in cuts.into_iter().chain(std::iter::once(wave.len())) {
            let right = (end + 2 * PAD + HOP).min(padded.len());
            let hz = track.as_ref().map(|values| &values[start / HOP..]);
            let conf = vuv.as_ref().map(|values| &values[start / HOP..]);
            let mode = Window::File(features.as_ref());
            output.extend(self.window(&padded[start..right], hz, conf, 0, mode)?);
            start = end;
        }
        if !matches!(self.voice, Voice::Hsvc(_)) {
            audio::blend_rms(&wave, 16000, &mut output, rate, p.volume_envelope);
        }
        self.analysis = features.map(|features| Analysis {
            wave,
            pitch: original,
            vuv: original_vuv,
            features,
        });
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
        let jobs = batch_jobs(input, output, self.options.export_format)?;
        let mut done = Vec::new();
        let progress = crate::progress::Progress::new("Converting", jobs.len());
        for (file, dest) in &jobs {
            if !dest.try_exists()? {
                done.push(self.file(file, dest)?);
            }
            progress.inc();
        }
        if done.len() != jobs.len() {
            eprintln!("Skipped {} existing outputs", jobs.len() - done.len());
        }
        Ok(done)
    }
}

/// Resolve names before writing anything. Distinguish files like voice.wav
/// and voice.flac, and avoid reprocessing this batch's outputs on a rerun.
fn batch_jobs(input: &Path, output: &Path, format: Format) -> Result<Vec<(PathBuf, PathBuf)>> {
    use std::collections::{HashMap, HashSet};
    let mut files = std::fs::read_dir(input)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|p| p.is_file() && audio::supported(p));
    files.sort();
    ensure!(!files.is_empty(), "no audio files in {}", input.display());
    let mut counts = HashMap::new();
    for file in &files {
        *counts
            .entry(file.file_stem().unwrap_or_default())
            .or_insert(0usize) += 1;
    }
    let mut targets = HashSet::new();
    let mut jobs = Vec::with_capacity(files.len());
    for file in &files {
        let stem = file.file_stem().unwrap_or_default();
        let mut name = if counts[stem] > 1 {
            file.file_name().unwrap_or_default()
        } else {
            stem
        }
        .to_owned();
        name.push(format!("_output.{}", format.ext()));
        ensure!(
            targets.insert(name.clone()),
            "multiple inputs would produce {}",
            name.to_string_lossy()
        );
        jobs.push((file.clone(), output.join(name)));
    }
    if output.is_dir() && input.canonicalize()? == output.canonicalize()? {
        jobs.retain(|(file, _)| !targets.contains(file.file_name().unwrap_or_default()));
    }
    Ok(jobs)
}

/// Each HuBERT feature covers two pitch hops. Cut on this grid so a
/// segment never drops half a feature and shifts the rest of the file.
fn split_points(wave: &[f32], device: Device) -> Vec<usize> {
    let (center, query, max) = if device == Device::Mps {
        (30, 5, 32)
    } else {
        (38, 6, 41)
    };
    if wave.len() + HOP <= max * 16000 {
        return vec![];
    }
    let stride = center * 16000;
    let radius = query * 16000;
    (stride..wave.len())
        .step_by(stride)
        .filter_map(|mid| {
            let stop = (mid + radius).min(wave.len() - HOP * 3);
            // Score only usable boundaries. Signed amplitudes can cancel
            // even for loud tones, so minimize energy in the surrounding 20 ms.
            (mid - radius..stop)
                .step_by(2 * HOP)
                .map(|i| {
                    let energy = wave[i - HOP..i + HOP]
                        .iter()
                        .map(|&x| f64::from(x).powi(2))
                        .sum::<f64>();
                    (i, energy)
                })
                .min_by(|(i, a), (j, b)| {
                    a.total_cmp(b)
                        .then_with(|| i.abs_diff(mid).cmp(&j.abs_diff(mid)))
                })
                .map(|(i, _)| i)
        })
        .collect()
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
        let voice = if !path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("onnx"))
            && ::hsvc::is_hsvc_checkpoint(&path)
        {
            Voice::Hsvc(Box::new(HsvcVoice::load(&path, device)?))
        } else if let Some(request) = requested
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
            Voice::Hsvc(model) => model.num_speakers(),
        };
        ensure!(
            (0..n).contains(&sid),
            "speaker ID {sid} outside the range 0..{n}"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuts_choose_quiet_frames_over_loud_zero_mean_audio() {
        let mut wave = [0.8, -0.8].repeat(42 * 8000);
        let quiet = 37 * 16000;
        wave[quiet - HOP..quiet + HOP].fill(0.001);
        assert_eq!(split_points(&wave, Device::Cpu), [quiet]);
    }
    #[test]
    fn feature_clock_is_continuous_across_long_file_cuts() {
        for device in [Device::Cpu, Device::Mps] {
            let mut wave = vec![0.3; 118 * 16000 + 137];
            for second in 1..118 {
                let i = second * 16000 + HOP;
                wave[i - HOP / 2..i + HOP / 2].fill(0.);
            }
            let cuts = split_points(&wave, device);
            assert!(cuts.len() >= 3);
            // ContentVec uses a 400-sample receptive field and 320-sample stride.
            let features = |len| (len + 2 * PAD - 400) / 320 + 1 - 2 * PAD / 320;
            let mut start = 0;
            let mut total = 0;
            for end in cuts {
                assert_eq!(end % 320, 0);
                assert_eq!(features(end - start + HOP) * 320, end - start);
                total += features(end - start + HOP);
                start = end;
            }
            assert_eq!(total + features(wave.len() - start), features(wave.len()));
        }
    }
    #[test]
    fn batch_names_are_distinct_and_repeatable() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        for name in ["a.wav", "a.flac", "b.wav"] {
            std::fs::write(root.join(name), [])?;
        }
        let jobs = batch_jobs(root, root, Format::Wav)?;
        assert_eq!(jobs.len(), 3);
        assert_eq!(jobs[0].1, root.join("a.flac_output.wav"));
        assert_eq!(jobs[1].1, root.join("a.wav_output.wav"));
        assert_eq!(jobs[2].1, root.join("b_output.wav"));
        for (_, out) in &jobs {
            std::fs::write(out, [])?;
        }
        assert_eq!(jobs, batch_jobs(root, root, Format::Wav)?);
        Ok(())
    }
    #[test]
    fn legacy_index_tracks_the_file_actually_loaded() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let trained = tmp.path().join("trained_voice.index");
        let added = tmp.path().join("added_voice.index");
        let options = Options {
            index_path: Some(trained.clone()),
            ..Options::default()
        };
        std::fs::write(&added, b"first")?;
        let initial = index_stamp(&options)?;
        assert_eq!(initial.as_ref().unwrap().0, added);
        std::fs::write(&added, b"updated")?;
        assert_ne!(initial, index_stamp(&options)?);
        std::fs::write(&trained, b"first")?;
        assert_eq!(index_stamp(&options)?.unwrap().0, trained);
        std::fs::remove_file(trained)?;
        std::fs::remove_file(added)?;
        assert!(index_stamp(&options)?.is_none());
        Ok(())
    }
}
