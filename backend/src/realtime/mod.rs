//! Stateful low-latency voice conversion for device and browser clients.
mod sola;
mod vad;
use crate::{
    audio::{self, Audio, Formant, Quality, Resampler},
    infer::{Converter, Options},
    pitch::Purpose,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tch::Device;

#[derive(Clone, Debug, Serialize, Deserialize, clap::Args)]
#[serde(default)]
pub struct StreamOptions {
    /// Number of mono samples per device block.
    #[arg(long, default_value_t = 12000)]
    pub block_frame: usize,
    #[arg(long, default_value_t = 48000)]
    pub audio_sample_rate: u32,
    /// Duration of the overlap for synchronous crossfading, in seconds.
    #[arg(long, default_value_t = 0.1)]
    pub cross_fade_overlap_size: f64,
    /// Duration of previous audio available to the model, in seconds.
    #[arg(long, default_value_t = 0.5)]
    pub extra_convert_size: f64,
    #[arg(long,default_value_t=-90.,allow_negative_numbers=true)]
    pub silent_threshold: f32,
    #[arg(long)]
    pub vad_enabled: bool,
    #[arg(long, default_value_t = 1)]
    pub vad_sensitivity: u8,
    #[arg(long, default_value_t = 30)]
    pub vad_frame_ms: usize,
    #[arg(long, default_value_t = 1.)]
    pub input_audio_gain: f32,
    #[arg(long, default_value_t = 1.)]
    pub output_audio_gain: f32,
    #[arg(long, default_value_t = 1.)]
    pub monitor_audio_gain: f32,
    #[arg(long)]
    pub pass_through: bool,
    #[arg(long)]
    pub automatic_block_size: bool,
    #[arg(long,default_value_t=true,action=clap::ArgAction::Set,value_parser=clap::builder::BoolishValueParser::new())]
    pub use_phase_vocoder: bool,
}

impl Default for StreamOptions {
    fn default() -> Self {
        Self {
            block_frame: 12000,
            audio_sample_rate: 48000,
            cross_fade_overlap_size: 0.1,
            extra_convert_size: 0.5,
            silent_threshold: -90.,
            vad_enabled: false,
            vad_sensitivity: 1,
            vad_frame_ms: 30,
            pass_through: false,
            input_audio_gain: 1.,
            output_audio_gain: 1.,
            monitor_audio_gain: 1.,
            automatic_block_size: false,
            use_phase_vocoder: true,
        }
    }
}
impl StreamOptions {
    fn validate(&self) -> Result<()> {
        let sr = self.audio_sample_rate as usize;
        ensure!(
            (8000..=192000).contains(&sr) && (sr / 100..=sr).contains(&self.block_frame),
            "invalid device rate or block duration, expected 10 to 1000 ms"
        );
        ensure!(
            (0.01..=0.5).contains(&self.cross_fade_overlap_size)
                && (0.0..=10.).contains(&self.extra_convert_size),
            "invalid crossfade or conversion history"
        );
        ensure!(
            (-100.0..=0.).contains(&self.silent_threshold)
                && self.vad_sensitivity <= 3
                && matches!(self.vad_frame_ms, 10 | 20 | 30),
            "invalid voice activity settings"
        );
        ensure!(
            [
                self.input_audio_gain,
                self.output_audio_gain,
                self.monitor_audio_gain
            ]
            .iter()
            .all(|v| (0.0..=8.).contains(v)),
            "invalid gain"
        );
        Ok(())
    }
    fn fade(&self) -> usize {
        (self.cross_fade_overlap_size * self.audio_sample_rate as f64).round() as usize
    }
    fn search(&self) -> usize {
        self.audio_sample_rate as usize / 100
    }
    fn skip(&self) -> usize {
        (self.extra_convert_size * 100.).floor() as usize
    }
    fn frames(&self) -> usize {
        let sr = self.audio_sample_rate as usize;
        let signal = (self.block_frame + self.fade() + self.search()) * 16000;
        let extra = (self.extra_convert_size * 16000.) as usize;
        (extra + signal.div_ceil(sr)).div_ceil(160).max(4)
    }
    fn vad(&self) -> Option<vad::VoiceActivity> {
        self.vad_enabled
            .then(|| vad::VoiceActivity::new(self.vad_sensitivity, self.vad_frame_ms))
    }
    pub fn automatic_size(&self, ms: f64) -> usize {
        // Preserve the full overlap and leave at least 20 ms or 50%
        // processing headroom. Pitch frames advance in 10 ms increments.
        let budget = (ms * 1.5)
            .max(ms + 20.)
            .max(self.cross_fade_overlap_size * 1000.);
        let steps = (budget / 10.).ceil().clamp(5., 100.) as usize;
        (steps * self.audio_sample_rate as usize + 50) / 100
    }
}

struct History {
    wave: Vec<f32>,
    pitch: Vec<f32>,
    vuv: Vec<f32>,
    formant: Formant,
    vad: Option<vad::VoiceActivity>,
    sola: sola::Sola,
    down: Resampler,
    up: Resampler,
}
impl History {
    fn new(cfg: &StreamOptions, rate: u32) -> Self {
        let n = cfg.frames();
        Self {
            wave: vec![0.; n * 160],
            pitch: vec![0.; n + 1],
            vuv: vec![0.; n + 1],
            formant: Formant::new(16000),
            vad: cfg.vad(),
            sola: sola::Sola::new(cfg.fade(), cfg.search()),
            down: Resampler::new(cfg.audio_sample_rate, 16000, Quality::Realtime),
            up: Resampler::new(rate, cfg.audio_sample_rate, Quality::Realtime),
        }
    }
    fn push(&mut self, chunk: &[f32]) {
        let end = self.wave.len() - chunk.len();
        self.wave.copy_within(chunk.len().., 0);
        self.wave[end..].copy_from_slice(chunk);
    }
    fn update_pitch(&mut self, converter: &mut Converter, size: usize) -> Result<()> {
        let Some(tracker) = &mut converter.predictor else {
            return Ok(());
        };
        let window = size + 800;
        let n = match converter.options.f0_method.as_str() {
            "rmvpe" => window.div_ceil(5120) * 5120 - 160,
            "fcpe" => window.max(4800),
            _ => window,
        }
        .min(self.wave.len());
        let (mut track, conf) = tracker.extract_with_conf(&self.wave[self.wave.len() - n..])?;
        self.store_pitch_with_conf(&mut track, Some(&conf), size, &converter.options);
        Ok(())
    }
    #[cfg_attr(not(test), allow(dead_code))]
    fn store_pitch(&mut self, track: &mut [f32], size: usize, options: &Options) {
        self.store_pitch_with_conf(track, None, size, options);
    }
    fn store_pitch_with_conf(
        &mut self,
        track: &mut [f32],
        conf: Option<&[f32]>,
        size: usize,
        options: &Options,
    ) {
        options.tuning().apply(track);
        let fresh = if track.len() > 4 {
            &track[3..track.len() - 1]
        } else {
            &track[..]
        };
        let m = fresh.len().min(self.pitch.len());
        let offset = self.pitch.len() - m;
        self.pitch.copy_within(size / 160.., 0);
        self.pitch[offset..].copy_from_slice(&fresh[fresh.len() - m..]);
        self.vuv.copy_within(size / 160.., 0);
        if let Some(c) = conf {
            let fresh_c = if c.len() > 4 { &c[3..c.len() - 1] } else { c };
            let mc = fresh_c.len().min(self.vuv.len());
            let off_c = self.vuv.len() - mc;
            self.vuv[off_c..].copy_from_slice(&fresh_c[fresh_c.len() - mc..]);
        } else {
            for (dst, &hz) in self.vuv[offset..].iter_mut().zip(&self.pitch[offset..]) {
                *dst = if hz > 1.0 { 1.0 } else { 0.0 };
            }
        }
    }
}

pub struct Block {
    pub audio: Vec<f32>,
    pub volume: f32,
    pub latency_ms: f64,
}
pub struct Stream {
    pub converter: Converter,
    pub config: StreamOptions,
    history: History,
}
impl Stream {
    pub fn new(options: Options, mut config: StreamOptions, device: Device) -> Result<Self> {
        if config.automatic_block_size {
            config.block_frame = config.automatic_size(0.);
        }
        config.validate()?;
        let converter = Converter::new(options, device, Purpose::Realtime)?;
        let history = History::new(&config, converter.voice.rate());
        Ok(Self {
            converter,
            config,
            history,
        })
    }
    pub fn reset(&mut self) {
        self.history = History::new(&self.config, self.converter.voice.rate());
    }
    pub fn change(&mut self, options: Options, config: StreamOptions) -> Result<()> {
        config.validate()?;
        let old = &self.config;
        let previous_rate = self.converter.voice.rate();
        let reset = old.block_frame != config.block_frame
            || old.audio_sample_rate != config.audio_sample_rate
            || old.fade() != config.fade()
            || old.extra_convert_size != config.extra_convert_size
            || old.pass_through != config.pass_through
            || self.converter.options.formant_shifting != options.formant_shifting
            || self.converter.options.pth_path != options.pth_path;
        self.converter.reconfigure(options, Purpose::Realtime)?;
        if reset || previous_rate != self.converter.voice.rate() {
            self.history = History::new(&config, self.converter.voice.rate());
        } else if old.vad_enabled != config.vad_enabled
            || old.vad_sensitivity != config.vad_sensitivity
            || old.vad_frame_ms != config.vad_frame_ms
        {
            self.history.vad = config.vad();
        }
        self.config = config;
        Ok(())
    }

    fn convert(&mut self, block: &[f32], warmup: bool) -> Result<Block> {
        let now = std::time::Instant::now();
        let cfg = &self.config;
        ensure!(
            block.len() == cfg.block_frame && block.iter().all(|v| v.is_finite()),
            "expected {} finite mono samples",
            cfg.block_frame
        );
        let input = if cfg.input_audio_gain == 1. {
            std::borrow::Cow::Borrowed(block)
        } else {
            std::borrow::Cow::Owned(block.iter().map(|x| x * cfg.input_audio_gain).collect())
        };
        let h = &mut self.history;
        let p = &self.converter.options;
        let mut x = h.down.process(&input);
        if p.formant_shifting {
            x = h.formant.process(&x, p.formant_qfrency, p.formant_timbre)?;
        }
        let volume = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        // Advance the detector through quiet blocks too, otherwise a pause
        // freezes both WebRTC and our 200 ms speech hold.
        let silence = !warmup
            && !cfg.pass_through
            && (h.vad.as_mut().is_some_and(|v| !v.active(&x, volume))
                || volume < 10f32.powf(cfg.silent_threshold / 20.));
        let audio = if cfg.pass_through {
            input.into_owned()
        } else if silence {
            h.wave.fill(0.);
            h.pitch.fill(0.);
            h.vuv.fill(0.);
            h.sola.silence(block.len())
        } else {
            h.push(&x);
            // Submit the encoder first only if RMVPE can run independently.
            // Pitch returns CPU samples, so its readback joins both paths
            // before the voice consumes the features on the original stream.
            #[cfg(cuda_graphs)]
            let encoded = self
                .converter
                .predictor
                .as_ref()
                .is_some_and(|p| p.uses_side_stream())
                .then(|| self.converter.stream_features(&h.wave))
                .transpose()?;
            #[cfg(not(cuda_graphs))]
            let encoded = None;
            h.update_pitch(&mut self.converter, x.len())?;
            let frame_count = h.wave.len() / 160;
            let skip = cfg.skip();
            let track = &h.pitch[h.pitch.len() - frame_count..];
            let vuv = &h.vuv[h.vuv.len() - frame_count..];
            let mut y = self.converter.stream_window(
                &h.wave,
                track,
                Some(vuv),
                skip as i64,
                encoded.as_ref(),
            )?;
            let rate = self.converter.voice.rate();
            if !matches!(self.converter.voice, crate::infer::Voice::Hsvc(_)) {
                audio::blend_rms(
                    &h.wave[skip * 160..],
                    16000,
                    &mut y,
                    rate,
                    self.converter.options.volume_envelope,
                );
            }
            if rate != cfg.audio_sample_rate {
                y = h.up.process(&y);
            }
            for s in &mut y {
                *s = s.clamp(-1., 1.);
            }
            h.sola.process(y, block.len(), cfg.use_phase_vocoder)
        };
        Ok(Block {
            audio,
            volume,
            latency_ms: now.elapsed().as_secs_f64() * 1000.,
        })
    }
    pub fn process(&mut self, block: &[f32]) -> Result<Block> {
        self.convert(block, false)
    }
    pub fn warmup(&mut self) -> Result<f64> {
        let mut ms = 0.;
        // Use one final measured shape on slower devices where increasing
        // the block size also increases synthesis time.
        const MAX_PASSES: usize = 4;
        for pass in 0..MAX_PASSES {
            let signal = (0..self.config.block_frame)
                .map(|i| {
                    (i as f32 * 220. * std::f32::consts::TAU / self.config.audio_sample_rate as f32)
                        .sin()
                        * 0.02
                })
                .collect::<Vec<_>>();
            self.convert(&signal, true)?;
            if crate::runtime::graph::enabled(self.converter.device) {
                // Capture before measuring the steady-state replay latency.
                self.convert(&signal, true)?;
            }
            ms = self.convert(&signal, true)?.latency_ms;
            if !self.config.automatic_block_size {
                break;
            }
            // Size against the slowest warmed block. Every chosen shape
            // must be warmed before opening the audio device.
            for _ in 0..2 {
                ms = ms.max(self.convert(&signal, true)?.latency_ms);
            }
            let size = self.config.automatic_size(ms);
            if size <= self.config.block_frame || pass + 1 == MAX_PASSES {
                break;
            }
            self.config.block_frame = size;
            self.reset();
        }
        let budget = 1000. * self.config.block_frame as f64 / self.config.audio_sample_rate as f64;
        if ms > budget {
            eprintln!(
                "Realtime processing took {ms:.0} ms for a {budget:.0} ms chunk. Reduce context or use a faster pitch predictor to avoid dropouts."
            );
        }
        self.reset();
        Ok(ms)
    }
    /// Exercise the exact streaming path on a file without opening a device.
    pub fn file(&mut self, input: &Path, output: &Path) -> Result<serde_json::Value> {
        ensure!(
            input != output
                && !(output.exists() && input.canonicalize()? == output.canonicalize()?),
            "output must differ from input"
        );
        let rate = self.config.audio_sample_rate;
        let samples = Audio::load(input)?.at_rate(rate).samples;
        let warmup = self.warmup()?;
        let size = self.config.block_frame;
        let mut out = Vec::new();
        let mut latency = Vec::new();
        for part in samples.chunks(size) {
            let mut block = part.to_vec();
            block.resize(size, 0.);
            let converted = self.process(&block)?;
            latency.push(converted.latency_ms);
            out.extend_from_slice(&converted.audio);
        }
        // Flush the overlap, then trim the stream to the input duration.
        let delay = if self.config.pass_through {
            0
        } else {
            self.config.fade() + self.config.search()
        };
        while out.len() < samples.len() + delay {
            out.extend(self.process(&vec![0.; size])?.audio);
        }
        let mut wave = Audio {
            samples: out[delay..delay + samples.len()].to_vec(),
            rate,
        };
        for v in &mut wave.samples {
            *v *= self.config.output_audio_gain;
        }
        wave.save(output)?;
        latency.sort_by(f64::total_cmp);
        let percentile = |pct: usize| latency[(latency.len() * pct).div_ceil(100) - 1];
        Ok(
            serde_json::json!({"path":output,"samples":samples.len(),"block_frame":size,"blocks":latency.len(),"warmup_ms":warmup,"p50_ms":percentile(50),"p95_ms":percentile(95),"p99_ms":percentile(99),"mean_ms":latency.iter().sum::<f64>()/latency.len() as f64}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn realtime_autotune_keeps_pitch_controls_and_silence() {
        let mut history = History::new(&StreamOptions::default(), 48000);
        for (shift, target, expected) in [
            (12., None, 440.),
            (-12., None, 110.),
            (0., Some(440.), 440.),
        ] {
            let options = Options {
                pitch: shift,
                f0_autotune: true,
                proposed_pitch: target.is_some(),
                proposed_pitch_threshold: target.unwrap_or(155.),
                ..Options::default()
            };
            let mut track = [0., 0., 0., 219., 0., 219., 0.];
            history.store_pitch(&mut track, 3 * 160, &options);
            assert_eq!(
                history.pitch.last_chunk::<3>(),
                Some(&[expected, 0., expected])
            );
        }
    }

    #[test]
    fn automatic_chunk_preserves_overlap_and_headroom() {
        let mut cfg = StreamOptions {
            cross_fade_overlap_size: 0.05,
            ..Default::default()
        };
        assert_eq!(cfg.automatic_size(17.), 2400);
        assert_eq!(cfg.automatic_size(38.), 2880);
        assert_eq!(cfg.automatic_size(81.), 6240);
        assert_eq!(cfg.automatic_size(900.), 48000);
        cfg.cross_fade_overlap_size = 0.125;
        assert_eq!(cfg.automatic_size(5.), 6240);
    }

    #[test]
    fn block_geometry() {
        for rate in [8000, 16000, 44100, 48000, 96000, 192000] {
            let cfg = StreamOptions {
                audio_sample_rate: rate,
                block_frame: (rate / 4) as usize,
                ..Default::default()
            };
            assert_eq!(cfg.frames(), 86);
            assert_eq!(cfg.automatic_size(101.), (rate * 16 / 100) as usize);
        }
    }
}

#[cfg(feature = "audio-device")]
pub mod device;
mod record;
pub use record::Recording;
mod driver;
#[cfg(feature = "audio-device")]
pub use driver::live;
pub use driver::worker;
