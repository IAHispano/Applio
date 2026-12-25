//! Native Rust HSVC V5 voice wrapper for Applio's inference & realtime engines.

use crate::{audio::Audio, resources, settings};
use anyhow::{Context, Result, ensure};
use hsvc::{HsvcGenerator, HsvcReferenceEncoder};
use std::path::{Path, PathBuf};
use tch::{Device, Kind, Tensor};

pub struct HsvcVoice {
    pub generator: HsvcGenerator,
    device: Device,
    ref_encoder: Option<HsvcReferenceEncoder>,
    ref_encoder_path: Option<PathBuf>,
    ref_timbre: Option<(Tensor, Tensor)>,
    ref_audio_path: Option<PathBuf>,
}

impl HsvcVoice {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let generator = HsvcGenerator::from_package(path, device, None)
            .with_context(|| format!("loading HSVC checkpoint {}", path.display()))?;
        Ok(Self {
            generator,
            device,
            ref_encoder: None,
            ref_encoder_path: None,
            ref_timbre: None,
            ref_audio_path: None,
        })
    }

    pub fn rate(&self) -> u32 {
        self.generator.config.sample_rate as u32
    }

    pub fn embedder_model(&self) -> &str {
        let e = self.generator.config.embedder_model.trim();
        if e.is_empty() { "spin-v2" } else { e }
    }

    pub fn num_speakers(&self) -> i64 {
        self.generator.config.num_speakers.max(1)
    }

    /// Synchronize One-Shot reference timbre when `ref_audio` / `ref_encoder` options change.
    pub fn sync_reference(
        &mut self,
        ref_audio: Option<&Path>,
        ref_encoder_override: Option<&Path>,
    ) -> Result<()> {
        let audio_path = ref_audio
            .filter(|p| !p.as_os_str().is_empty())
            .map(settings::resolve)
            .transpose()?;
        let Some(audio_path) = audio_path else {
            self.ref_timbre = None;
            self.ref_audio_path = None;
            return Ok(());
        };
        let enc_path = match ref_encoder_override.filter(|p| !p.as_os_str().is_empty()) {
            Some(p) => settings::resolve(p)?,
            None => resources::hsvc_ref_encoder()?,
        };
        let enc_changed =
            self.ref_encoder_path.as_ref() != Some(&enc_path) || self.ref_encoder.is_none();
        if enc_changed {
            self.ref_encoder = Some(
                HsvcReferenceEncoder::from_package(&enc_path, self.device)
                    .with_context(|| format!("loading HSVC ref encoder {}", enc_path.display()))?,
            );
            self.ref_encoder_path = Some(enc_path);
            self.ref_audio_path = None;
        }
        if self.ref_audio_path.as_ref() != Some(&audio_path) || self.ref_timbre.is_none() {
            let enc = self
                .ref_encoder
                .as_ref()
                .context("missing HSVC ref encoder")?;
            let sr = enc.config.sample_rate as u32;
            let mut samples = Audio::load(&audio_path)?.at_rate(sr).samples;
            let max_samples = (sr as usize) * 30;
            if samples.len() > max_samples {
                samples.truncate(max_samples);
            }
            ensure!(
                samples.len() >= (sr as usize) / 4,
                "HSVC reference audio must be at least 0.25 s long"
            );
            let wav = Tensor::from_slice(&samples)
                .unsqueeze(0)
                .to_device(self.device);
            self.ref_timbre = Some(enc.forward(&wav));
            self.ref_audio_path = Some(audio_path);
        }
        Ok(())
    }

    /// Synthesize one aligned 100 Hz feature window using HSVC V5.
    #[allow(clippy::too_many_arguments)]
    pub fn render_window(
        &self,
        feats: &Tensor,
        audio_16k: &[f32],
        f0_hz: &[f32],
        vuv_conf: &[f32],
        sid: i64,
        skip: i64,
        streaming: bool,
        trim_pad_sec: bool,
    ) -> Result<Tensor> {
        let _g = tch::no_grad_guard();
        let frames = feats.size()[1];
        let x_t = Tensor::from_slice(audio_16k)
            .unsqueeze(0)
            .to_device(self.device);
        let (e_db, hf_db) = hsvc::compute_energy_100hz(&x_t, 16000, frames);
        let f0_t = Tensor::from_slice(&f0_hz[..frames as usize])
            .unsqueeze(0)
            .to_device(self.device);
        let vuv_t = Tensor::from_slice(&vuv_conf[..frames as usize])
            .unsqueeze(0)
            .to_device(self.device);
        let (f0_c, vuv_c, e_c, hf_c) =
            hsvc::clean_hsvc_controls(&f0_t, &vuv_t, &e_db, &hf_db, 3, !streaming, 2);
        let sid_t = Tensor::from_slice(&[sid]).to_device(self.device);
        let ref_pair = self.ref_timbre.as_ref().map(|(g, p)| (g, p));
        let (wav, _) = self.generator.forward(
            feats, &f0_c, &vuv_c, &e_c, &hf_c, &sid_t, None, 1.0, ref_pair, None, None, true,
        );
        let flat = wav.to_kind(Kind::Float).flatten(0, -1);
        if trim_pad_sec {
            let trim = self.rate() as i64;
            ensure!(
                flat.size()[0] > 2 * trim,
                "HSVC voice produced no usable samples"
            );
            return Ok(flat.narrow(0, trim, flat.size()[0] - 2 * trim));
        }
        if skip > 0 {
            let hop = self.generator.config.hop_in;
            let skip_samples = (skip * hop).min(flat.size()[0]);
            return Ok(flat.narrow(0, skip_samples, flat.size()[0] - skip_samples));
        }
        Ok(flat)
    }
}
