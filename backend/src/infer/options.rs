use super::*;
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};

#[derive(Default, Clone, Copy, Debug, ValueEnum, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    #[default]
    Wav,
    Mp3,
    Flac,
    Ogg,
    M4a,
    Opus,
}
impl Format {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Mp3 => "mp3",
            Self::Flac => "flac",
            Self::Ogg => "ogg",
            Self::M4a => "m4a",
            Self::Opus => "opus",
        }
    }
}
#[derive(Default, Clone, Copy, Debug, ValueEnum, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    #[default]
    Input,
    Output,
}
#[derive(Clone, Debug, Args, Deserialize, Serialize)]
#[serde(default)]
pub struct Options {
    /// Voice model (.pth or Applio .onnx).
    #[arg(long, alias = "model-path", default_value="", value_parser=voice_path)]
    pub pth_path: PathBuf,
    #[arg(long)]
    pub index_path: Option<PathBuf>,
    #[arg(long, default_value_t = 0., allow_negative_numbers = true)]
    pub pitch: f32,
    #[arg(long, default_value_t = 0.3)]
    pub index_rate: f32,
    #[arg(long, default_value_t = 1.)]
    pub volume_envelope: f32,
    #[arg(long, default_value_t = 0.33)]
    pub protect: f32,
    /// rmvpe, fcpe, swift, crepe, crepe-tiny or hybrid[rmvpe+fcpe].
    #[arg(long, default_value = "rmvpe")]
    pub f0_method: String,
    #[arg(long)]
    pub f0_autotune: bool,
    #[arg(long, default_value_t = 1.)]
    pub f0_autotune_strength: f32,
    #[arg(long)]
    pub proposed_pitch: bool,
    #[arg(long, default_value_t = 155.)]
    pub proposed_pitch_threshold: f32,
    #[arg(long, value_enum, default_value = "wav", ignore_case = true)]
    pub export_format: Format,
    #[arg(long, default_value = "contentvec")]
    pub embedder_model: String,
    #[arg(long)]
    pub embedder_model_custom: Option<PathBuf>,
    #[arg(long)]
    pub formant_shifting: bool,
    #[arg(long, default_value_t = 1.)]
    pub formant_qfrency: f64,
    #[arg(long, default_value_t = 1.)]
    pub formant_timbre: f64,
    #[arg(long, default_value_t = 0)]
    pub sid: i64,
    #[arg(long, value_enum, default_value = "off", ignore_case = true)]
    pub cleanup_mode: Cleanup,
    #[arg(long, default_value_t = 12.)]
    pub cleanup_strength: f32,
    #[arg(long, value_enum, default_value = "input")]
    pub cleanup_stage: Stage,
    #[arg(long)]
    pub decoder_fp16: bool,
    /// Use the native model or a cached ONNX decoder for HiFi-GAN.
    #[arg(long,value_parser=["torch","onnx"])]
    pub inference_engine: Option<String>,
    #[arg(long,default_value="auto",value_parser=["auto","float32","float16"],env="APPLIO_ONNX_PRECISION")]
    pub onnx_precision: String,
    /// Optional output sample rate, after synthesis.
    #[arg(long, default_value_t = 0)]
    pub resample_sr: u32,
    /// Optional reference audio file for HSVC V5 One-Shot / vocal-color timbre cloning.
    #[arg(long)]
    pub hsvc_ref_audio: Option<PathBuf>,
    /// Optional HSVCReferenceEncoder checkpoint (.pth) for HSVC V5 One-Shot mode.
    #[arg(long)]
    pub hsvc_ref_encoder: Option<PathBuf>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            pth_path: PathBuf::new(),
            index_path: None,
            pitch: 0.,
            index_rate: 0.3,
            volume_envelope: 1.,
            protect: 0.33,
            f0_method: "rmvpe".to_owned(),
            f0_autotune: false,
            f0_autotune_strength: 1.,
            proposed_pitch: false,
            proposed_pitch_threshold: 155.,
            export_format: Format::Wav,
            embedder_model: "contentvec".to_owned(),
            embedder_model_custom: None,
            formant_shifting: false,
            formant_qfrency: 1.,
            formant_timbre: 1.,
            sid: 0,
            cleanup_mode: Cleanup::Off,
            cleanup_strength: 12.,
            cleanup_stage: Stage::Input,
            resample_sr: 0,
            decoder_fp16: false,
            inference_engine: None,
            onnx_precision: "auto".into(),
            hsvc_ref_audio: None,
            hsvc_ref_encoder: None,
        }
    }
}
fn voice_path(s: &str) -> Result<PathBuf> {
    Ok(PathBuf::from(s))
}
impl Options {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.pth_path.as_os_str().is_empty(),
            "a voice model is required (--pth-path)"
        );
        ensure!(
            (-24.0..=24.).contains(&self.pitch),
            "pitch must be within ±24 semitones"
        );
        ensure!(
            (0.0..=1.).contains(&self.index_rate)
                && (0.0..=1.).contains(&self.volume_envelope)
                && (0.0..=0.5).contains(&self.protect),
            "invalid index rate, volume envelope or protection"
        );
        ensure!(
            (0.0..=1.).contains(&self.f0_autotune_strength)
                && (50.0..=1200.).contains(&self.proposed_pitch_threshold),
            "invalid tuning parameters"
        );
        ensure!(
            self.sid >= 0
                && self.formant_qfrency.is_finite()
                && self.formant_qfrency >= 0.
                && self.formant_timbre.is_finite()
                && self.formant_timbre > 0.,
            "invalid speaker ID or formant parameters"
        );
        ensure!(
            self.resample_sr == 0 || (8000..=192000).contains(&self.resample_sr),
            "invalid output sample rate"
        );
        ensure!(
            (1.0..=30.).contains(&self.cleanup_strength),
            "invalid cleanup strength"
        );
        Ok(())
    }
    pub fn tuning(&self) -> Tuning {
        Tuning {
            semitones: self.pitch,
            autotune: self.f0_autotune.then_some(self.f0_autotune_strength),
            target: self.proposed_pitch.then_some(self.proposed_pitch_threshold),
        }
    }
}
