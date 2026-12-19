//! Build the fixed validation inputs used for TensorBoard audio comparisons.
use super::*;
use crate::{
    audio::{Audio, reflect},
    hubert::Hubert,
    pitch::{self, PitchTracker, Purpose},
    resources,
};
use tch::Tensor;

#[derive(Debug, clap::Args)]
pub struct Reference {
    /// Defaults to the reference recording bundled with Applio.
    #[arg(long)]
    pub input_path: Option<PathBuf>,
    /// Defaults to the reference subdirectory of the configured logs directory.
    #[arg(long)]
    pub output_folder: Option<PathBuf>,
    /// Comma-separated list of embedders.
    #[arg(long, value_delimiter = ',', default_value = "contentvec,spin,spin-v2")]
    pub embedder_model: Vec<String>,
}

impl Reference {
    pub fn run(&self, device: Device) -> Result<Value> {
        let _no_grad = tch::no_grad_guard();
        let input = match &self.input_path {
            Some(p) => settings::resolve(p)?,
            None => settings::fixtures().join("reference/reference.wav"),
        };
        let dir = match &self.output_folder {
            Some(p) => settings::resolve(p)?,
            None => settings::experiment("reference")?,
        };
        let _lock = lock_directory(&dir)?;
        let stage = tempfile::tempdir_in(&dir)?;
        let mut audio = Audio::load(&input)?.at_rate(16000).samples;
        audio.truncate(audio.len() / 320 * 320);
        ensure!(audio.len() >= 640, "reference audio must be at least 40 ms");
        let pitch = PitchTracker::load("rmvpe", device, Purpose::Analysis)?.extract(&audio)?;
        let mut files = vec!["pitch_fine.npy".to_owned(), "pitch_coarse.npy".to_owned()];
        Tensor::from_slice(&pitch).write_npy(stage.path().join(&files[0]))?;
        Tensor::from_slice(&pitch::coarse(&pitch)).write_npy(stage.path().join(&files[1]))?;
        // HuBERT has a 400-sample receptive field and 320-sample stride.
        let waveform = Tensor::from_slice(&reflect(&audio, 40));
        for name in &self.embedder_model {
            let model = Hubert::load(resources::embedder(name, None)?, device)?;
            let features = model.encode(&waveform, false)?.squeeze_dim(0);
            ensure!(
                features.size2()?.0 as usize == audio.len() / 320,
                "unexpected {name} frame count"
            );
            fs::create_dir(stage.path().join(name))
                .with_context(|| format!("preparing reference directory for {name}"))?;
            let relative = format!("{name}/feats.npy");
            features
                .to_device(Device::Cpu)
                .write_npy(stage.path().join(&relative))?;
            files.push(relative);
        }
        let names = files.iter().map(String::as_str).collect::<Vec<_>>();
        publish(&dir, stage.path(), &[], &names)?;
        Ok(
            json!({"path":dir, "files":files, "pitch_frames":pitch.len(), "feature_frames":audio.len()/320}),
        )
    }
}
