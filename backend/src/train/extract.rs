use super::*;
use crate::{
    audio::Audio,
    hubert::Hubert,
    pitch::{self, PitchTracker, Purpose},
    resources,
};
use clap::Args;
use rand::seq::SliceRandom;
use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicUsize, Ordering},
};
use tch::Tensor;

#[derive(Debug, Args)]
pub struct Extract {
    #[arg(long)]
    pub model_name: String,
    #[arg(long)]
    pub sample_rate: u32,
    #[arg(long, default_value = "rmvpe")]
    pub f0_method: String,
    /// CPU threads available to the model.
    #[arg(long,value_parser=clap::value_parser!(u32).range(1..=256))]
    pub cpu_cores: Option<u32>,
    /// Use "-" for CPU or GPU IDs such as "0-1".
    #[arg(long)]
    pub gpu: Option<String>,
    #[arg(long, default_value = "contentvec")]
    pub embedder_model: String,
    #[arg(long)]
    pub embedder_model_custom: Option<PathBuf>,
    #[arg(long,default_value_t=2,value_parser=clap::value_parser!(u32).range(0..=10))]
    pub include_mutes: u32,
}

fn wavs(dir: &Path) -> Result<Vec<PathBuf>> {
    let source = dir.join("sliced_audios");
    let mut wavs = Vec::new();
    for file in fs::read_dir(&source)
        .with_context(|| format!("preprocess a dataset first, missing {}", source.display()))?
    {
        let f = file?;
        if f.file_type()?.is_file() && f.path().extension().is_some_and(|s| s == "wav") {
            wavs.push(f.path());
        }
    }
    ensure!(!wavs.is_empty(), "no audio in {}", source.display());
    wavs.sort();
    Ok(wavs)
}
fn paths(dir: &Path, stem: &str) -> [PathBuf; 4] {
    [
        dir.join(format!("sliced_audios/{stem}.wav")),
        dir.join(format!("extracted/{stem}.npy")),
        dir.join(format!("f0/{stem}.wav.npy")),
        dir.join(format!("f0_voiced/{stem}.wav.npy")),
    ]
}
fn line(paths: &[PathBuf; 4], sid: u16) -> Result<String> {
    let mut line = String::new();
    for path in paths {
        let p = path.to_str().context("non-UTF8 dataset path")?;
        ensure!(!p.contains(['|', '\n', '\r']), "invalid filelist path: {p}");
        line.push_str(&p.replace('\\', "/"));
        line.push('|');
    }
    line.push_str(&sid.to_string());
    Ok(line)
}
fn prepare(
    dir: &Path,
    stage: &Path,
    inputs: &[PathBuf],
    sr: u32,
    mutes: u32,
    mut info: Value,
) -> Result<Value> {
    let mut ids = BTreeSet::new();
    let mut rows = Vec::new();
    for file in inputs {
        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .context("invalid audio filename")?;
        if !paths(stage, stem)[1..].iter().all(|p| p.is_file()) {
            continue;
        }
        let sid = stem
            .split('_')
            .next()
            .unwrap()
            .parse::<u16>()
            .with_context(|| format!("invalid speaker id in {stem}"))?;
        ids.insert(sid);
        rows.push(line(&paths(dir, stem), sid)?);
    }
    let count = rows.len();
    let speakers = 1 + u32::from(
        *ids.last()
            .context("no complete wave, features and pitch pairs")?,
    );
    if mutes > 0 {
        let folder = match info["embedder_model"].as_str() {
            Some("spin") => "mute_spin",
            Some("spin-v2") => "mute_spin-v2",
            _ => "mute",
        };
        let mut found = false;
        for root in [
            settings::logs()?,
            settings::fixtures(),
            settings::root().join("logs"),
        ] {
            let base = std::path::absolute(root.join(folder))?;
            let mut mute = paths(&base, "mute");
            mute[0] = base.join(format!("sliced_audios/mute{sr}.wav"));
            if mute.iter().all(|p| p.is_file()) {
                for &sid in &ids {
                    rows.extend(std::iter::repeat_n(line(&mute, sid)?, mutes as usize));
                }
                found = true;
                break;
            }
        }
        if !found {
            eprintln!("Warning: mute samples missing for {sr} Hz");
        }
    }
    info["speakers_id"] = json!(speakers);
    rows.shuffle(&mut rand::rng());
    settings::atomic_write(&stage.join("filelist.txt"), rows.join("\n").as_bytes())?;
    settings::write_json(&stage.join("model_info.json"), &info)?;
    Ok(
        json!({"path":dir.join("filelist.txt"),"segments":count,"rows":rows.len(),"speakers_id":speakers}),
    )
}
pub fn filelist(dir: &Path, sr: u32, include_mutes: u32) -> Result<Value> {
    ensure!(include_mutes <= 10, "at most 10 mute samples per speaker");
    let dir = std::path::absolute(dir)?;
    let _lock = lock(&dir)?;
    let info = settings::read_object(&dir.join("model_info.json"))?;
    prepare(&dir, &dir, &wavs(&dir)?, sr, include_mutes, info)
}

/// Keep HuBERT attention bounded for unsplit recordings. Overlap by one
/// second on either side and preserve the original convolution frame grid.
fn features(net: &Hubert, x: &[f32]) -> Result<Tensor> {
    const CORE: usize = 16000 * 20;
    const CONTEXT: usize = 16000;
    let mut chunks = Vec::new();
    for i in (0..x.len()).step_by(CORE) {
        let start = i.saturating_sub(CONTEXT);
        let end = (i + CORE + CONTEXT).min(x.len());
        let y = net
            .encode(&Tensor::from_slice(&x[start..end]), false)?
            .squeeze_dim(0);
        let from = ((i - start) / 320) as i64;
        let size = (y.size()[0] - from).min((CORE / 320) as i64);
        if size > 0 {
            chunks.push(y.narrow(0, from, size).to_device(Device::Cpu));
        }
    }
    ensure!(
        !chunks.is_empty(),
        "recording too short for feature extraction"
    );
    let y = Tensor::cat(&chunks, 0).contiguous();
    ensure!(
        y.isfinite().all().int64_value(&[]) == 1,
        "non-finite HuBERT features"
    );
    Ok(y)
}
impl Extract {
    fn worker(
        &self,
        device: Device,
        embedder: &Path,
        files: &[PathBuf],
        next: &AtomicUsize,
        progress: &crate::progress::Progress,
        stage: &Path,
    ) -> Result<()> {
        let _guard = tch::no_grad_guard();
        let net = Hubert::load(embedder, device)?;
        let mut pitch = PitchTracker::load(&self.f0_method, device, Purpose::Training)?;
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(file) = files.get(i) else { break };
            let x = Audio::load(file)?;
            ensure!(
                x.rate == self.sample_rate,
                "{} is {} Hz, expected {} Hz",
                file.display(),
                x.rate,
                self.sample_rate
            );
            let x = x.at_rate(16000).samples;
            let name = file
                .file_stem()
                .and_then(|s| s.to_str())
                .context("invalid filename")?;
            let [_, feat, coarse, fine] = paths(stage, name);
            let hz = pitch
                .extract(&x)
                .with_context(|| format!("extracting pitch for {name}"))?;
            let hidden =
                features(&net, &x).with_context(|| format!("extracting features for {name}"))?;
            Tensor::from_slice(&pitch::coarse(&hz)).write_npy(coarse)?;
            Tensor::from_slice(&hz).write_npy(fine)?;
            hidden.write_npy(feat)?;
            progress.inc();
        }
        Ok(())
    }
    pub fn run(&self, device: &str) -> Result<Value> {
        let dir = settings::experiment(&self.model_name)?;
        let _lock = lock(&dir)?;
        let cfg = dir.join("config.json");
        let mut files = vec!["model_info.json", "filelist.txt"];
        let stage = tempfile::tempdir_in(&dir)?;
        if cfg.exists() {
            ensure!(
                settings::read_json(&cfg)?["data"]["sample_rate"] == self.sample_rate,
                "existing training config uses a different sample rate"
            );
        } else {
            settings::write_json(
                &stage.path().join("config.json"),
                &template(self.sample_rate)?,
            )?;
            files.push("config.json");
        }
        let inputs = wavs(&dir)?;
        for sub in FEATURES {
            fs::create_dir(stage.path().join(sub))?;
        }
        let mut devices = devices(self.gpu.as_deref(), device)?;
        devices.truncate(inputs.len());
        if let Some(threads) = self.cpu_cores {
            tch::set_num_threads((threads as i32 / devices.len() as i32).max(1));
        }
        let embedder =
            resources::embedder(&self.embedder_model, self.embedder_model_custom.as_deref())?;
        let next = AtomicUsize::new(0);
        let progress =
            crate::progress::Progress::new(format!("Extracting {devices:?}"), inputs.len());
        std::thread::scope(|scope| -> Result<()> {
            let worker = |d| self.worker(d, &embedder, &inputs, &next, &progress, stage.path());
            let workers: Vec<_> = devices
                .iter()
                .map(|d| scope.spawn(move || worker(*d)))
                .collect();
            for worker in workers {
                worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("extraction worker failed"))??;
            }
            Ok(())
        })?;
        let mut info = settings::read_object(&dir.join("model_info.json"))?;
        info["embedder_model"] = if self.embedder_model == "custom" {
            json!(embedder)
        } else {
            json!(self.embedder_model)
        };
        info["f0_method"] = json!(self.f0_method);
        let result = prepare(
            &dir,
            stage.path(),
            &inputs,
            self.sample_rate,
            self.include_mutes,
            info,
        )?;
        publish(&dir, stage.path(), &FEATURES, &files)?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_speakers_and_unicode() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path().join("نموذج_صوت");
        for s in ["0_0_1", "5_0_2"] {
            for p in paths(&dir, s) {
                settings::atomic_write(&p, &[])?;
            }
        }
        settings::atomic_write(&dir.join("sliced_audios/7_0_2.wav"), &[])?;
        let result = filelist(&dir, 40000, 0)?;
        assert_eq!(result["speakers_id"], 6);
        let rows = fs::read_to_string(dir.join("filelist.txt"))?;
        assert_eq!(rows.lines().count(), 2);
        assert!(
            rows.lines()
                .all(|row| row.contains("نموذج_صوت") && row.split('|').count() == 5)
        );
        Ok(())
    }
}
