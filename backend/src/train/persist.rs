use super::{
    data::Hyper,
    network::{Loss, Worker},
    optim::{Adam, Precision, Scaler},
    trainer::Train,
    *,
};
use crate::{
    checkpoint::{self, Checkpoint, Weights},
    model::{Config, Synthesizer, Vocoder, discriminator::MultiPeriod},
    resources,
};
use sha2::{Digest, Sha256};
use tch::{Kind, Tensor};

/// Only present for a stop between batches. Keep iteration equal to the
/// last fully completed epoch for older checkpoint readers.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct PartialEpoch {
    pub done: usize,
    pub batch_size: usize,
    pub devices: usize,
    pub seed: i64,
    pub layout: String,
    pub loss: Loss,
}

pub struct State {
    pub partial: Option<PartialEpoch>,
    pub epoch: u32,
    pub step: u64,
    pub g: Adam,
    pub d: Adam,
    pub scaler: Scaler,
}
fn suffix(name: &str, prefix: &str) -> Option<u64> {
    name.strip_prefix(prefix)?
        .strip_suffix(".pth")?
        .parse()
        .ok()
}
fn latest(dir: &Path) -> Result<Option<(PathBuf, PathBuf)>> {
    let mut latest = None;
    let mut best = (0, false, 0);
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|n| suffix(n, "G_")) else {
            continue;
        };
        let gen_path = entry.path();
        let disc_path = dir.join(format!("D_{id}.pth"));
        if !disc_path.is_file() {
            continue;
        }
        let meta = checkpoint::metadata(&gen_path)?;
        let key = (
            meta["iteration"].as_u64().unwrap_or(0),
            // A partial next epoch supersedes the completed one even if
            // the older Python pair uses a large fixed filename suffix.
            meta["applio_partial"].is_object(),
            meta["step"].as_u64().unwrap_or(id),
        );
        if key > best {
            best = key;
            latest = Some((gen_path, disc_path));
        }
    }
    Ok(latest)
}

pub fn cleanup(dir: &Path, keep: &[&str], logs: bool) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !entry.file_type()?.is_file() || keep.contains(&name) {
            continue;
        }
        if suffix(name, "G_").is_some()
            || suffix(name, "D_").is_some()
            || (logs
                && (name.starts_with("events.out.tfevents.")
                    || (name.starts_with("added") && name.ends_with(".index"))))
        {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}
fn load_pretrained(opts: &Train, cfg: &Config) -> Result<(Option<Weights>, Option<Weights>)> {
    if opts.no_pretrained {
        return Ok((None, None));
    }
    let (pg, pd) = if opts.custom_pretrained
        || opts.g_pretrained_path.is_some()
        || opts.d_pretrained_path.is_some()
    {
        (
            settings::resolve(
                opts.g_pretrained_path
                    .as_deref()
                    .context("missing pretrained generator")?,
            )?,
            settings::resolve(
                opts.d_pretrained_path
                    .as_deref()
                    .context("missing pretrained discriminator")?,
            )?,
        )
    } else {
        resources::pretrained(cfg.vocoder, cfg.sr)?
    };
    eprintln!(
        "Loading pretrained networks from {} and {}",
        pg.display(),
        pd.display()
    );
    let mut g = checkpoint::load(pg, Device::Cpu)?.weights;
    ensure!(
        g.contains_key("enc_q.pre.weight"),
        "expected a generator training checkpoint with a posterior encoder"
    );
    let emb = Tensor::randn(
        [cfg.model.spk_embed_dim, cfg.model.gin_channels],
        (Kind::Float, Device::Cpu),
    );
    g.insert("emb_g.weight".to_owned(), emb);
    let d = checkpoint::load(pd, Device::Cpu)?.weights;
    Ok((Some(g), Some(d)))
}

pub fn start(
    opts: &Train,
    dir: &Path,
    h: &Hyper,
    mut cfg: Config,
    device: Device,
    precision: Precision,
) -> Result<(Worker, State)> {
    let (mut epoch, mut step) = (0, 0);
    let mut partial = None;
    let mut gm = Weights::new();
    let mut dm = Weights::new();
    let mut scaler = Scaler::new(precision);
    let (g, d) = if !opts.cleanup
        && let Some((pg, pd)) = latest(dir)?
    {
        eprintln!(
            "Restoring checkpoints {} and {}",
            pg.display(),
            pd.display()
        );
        let Checkpoint {
            meta,
            weights: g,
            optimizer,
        } = checkpoint::resume(&pg, Device::Cpu)?;
        gm = optimizer;
        let Checkpoint {
            meta: disc_meta,
            weights: d,
            optimizer,
        } = checkpoint::resume(&pd, Device::Cpu)?;
        dm = optimizer;
        ensure!(
            meta["iteration"] == disc_meta["iteration"]
                && meta["step"] == disc_meta["step"]
                && meta["applio_partial"] == disc_meta["applio_partial"],
            "generator and discriminator checkpoints are from different steps"
        );
        ensure!(
            meta["vocoder"].is_null() || meta["vocoder"] == json!(cfg.vocoder),
            "checkpoint uses a different vocoder"
        );
        ensure!(
            meta["sr"].is_null() || meta["sr"] == cfg.sr,
            "checkpoint uses a different sample rate"
        );
        let speakers = g
            .get("emb_g.weight")
            .context("missing speaker embedding")?
            .size2()?
            .0;
        ensure!(
            speakers >= cfg.model.spk_embed_dim,
            "dataset contains new speaker IDs, use a new experiment or --cleanup"
        );
        cfg.model.spk_embed_dim = speakers;
        epoch = meta["iteration"]
            .as_u64()
            .context("missing checkpoint epoch")?
            .try_into()?;
        step = meta["step"].as_u64().unwrap_or(0);
        partial = serde_json::from_value(meta["applio_partial"].clone())
            .context("invalid partial epoch checkpoint")?;
        if precision == Precision::Fp16 && meta["scaler"]["scale"].is_number() {
            scaler = Scaler {
                scale: meta["scaler"]["scale"].as_f64().context("missing scale")?,
                successes: meta["scaler"]["_growth_tracker"]
                    .as_u64()
                    .unwrap_or_default()
                    .try_into()?,
            };
            ensure!(
                scaler.scale.is_finite() && scaler.scale > 0. && scaler.successes < 2000,
                "invalid saved loss scale"
            );
        }
        if gm.is_empty() || dm.is_empty() {
            eprintln!("Warning: this checkpoint lacks optimizer state, starting new AdamW moments");
        }
        (Some(g), Some(d))
    } else {
        load_pretrained(opts, &cfg)?
    };
    let generator = Synthesizer::new(cfg.clone(), g, device, true)
        .context("generator config and weights must match")?;
    let discriminator = MultiPeriod::new(cfg.vocoder, d, device)
        .context("discriminator config and weights must match")?;
    let g = Adam::new(&generator.params, &h.train, gm, step)?;
    let d = Adam::new(&discriminator.params, &h.train, dm, step)?;
    let worker = Worker::new(
        generator,
        discriminator,
        h,
        device,
        precision,
        opts.checkpointing,
        opts.cache_data_in_gpu,
    );
    Ok((
        worker,
        State {
            partial,
            epoch,
            step,
            g,
            d,
            scaler,
        },
    ))
}

fn export(
    epoch: u32,
    step: u64,
    path: &Path,
    name: &str,
    g: &Synthesizer,
    info: &Value,
) -> Result<()> {
    let _guard = tch::no_grad_guard();
    let c = &g.config;
    let version = if c.model.text_enc_hidden_dim == 256 {
        "v1"
    } else {
        "v2"
    };
    let digest = Sha256::digest(format!(
        "{name}-{}-{}-{}-{version}-{}",
        epoch,
        step,
        c.sr,
        c.as_array()
    ));
    let meta = json!({
        "model_name":name,"epoch":epoch,"step":step,"config":c.as_array(),"sr":c.sr,"f0":c.f0,
        "version":version,"vocoder":c.vocoder,"speakers_id":c.model.spk_embed_dim,
        "author":settings::config()?["model_author"],"dataset_length":info["total_dataset_duration"],
        "embedder_model":info["embedder_model"],"model_hash":format!("{digest:x}"),
        "creation_date":chrono::Local::now().naive_local().format("%Y-%m-%dT%H:%M:%S%.6f").to_string()
    });
    let mut weights = Weights::new();
    for (k, v) in &g.params {
        if !k.starts_with("enc_q.") {
            weights.insert(k.clone(), v.to_device(Device::Cpu).to_kind(Kind::Half));
        }
    }
    checkpoint::save(path, "weight", &weights, &meta)
}

impl State {
    pub fn save(
        &self,
        dir: &Path,
        opts: &Train,
        worker: &Worker,
        lr: f64,
        info: &Value,
    ) -> Result<Option<PathBuf>> {
        let stage = tempfile::tempdir_in(dir)?;
        let g = &worker.generator;
        let scaler = if worker.uses_fp16() {
            json!({"scale":self.scaler.scale,"growth_factor":2.0,"backoff_factor":0.5,"growth_interval":2000,"_growth_tracker":self.scaler.successes})
        } else {
            json!({})
        };
        let mut meta = json!({"iteration":self.epoch,"step":self.step,"learning_rate":lr,"applio_scaler":self.scaler,"scaler":scaler,"vocoder":g.config.vocoder,"sr":g.config.sr});
        if let Some(partial) = &self.partial {
            meta["applio_partial"] = serde_json::to_value(partial)?;
        }
        let id = if opts.save_only_latest {
            2333333
        } else {
            self.step
        };
        let (g_name, d_name) = (format!("G_{id}.pth"), format!("D_{id}.pth"));
        let mut files = vec![g_name.as_str(), d_name.as_str()];
        for (name, model, adam) in [
            (&g_name, &g.params, &self.g),
            (&d_name, &worker.discriminator.params, &self.d),
        ] {
            checkpoint::save_training(
                &stage.path().join(name),
                model,
                checkpoint::AdamState {
                    moments: &adam.state,
                    step: adam.steps,
                    betas: adam.betas,
                    eps: adam.eps,
                    lr,
                },
                &meta,
            )?;
        }
        let name = format!("{}_{}e_{}s.pth", opts.model_name, self.epoch, self.step);
        let mut output = None;
        if !opts.no_save_every_weights || self.epoch == opts.total_epoch {
            export(
                self.epoch,
                self.step,
                &stage.path().join(&name),
                &opts.model_name,
                g,
                info,
            )?;
            files.push(&name);
            output = Some(dir.join(&name));
        }
        publish(dir, stage.path(), &[], &files)?;
        if opts.save_only_latest {
            cleanup(dir, &files, false)?;
        }
        Ok(output)
    }
}

/// Recover a portable inference model even if training stopped before its final epoch.
#[derive(Debug, clap::Args)]
pub struct ExportModel {
    /// Generator checkpoint G_*.pth from a training directory.
    #[arg(long, alias = "generator")]
    pub pth_path: PathBuf,
    #[arg(long)]
    pub output_path: Option<PathBuf>,
    /// Directory containing the experiment config.json and optional model_info.json.
    #[arg(long)]
    pub model_path: Option<PathBuf>,
    #[arg(long)]
    pub model_name: Option<String>,
    /// Override this for old checkpoints with no vocoder metadata.
    #[arg(long)]
    pub vocoder: Option<Vocoder>,
    #[arg(long)]
    pub step: Option<u64>,
    #[arg(long)]
    pub epoch: Option<u32>,
}

impl ExportModel {
    pub fn run(&self) -> Result<Value> {
        let source = settings::resolve(&self.pth_path)?;
        let dir = match &self.model_path {
            Some(path) => settings::resolve(path)?,
            None => source
                .canonicalize()?
                .parent()
                .context("missing model folder")?
                .to_owned(),
        };
        let name = self
            .model_name
            .as_deref()
            .or_else(|| dir.file_name()?.to_str())
            .context("provide a model name")?;
        settings::validate_name(name)?;
        let ck = checkpoint::load(&source, Device::Cpu)?;
        ensure!(
            ck.weights.contains_key("enc_q.pre.weight"),
            "expected a generator training checkpoint"
        );
        let speakers = ck
            .weights
            .get("emb_g.weight")
            .context("missing speaker embedding")?
            .size2()?
            .0;
        let info = settings::read_object(&dir.join("model_info.json"))?;
        let vocoder = match self.vocoder {
            Some(v) => v,
            None => ck.meta["vocoder"]
                .as_str()
                .or_else(|| info["vocoder"].as_str())
                .unwrap_or("HiFi-GAN")
                .parse()
                .map_err(anyhow::Error::msg)?,
        };
        let sr = settings::read_json(&dir.join("config.json"))?["data"]["sample_rate"]
            .as_u64()
            .context("missing config sample rate")?
            .try_into()?;
        ensure!(
            ck.meta["sr"].is_null() || crate::model::sample_rate(&ck.meta["sr"])? == sr as i64,
            "generator and training config use different sample rates"
        );
        let h = Hyper::load(&dir, sr, None)?;
        let mut config = h.config(vocoder, speakers)?;
        config.f0 = ck.weights.contains_key("enc_p.emb_pitch.weight");
        let generator = Synthesizer::new(config, Some(ck.weights), Device::Cpu, true)?;
        let epoch = self.epoch.unwrap_or(
            ck.meta["iteration"]
                .as_u64()
                .unwrap_or_default()
                .try_into()?,
        );
        let step = self
            .step
            .or_else(|| ck.meta["step"].as_u64())
            .or_else(|| suffix(source.file_name()?.to_str()?, "G_").filter(|n| *n != 2333333))
            .unwrap_or_default();
        let output = match &self.output_path {
            Some(path) => settings::resolve(path)?,
            None => dir.join(format!("{name}_{epoch}e_{step}s.pth")),
        };
        settings::distinct_output(&source, &output)?;
        export(epoch, step, &output, name, &generator, &info)?;
        Ok(
            json!({"path":output,"epoch":epoch,"step":step,"speakers_id":speakers,"sr":sr,"vocoder":vocoder}),
        )
    }
}
