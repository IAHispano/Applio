use super::{
    data::{Dataset, Hyper},
    events::Events,
    network::{Loss, Step, Worker},
    optim::Precision,
    persist::{self, State},
    *,
};
use crate::{
    checkpoint::Weights,
    index::{self, Algorithm},
    model::Vocoder,
};
use clap::Args;
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

#[derive(Debug, Args)]
#[group(id = "TrainingOptions")]
pub struct Train {
    #[arg(long)]
    pub model_name: String,
    #[arg(long)]
    pub sample_rate: u32,
    #[arg(long, default_value = "HiFi-GAN")]
    pub vocoder: Vocoder,
    /// Recompute generator activations and accumulate per-example gradients.
    #[arg(long)]
    pub checkpointing: bool,
    #[arg(long,value_parser=clap::value_parser!(u32).range(1..=10000))]
    pub save_every_epoch: u32,
    #[arg(long)]
    pub save_only_latest: bool,
    #[arg(long, overrides_with = "no_save_every_weights")]
    pub save_every_weights: bool,
    #[arg(long)]
    pub no_save_every_weights: bool,
    #[arg(long,default_value_t=1000,value_parser=clap::value_parser!(u32).range(1..=10000))]
    pub total_epoch: u32,
    /// Examples per device.
    #[arg(long,default_value_t=8,value_parser=clap::value_parser!(u32).range(1..=512))]
    pub batch_size: u32,
    /// Use "-" for CPU or GPU IDs such as "0-1".
    #[arg(long)]
    pub gpu: Option<String>,
    #[arg(long, overrides_with = "no_pretrained")]
    pub pretrained: bool,
    #[arg(long,conflicts_with_all=["custom_pretrained","g_pretrained_path","d_pretrained_path"])]
    pub no_pretrained: bool,
    #[arg(long)]
    pub custom_pretrained: bool,
    #[arg(long)]
    pub g_pretrained_path: Option<PathBuf>,
    #[arg(long)]
    pub d_pretrained_path: Option<PathBuf>,
    /// Discard prior G/D checkpoints and TensorBoard events before starting.
    #[arg(long)]
    pub cleanup: bool,
    #[arg(long)]
    pub cache_data_in_gpu: bool,
    #[arg(long, default_value = "Auto", value_enum, ignore_case = true)]
    pub index_algorithm: Algorithm,
    /// Do not build the retrieval index after training.
    #[arg(long)]
    pub no_index: bool,
    #[arg(long,value_parser=["fp32","fp16","bf16"])]
    pub precision: Option<String>,
}

#[derive(Clone, Copy)]
enum Phase {
    Generator,
    Discriminator,
}
impl Phase {
    fn params(self, w: &mut Worker) -> &mut Weights {
        match self {
            Self::Generator => &mut w.generator.params,
            Self::Discriminator => &mut w.discriminator.params,
        }
    }
    fn backward(self, w: &mut Worker, step: &Step) -> Result<Loss> {
        match self {
            Self::Generator => w.generator_grad(step),
            Self::Discriminator => w.discriminator_grad(step),
        }
    }
}

/// Synchronous data parallelism. Compute each device's gradients in its own
/// thread, reduce into the primary device and broadcast one AdamW update.
fn parallel(workers: &mut [Worker], phase: Phase, step: &Step) -> Result<Loss> {
    if workers.len() == 1 {
        return phase.backward(&mut workers[0], step);
    }
    let world = workers.len();
    let size = step.indices.len() / world;
    let mut total = Loss::default();
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = workers
            .iter_mut()
            .zip(step.indices.chunks_exact(size))
            .enumerate()
            .map(|(rank, (w, indices))| {
                scope.spawn(move || {
                    // Use different offsets in each device's seeded noise stream.
                    if rank > 0 {
                        let _ = tch::Tensor::rand([rank as i64 * 4], (tch::Kind::Float, w.device));
                    }
                    phase.backward(w, &Step { indices, ..*step })
                })
            })
            .collect();
        for handle in handles {
            let loss = handle
                .join()
                .map_err(|_| anyhow::anyhow!("training worker failed"))??;
            total.add(loss, 1. / world as f64);
        }
        Ok(())
    })?;
    let _guard = tch::no_grad_guard();
    let (main, replicas) = workers.split_first_mut().unwrap();
    let device = main.device;
    let params = phase.params(main);
    for replica in replicas {
        for (k, v) in phase.params(replica) {
            let mut grad = params[k].grad();
            if grad.defined() {
                let _ = grad.g_add_(&v.grad().to_device(device));
            }
        }
    }
    Ok(total)
}

struct Trainer {
    workers: Vec<Worker>,
    state: State,
    precision: Precision,
    dataset: Dataset,
    hyper: Hyper,
}
impl Trainer {
    fn update(&mut self, phase: Phase, ids: &[usize], lr: f64) -> Result<(Loss, f64)> {
        loop {
            // Replay identical random sections, posterior samples and source
            // noise on recomputation and FP16 overflow retries.
            tch::manual_seed(self.hyper.train.seed.wrapping_add(self.state.step as i64));
            let step = Step {
                h: &self.hyper,
                dataset: &self.dataset,
                indices: ids,
                scale: self.state.scaler.scale,
            };
            let loss = parallel(&mut self.workers, phase, &step)?;
            ensure!(
                loss.total().is_finite() && loss.discriminator.is_finite(),
                "non-finite loss at step {}. Check the input data or try --precision fp32",
                self.state.step
            );
            let world = self.workers.len();
            let (main, replicas) = self.workers.split_first_mut().unwrap();
            let params = phase.params(main);
            let optimizer = match phase {
                Phase::Generator => &mut self.state.g,
                Phase::Discriminator => &mut self.state.d,
            };
            let norm = optimizer.step(params, lr, step.scale * world as f64)?;
            if !norm.is_finite() {
                self.state.scaler.reduce(self.precision)?;
                continue;
            }
            let _guard = tch::no_grad_guard();
            for w in replicas {
                for (k, v) in phase.params(w) {
                    v.copy_(&params[k]);
                }
            }
            return Ok((loss, norm));
        }
    }
    fn epoch(
        &mut self,
        epoch: u32,
        batch: usize,
        lr: f64,
        events: &mut Events,
        stop: &AtomicBool,
    ) -> Result<Loss> {
        let batches = self.dataset.batches(
            batch,
            self.workers.len(),
            (self.hyper.train.seed as u64).wrapping_add(epoch as u64),
        );
        let (offset, mut avg) = if let Some(p) = self.state.partial.take() {
            ensure!(
                p.seed == self.hyper.train.seed
                    && p.devices == self.workers.len()
                    && p.batch_size == batch,
                "resume epoch {epoch} with batch size {}, {} device(s) and seed {}",
                p.batch_size,
                p.devices,
                p.seed
            );
            ensure!(
                p.layout == self.dataset.layout(),
                "restore the original dataset to resume epoch {epoch}"
            );
            ensure!(
                p.done > 0 && p.done < batches.len() && p.done as u64 <= self.state.step,
                "invalid checkpoint batch offset"
            );
            eprintln!(
                "Resuming epoch {epoch} at batch {}/{}",
                p.done + 1,
                batches.len()
            );
            (p.done, p.loss)
        } else {
            (0, Loss::default())
        };
        let progress = crate::progress::Progress::new(format!("epoch={epoch}"), batches.len())
            .with_offset(offset as u64);
        let mut reductions = 0;
        for (i, ids) in batches.iter().enumerate().skip(offset) {
            let before = self.state.scaler.scale;
            let (d, dnorm) = self.update(Phase::Discriminator, ids, lr)?;
            let (mut loss, gnorm) = self.update(Phase::Generator, ids, lr)?;
            if self.state.scaler.scale < before {
                reductions += 1;
            }
            loss.discriminator = d.discriminator;
            self.state.scaler.success(self.precision);
            self.state.step += 1;
            avg.add(loss, 1. / batches.len() as f64);
            let end = i + 1 == batches.len();
            progress.advance(
                1,
                format_args!(
                    " step={} G={:.3} D={:.3}",
                    self.state.step,
                    loss.total(),
                    loss.discriminator
                ),
            );
            // Stop only between complete D/G pairs, never between optimizers.
            if !end && stop.load(Ordering::Relaxed) {
                self.state.partial = Some(persist::PartialEpoch {
                    done: i + 1,
                    batch_size: batch,
                    devices: self.workers.len(),
                    seed: self.hyper.train.seed,
                    layout: self.dataset.layout(),
                    loss: avg,
                });
                return Ok(avg);
            }
            if end
                || (self.state.step as usize).is_multiple_of(self.hyper.train.log_interval.max(1))
            {
                events.scalars(self.state.step, loss, lr, gnorm, dnorm)?;
            }
        }
        if reductions > 0 {
            eprintln!(
                "FP16 loss scale adjusted on {reductions} batches, current scale {}",
                self.state.scaler.scale
            );
        }
        self.state.epoch = epoch;
        Ok(avg)
    }
}

impl Train {
    pub fn run(&self, device: &str, seed: Option<i64>) -> Result<Value> {
        self.run_until(device, seed, &AtomicBool::new(false))
    }

    pub fn run_until(&self, device: &str, seed: Option<i64>, stop: &AtomicBool) -> Result<Value> {
        let dir = settings::experiment(&self.model_name)?;
        let _lock = lock(&dir)?;
        let devices = devices(self.gpu.as_deref(), device)?;
        let h = Hyper::load(&dir, self.sample_rate, seed)?;
        let dataset = Dataset::load(&dir)?;
        let info = settings::read_object(&dir.join("model_info.json"))?;
        let cfg = h.config(self.vocoder, dataset.speakers)?;
        let prefs = settings::config()?;
        let precision = Precision::select(
            self.precision
                .as_deref()
                .or_else(|| prefs["precision"].as_str())
                .unwrap_or("fp32"),
            devices[0],
        )?;
        eprintln!(
            "Training {} on {devices:?} with {precision:?} | {} speakers | {} examples",
            self.model_name,
            dataset.speakers,
            dataset.len()
        );
        tch::manual_seed(h.train.seed);
        let (worker, mut state) = persist::start(self, &dir, &h, cfg, devices[0], precision)?;
        let batch = self.batch_size as usize;
        if state.epoch > 0 && state.step == 0 {
            state.step = state.epoch as u64 * dataset.len().div_ceil(batch * devices.len()) as u64;
        }
        ensure!(
            state.epoch < self.total_epoch,
            "checkpoint already trained through epoch {}. Increase --total-epoch to continue or use --cleanup to restart",
            state.epoch
        );
        let start = state.epoch + 1;
        let mut workers = vec![worker];
        for &d in devices.iter().skip(1) {
            workers.push(workers[0].replica(
                workers[0].generator.config.clone(),
                &h,
                d,
                self.cache_data_in_gpu,
            )?);
        }
        let mut trainer = Trainer {
            workers,
            state,
            precision,
            dataset,
            hyper: h,
        };
        if stop.load(Ordering::Relaxed) {
            return Ok(
                json!({"stopped":true, "epoch":trainer.state.epoch, "step":trainer.state.step}),
            );
        }
        if self.cleanup {
            persist::cleanup(&dir, &[], true)?;
        }
        let mut events = Events::new(&dir)?;
        let mut output = None;
        let mut loss = Loss::default();
        let mut saved_step = trainer.state.step;
        let mut lr = 0.;
        for epoch in start..=self.total_epoch {
            if epoch != start && stop.load(Ordering::Relaxed) {
                break;
            }
            let now = Instant::now();
            let schedule = &trainer.hyper.train;
            lr = schedule.learning_rate * schedule.lr_decay.powi(epoch as i32 - 1);
            loss = trainer.epoch(epoch, batch, lr, &mut events, stop)?;
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if epoch.is_multiple_of(self.save_every_epoch) || epoch == self.total_epoch {
                let worker = &trainer.workers[0];
                output = trainer.state.save(&dir, self, worker, lr, &info)?;
                eprintln!(
                    "Saved checkpoint at epoch {epoch}, step {}",
                    trainer.state.step
                );
                saved_step = trainer.state.step;
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                if let Err(e) = events.preview(
                    trainer.state.step,
                    &worker.generator,
                    &trainer.dataset,
                    &trainer.hyper,
                    info["embedder_model"].as_str().unwrap_or_default(),
                ) {
                    eprintln!("Warning: TensorBoard preview failed: {e:#}");
                }
            }
            eprintln!(
                "{} | epoch={epoch} | step={} | {:.2}s | mel={:.4} | kl={:.4}",
                self.model_name,
                trainer.state.step,
                now.elapsed().as_secs_f64(),
                loss.mel,
                loss.kl
            );
        }
        let steps = trainer.state.step;
        let epoch = trainer.state.epoch;
        if stop.load(Ordering::Relaxed) && saved_step != steps {
            eprintln!("Stopping training. Saving checkpoint at step {steps}...");
            output = trainer
                .state
                .save(&dir, self, &trainer.workers[0], lr, &info)
                .context("could not save the requested stop checkpoint")?;
        }
        drop(trainer);
        let index = if self.no_index || stop.load(Ordering::Relaxed) {
            None
        } else {
            Some(
                index::generate(&dir, self.index_algorithm, devices[0], true)
                    .context("training completed but index generation failed")?,
            )
        };
        if stop.load(Ordering::Relaxed) {
            return Ok(
                json!({"stopped":true,"checkpoint_dir":dir,"path":output,"epoch":epoch,"step":steps,"index":index}),
            );
        }
        Ok(
            json!({"stopped":false,"path":output,"index":index,"epoch":self.total_epoch,"first_epoch":start,"step":steps,"generator_loss":loss.total(),"discriminator_loss":loss.discriminator}),
        )
    }
}
