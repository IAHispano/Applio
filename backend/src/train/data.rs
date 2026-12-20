use super::*;
use crate::{
    audio::Audio,
    model::{Config, ModelConfig, Vocoder},
    spectral::{self, Mel, Scale},
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use std::collections::HashMap;
use tch::{Kind, Tensor};

#[derive(Deserialize, Clone)]
pub struct Schedule {
    pub seed: i64,
    pub learning_rate: f64,
    pub betas: [f64; 2],
    pub eps: f64,
    pub lr_decay: f64,
    pub segment_size: i64,
    pub c_mel: f64,
    pub c_kl: f64,
    pub log_interval: usize,
}

#[derive(Deserialize, Clone)]
pub struct AudioConfig {
    pub sample_rate: i64,
    pub filter_length: i64,
    pub hop_length: i64,
    pub win_length: i64,
    pub n_mel_channels: i64,
    pub mel_fmin: f64,
    pub mel_fmax: Option<f64>,
}

#[derive(Deserialize, Clone)]
pub struct Hyper {
    pub train: Schedule,
    pub data: AudioConfig,
    pub model: ModelConfig,
}

impl Hyper {
    pub fn load(dir: &Path, sr: u32, seed: Option<i64>) -> Result<Self> {
        let mut h: Self = serde_json::from_value(
            settings::read_json(&dir.join("config.json"))
                .context("run feature extraction before training")?,
        )
        .context("invalid training config")?;
        if let Some(seed) = seed {
            h.train.seed = seed;
        }
        let d = &h.data;
        let t = &h.train;
        ensure!(
            d.sample_rate == sr as i64 && d.hop_length == d.sample_rate / 100 && d.hop_length > 0,
            "training sample rate must match the extracted dataset"
        );
        ensure!(
            (d.hop_length..=8192).contains(&d.filter_length)
                && (1..=d.filter_length).contains(&d.win_length)
                && (1..=1024).contains(&d.n_mel_channels)
                && d.mel_fmin >= 0.
                && d.mel_fmax
                    .is_none_or(|f| f > d.mel_fmin && f <= d.sample_rate as f64 / 2.),
            "invalid spectral parameters"
        );
        ensure!(
            t.segment_size % d.hop_length == 0
                && (1..=900).contains(&(t.segment_size / d.hop_length)),
            "segment_size must be a positive multiple of the hop length up to 9 seconds"
        );
        ensure!(
            t.learning_rate > 0.
                && t.eps > 0.
                && t.lr_decay > 0.
                && t.c_mel >= 0.
                && t.c_kl >= 0.
                && t.betas.iter().all(|b| (0.0..1.0).contains(b)),
            "invalid optimization parameters"
        );
        Ok(h)
    }
    pub fn config(&self, vocoder: Vocoder, speakers: i64) -> Result<Config> {
        let mut model = self.model.clone();
        model.spk_embed_dim = speakers;
        let cfg = Config {
            model,
            sr: self.data.sample_rate,
            spec_channels: self.data.filter_length / 2 + 1,
            f0: true,
            vocoder,
        };
        cfg.validate()?;
        Ok(cfg)
    }
    pub fn mel(&self, device: Device) -> Mel {
        let d = &self.data;
        Mel::new(
            d.filter_length,
            d.hop_length,
            d.win_length,
            spectral::filters(
                d.sample_rate,
                d.filter_length,
                d.n_mel_channels,
                d.mel_fmin,
                d.mel_fmax.unwrap_or(d.sample_rate as f64 / 2.),
                Scale::Slaney,
            ),
            device,
        )
    }
}

struct Row {
    wav: PathBuf,
    features: PathBuf,
    coarse: PathBuf,
    pitch: PathBuf,
    sid: i64,
    bytes: u64,
}

pub struct Dataset {
    rows: Vec<Row>,
    pub speakers: i64,
}
impl Dataset {
    pub fn load(dir: &Path) -> Result<Self> {
        let manifest = fs::read_to_string(dir.join("filelist.txt"))
            .context("no training manifest, run extraction first")?;
        let root = settings::code_root();
        let resolve = |field: &str| -> Result<PathBuf> {
            let raw = Path::new(field);
            let mut candidates = vec![raw.to_path_buf()];
            if raw.is_relative() {
                candidates.extend([root.join(raw), dir.join(raw)]);
            }
            // An experiment may have moved between machines or drives.
            if let Some((parent, name)) =
                raw.parent().and_then(Path::file_name).zip(raw.file_name())
            {
                candidates.push(dir.join(parent).join(name));
                if name.to_string_lossy().starts_with("mute")
                    && let Some(base) = raw
                        .parent()
                        .and_then(Path::parent)
                        .and_then(Path::file_name)
                {
                    candidates.push(settings::fixtures().join(base).join(parent).join(name));
                }
            }
            candidates
                .into_iter()
                .find(|p| p.is_file())
                .with_context(|| format!("missing training file {field}"))
        };
        let mut rows = Vec::new();
        let mut speakers = 0;
        for (i, s) in manifest.lines().enumerate() {
            if s.trim().is_empty() {
                continue;
            }
            let parts: Vec<_> = s.split('|').collect();
            let [wav, feat, coarse, fine, sid] = parts.as_slice() else {
                bail!("expected five fields in filelist.txt line {}", i + 1)
            };
            let sid = sid
                .trim()
                .parse::<u16>()
                .with_context(|| format!("invalid speaker in row {}", i + 1))?
                as i64;
            speakers = speakers.max(sid + 1);
            let wav = resolve(wav)?;
            rows.push(Row {
                bytes: fs::metadata(&wav)?.len(),
                wav,
                features: resolve(feat)?,
                coarse: resolve(coarse)?,
                pitch: resolve(fine)?,
                sid,
            });
        }
        ensure!(!rows.is_empty(), "empty training dataset");
        // Manifest order is arbitrary. Stable ordering makes a resumed run
        // reproducible even after the manifest is regenerated.
        rows.sort_by(|a, b| (&a.wav, a.sid).cmp(&(&b.wav, b.sid)));
        Ok(Self { rows, speakers })
    }
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    /// Identify the sorted rows and duration buckets used to shuffle batches.
    pub fn layout(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for row in &self.rows {
            hash.update(row.wav.file_name().unwrap_or_default().as_encoded_bytes());
            hash.update(row.sid.to_le_bytes());
            hash.update(row.bytes.to_le_bytes());
        }
        format!("{:x}", hash.finalize())
    }
    pub fn batches(&self, batch: usize, world: usize, seed: u64) -> Vec<Vec<usize>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut indices: Vec<_> = (0..self.len()).collect();
        indices.shuffle(&mut rng);
        let width = batch * world;
        // Nearby durations share a bucket to avoid spending most of the
        // attention matrix on padding. Shuffle both within and across buckets.
        indices.sort_by_key(|&i| self.rows[i].bytes);
        for bucket in indices.chunks_mut(8 * width) {
            bucket.shuffle(&mut rng);
        }
        let mut batches: Vec<_> = indices
            .chunks(width)
            .map(|ids| {
                let mut b = ids.to_vec();
                while !b.len().is_multiple_of(world) {
                    b.push(ids[b.len() % ids.len()]);
                }
                b
            })
            .collect();
        batches.shuffle(&mut rng);
        batches
    }
}

struct Example {
    spec: Tensor,
    wave: Tensor,
    phone: Tensor,
    pitch: Tensor,
    hz: Tensor,
    sid: i64,
    n: i64,
}
impl Example {
    fn load(row: &Row, h: &Hyper, mel: &Mel, device: Device) -> Result<Self> {
        let audio = Audio::load(&row.wav)?;
        ensure!(
            i64::from(audio.rate) == h.data.sample_rate,
            "{} has the wrong sample rate",
            row.wav.display()
        );
        let load = |path: &Path, kind| -> Result<Tensor> {
            let data =
                Tensor::read_npy(path).with_context(|| format!("reading {}", path.display()))?;
            ensure!(
                data.numel() > 0 && data.isfinite().all().int64_value(&[]) == 1,
                "empty or non-finite {}",
                path.display()
            );
            Ok(data.to_kind(kind))
        };
        let phone = load(&row.features, Kind::Float)?;
        let pitch = load(&row.coarse, Kind::Int64)?.view([-1]);
        let hz = load(&row.pitch, Kind::Float)?.view([-1]);
        ensure!(
            phone.dim() == 2 && phone.size()[1] == h.model.text_enc_hidden_dim,
            "incorrect feature width for {}",
            row.wav.display()
        );
        ensure!(
            pitch.min().int64_value(&[]) >= 0
                && pitch.max().int64_value(&[]) <= 255
                && hz.min().double_value(&[]) >= 0.,
            "invalid pitch data for {}",
            row.wav.display()
        );
        let hop = h.data.hop_length;
        let max_frames = 900
            .min(2 * phone.size()[0])
            .min(pitch.size()[0])
            .min(hz.size()[0])
            .min(audio.samples.len() as i64 / hop);
        ensure!(
            max_frames > 0,
            "empty aligned example {}",
            row.wav.display()
        );
        let end = audio
            .samples
            .len()
            .min((hop * max_frames + h.data.filter_length) as usize);
        let wave = Tensor::from_slice(&audio.samples[..end])
            .view([1, -1])
            .to_device(device);
        let spectrum = mel.magnitude(&wave, false, 1e-6).squeeze_dim(0);
        let n = max_frames.min(spectrum.size()[1]);
        let phone = phone
            .narrow(0, 0, (n + 1) / 2)
            .repeat_interleave_self_int(2, 0, None);
        Ok(Self {
            phone: phone.narrow(0, 0, n).to_device(device),
            pitch: pitch.narrow(0, 0, n).to_device(device),
            hz: hz.narrow(0, 0, n).to_device(device),
            spec: spectrum.narrow(1, 0, n),
            wave: wave.narrow(1, 0, n * hop),
            sid: row.sid,
            n,
        })
    }
}

pub struct Batch {
    pub phone: Tensor,
    pub pitch: Tensor,
    pub hz: Tensor,
    pub spec: Tensor,
    pub wave: Tensor,
    pub lengths: Tensor,
    pub speakers: Tensor,
    pub width: i64,
}

pub struct Loader {
    cache: Option<HashMap<usize, Example>>,
    device: Device,
    pub mel: Mel,
}
impl Loader {
    pub fn new(h: &Hyper, device: Device, cache: bool) -> Self {
        Self {
            cache: cache.then(HashMap::new),
            device,
            mel: h.mel(device),
        }
    }
    pub fn batch(&mut self, dataset: &Dataset, indices: &[usize], h: &Hyper) -> Result<Batch> {
        let mut local = HashMap::new();
        let cache = self.cache.as_mut().unwrap_or(&mut local);
        for &idx in indices {
            if let std::collections::hash_map::Entry::Vacant(slot) = cache.entry(idx) {
                slot.insert(Example::load(
                    &dataset.rows[idx],
                    h,
                    &self.mel,
                    self.device,
                )?);
            }
        }
        let items: Vec<_> = indices.iter().map(|idx| &cache[idx]).collect();
        let hop = h.data.hop_length;
        let width = items
            .iter()
            .map(|x| x.n)
            .max()
            .unwrap()
            .max(h.train.segment_size / hop);
        let stack = |transform: fn(&Example, i64) -> Tensor| {
            Tensor::stack(
                &items
                    .iter()
                    .map(|x| transform(x, width - x.n))
                    .collect::<Vec<_>>(),
                0,
            )
        };
        let vector = |f: fn(&Example) -> i64| {
            Tensor::from_slice(&items.iter().map(|x| f(x)).collect::<Vec<_>>())
                .to_device(self.device)
        };
        Ok(Batch {
            phone: stack(|x, pad| x.phone.constant_pad_nd([0, 0, 0, pad])),
            pitch: stack(|x, pad| x.pitch.constant_pad_nd([0, pad])),
            hz: stack(|x, pad| x.hz.constant_pad_nd([0, pad])),
            spec: stack(|x, pad| x.spec.constant_pad_nd([0, pad])),
            wave: Tensor::stack(
                &items
                    .iter()
                    .map(|x| x.wave.constant_pad_nd([0, (width - x.n) * hop]))
                    .collect::<Vec<_>>(),
                0,
            ),
            lengths: vector(|x| x.n),
            speakers: vector(|x| x.sid),
            width,
        })
    }
}
