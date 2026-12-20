use super::*;
use crate::audio::{self, Audio, Quality, Resampler};
use clap::{Args, ValueEnum};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::OnceLock;
use walkdir::WalkDir;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Cut {
    Skip,
    Simple,
    Automatic,
}
#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
pub enum Normalize {
    None,
    Pre,
    Post,
}

#[derive(Args, Debug)]
pub struct Preprocess {
    #[arg(long)]
    pub model_name: String,
    #[arg(long)]
    pub dataset_path: PathBuf,
    #[arg(long)]
    pub sample_rate: u32,
    #[arg(long,value_parser=clap::value_parser!(u32).range(1..=256))]
    pub cpu_cores: Option<u32>,
    #[arg(long, default_value = "automatic", ignore_case = true)]
    pub cut_preprocess: Cut,
    /// Apply a 48 Hz high-pass filter.
    #[arg(long)]
    pub process_effects: bool,
    #[arg(long, default_value_t = 3.)]
    pub chunk_len: f64,
    #[arg(long, default_value_t = 0.3)]
    pub overlap_len: f64,
    #[arg(long, default_value = "none", ignore_case = true)]
    pub normalization_mode: Normalize,
}

/// Locate low-energy cuts while keeping up to 500 ms of each silence.
fn slice(audio: &[f32], sr: u32) -> Vec<Range<usize>> {
    let hop = (sr as f64 * 0.015).round_ties_even() as usize;
    let frames = |s: f64| (sr as f64 * s / hop as f64).round_ties_even() as usize;
    let (interval, length, keep) = (frames(0.4), frames(1.5), frames(0.5));
    let rms = audio::rms_frames(audio, 4 * hop, hop);
    let minimum = |l: usize, r: usize| {
        (l..=r.min(rms.len() - 1))
            .min_by(|&a, &b| rms[a].total_cmp(&rms[b]))
            .unwrap()
    };
    let mut silence = None;
    let mut start = 0;
    let mut cuts = Vec::new();
    let threshold = 10f32.powf(-42. / 20.);
    for (end, &energy) in rms.iter().enumerate() {
        if energy < threshold {
            silence.get_or_insert(end);
            continue;
        }
        let Some(left) = silence.take() else { continue };
        if !(left == 0 && end > keep || end - left >= interval && end - start >= length) {
            continue;
        }
        let (a, b) = if end - left <= keep {
            let p = minimum(left, end);
            (p, p)
        } else {
            let a = minimum(left, left + keep);
            let b = minimum(end - keep, end);
            if end - left <= 2 * keep && left > 0 {
                let p = minimum(end - keep, left + keep);
                (a.min(p), b.max(p))
            } else {
                (a, b)
            }
        };
        if left > 0 && a > start {
            cuts.push(start * hop..a * hop);
        }
        start = b;
    }
    let stop = match silence {
        Some(i) if rms.len() - i >= interval => minimum(i, i + keep) * hop,
        _ => audio.len(),
    };
    if start * hop < stop {
        cuts.push(start * hop..stop);
    }
    cuts
}

fn normalize(x: &mut [f32]) -> bool {
    let peak = audio::peak(x);
    if peak <= 1e-8 || peak > 2.5 {
        return false;
    }
    x.iter_mut()
        .for_each(|s| *s = *s / peak * 0.675 + *s * 0.25);
    true
}

impl Preprocess {
    fn segments(&self, x: &[f32]) -> Vec<Range<usize>> {
        let rate = self.sample_rate as usize;
        match self.cut_preprocess {
            Cut::Skip => std::iter::once(0..x.len()).collect(),
            Cut::Simple => {
                let len = (self.chunk_len * rate as f64) as usize;
                let step = len - (self.overlap_len * rate as f64) as usize;
                (0..x.len())
                    .step_by(step)
                    .take_while(|i| i + len <= x.len())
                    .map(|i| i..i + len)
                    .collect()
            }
            Cut::Automatic => {
                let mut out = Vec::new();
                for range in slice(x, self.sample_rate) {
                    let mut pos = range.start;
                    while range.end - pos > 33 * rate / 10 {
                        out.push(pos..pos + 3 * rate);
                        pos += 27 * rate / 10;
                    }
                    out.push(pos..range.end);
                }
                out
            }
        }
    }
    fn process(
        &self,
        path: &Path,
        idx: usize,
        sid: u16,
        dest: &Path,
        shared: &OnceLock<(u32, Resampler)>,
    ) -> Result<(usize, usize)> {
        let audio = Audio::load(path)?;
        let sr = self.sample_rate;
        let mut x = if audio.rate == sr {
            audio.samples
        } else {
            // The polyphase table is immutable. Share it across the pool for
            // the first rate, without retaining unbounded tables for mixed sets.
            let build = || Resampler::new(audio.rate, sr, Quality::Training);
            let (rate, resampler) = shared.get_or_init(|| (audio.rate, build()));
            if *rate == audio.rate {
                resampler.process(&audio.samples)
            } else {
                build().process(&audio.samples)
            }
        };
        if self.process_effects {
            audio::high_pass(&mut x, sr);
        }
        if self.normalization_mode == Normalize::Pre && !normalize(&mut x) {
            return Ok((x.len(), 0));
        }
        let mut count = 0;
        for (i, part) in self.segments(&x).into_iter().enumerate() {
            let mut part = x[part].to_vec();
            if part.len() < (sr / 20) as usize
                || (self.normalization_mode == Normalize::Post && !normalize(&mut part))
            {
                continue;
            }
            audio::write_wav(&dest.join(format!("{sid}_{idx}_{i}.wav")), &part, sr, true)?;
            count += 1;
        }
        Ok((x.len(), count))
    }
    pub fn run(&self) -> Result<Value> {
        template(self.sample_rate)?;
        ensure!(
            (0.05..=3600.).contains(&self.chunk_len)
                && self.overlap_len >= 0.
                && self.chunk_len - self.overlap_len >= 1. / self.sample_rate as f64,
            "require 0 <= overlap < chunk length"
        );
        let dir = settings::experiment(&self.model_name)?;
        let _lock = lock(&dir)?;
        let root = fs::canonicalize(&self.dataset_path)
            .with_context(|| format!("opening dataset {}", self.dataset_path.display()))?;
        ensure!(root.is_dir(), "the dataset must be a directory");
        let experiment = fs::canonicalize(&dir)?;
        ensure!(
            !experiment.starts_with(&root),
            "the experiment directory cannot be inside the dataset"
        );
        ensure!(
            !root.starts_with(experiment.join("sliced_audios")),
            "the dataset cannot be inside the generated sliced_audios directory"
        );
        let mut sources = Vec::new();
        for entry in WalkDir::new(&root).sort_by_file_name() {
            let file = entry?;
            let path = file.path();
            if !file.file_type().is_file() || !audio::supported(path) {
                continue;
            }
            let parent = path.parent().unwrap();
            let sid = if parent == root {
                0
            } else if let Some(s) = parent
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.parse::<u16>().ok())
            {
                s
            } else {
                eprintln!(
                    "Skipping {} (speaker folder must be a number)",
                    path.display()
                );
                continue;
            };
            sources.push((path.to_owned(), sid));
        }
        ensure!(!sources.is_empty(), "no audio files in {}", root.display());
        let stage = tempfile::tempdir_in(&dir)?;
        let dest = stage.path().join("sliced_audios");
        fs::create_dir(&dest)?;
        let threads = self.cpu_cores.map_or_else(
            || std::thread::available_parallelism().map_or(1, usize::from),
            |n| n as usize,
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.min(sources.len()))
            .build()?;
        eprintln!(
            "Preprocessing {} recordings with {} workers",
            sources.len(),
            pool.current_num_threads()
        );
        let progress = crate::progress::Progress::new("Preprocessing", sources.len());
        let shared = OnceLock::new();
        let (samples, slices) = pool.install(|| {
            sources
                .par_iter()
                .enumerate()
                .map(|(i, (path, sid))| {
                    self.process(path, i, *sid, &dest, &shared)
                        .inspect(|_| progress.inc())
                        .with_context(|| format!("preprocessing {}", path.display()))
                })
                .try_reduce(|| (0, 0), |(x, a), (y, b)| Ok((x + y, a + b)))
        })?;
        ensure!(
            slices > 0,
            "no usable segments found, check clipping, silence and chunk length"
        );
        let mut info = settings::read_object(&dir.join("model_info.json"))?;
        let seconds = samples as f64 / self.sample_rate as f64;
        let s = seconds as usize;
        let duration = format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60);
        info["total_seconds"] = json!(seconds);
        info["total_dataset_duration"] = json!(duration);
        info["sample_rate"] = json!(self.sample_rate);
        settings::write_json(&stage.path().join("model_info.json"), &info)?;
        publish(
            &dir,
            stage.path(),
            &["sliced_audios", "extracted", "f0", "f0_voiced"],
            &["model_info.json", "filelist.txt"],
        )?;
        Ok(
            json!({"path":dir,"files":sources.len(),"segments":slices,"duration":duration,"seconds":seconds}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn silences() {
        let x = vec![0.; 40000];
        assert!(slice(&x, 40000).is_empty());
        let mut x = vec![0.; 40000 * 6];
        x[0..80000].fill(0.2);
        x[160000..].fill(0.2);
        let p = slice(&x, 40000);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0], 0..81600);
        assert_eq!(p[1], 139200..240000);
    }
    #[test]
    fn pre_normalization() {
        let mut x = [0.1, -0.5];
        assert!(normalize(&mut x));
        assert!((x[1] + 0.8).abs() < 1e-6);
        assert!(!normalize(&mut [0.; 100]));
    }
}
