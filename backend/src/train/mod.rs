//! Dataset preparation, adversarial training, and export.
mod persist;
mod reference;
pub use persist::ExportModel;
pub use reference::Reference;
mod trainer;
pub use trainer::Train;
mod extract;
mod preprocess;
pub use extract::{Extract, filelist};
pub use preprocess::Preprocess;

use crate::{runtime, settings};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tch::Device;

fn devices(gpu: Option<&str>, default: &str) -> Result<Vec<Device>> {
    let ids = gpu.unwrap_or(default).trim();
    if matches!(ids, "" | "-") {
        return Ok(vec![Device::Cpu]);
    }
    let mut list = Vec::new();
    for id in ids.split(['-', ',']) {
        ensure!(!id.is_empty(), "invalid device list {ids:?}");
        let d = runtime::device(id)?;
        ensure!(!list.contains(&d), "duplicate device {d:?}");
        list.push(d);
    }
    ensure!(
        list.len() == 1 || list.iter().all(|d| d.is_cuda()),
        "multiple devices must all be CUDA devices"
    );
    Ok(list)
}

fn lock(dir: &Path) -> Result<fs::File> {
    ensure!(
        !["mute", "mute_spin", "mute_spin-v2", "reference"]
            .iter()
            .any(|&name| dir
                .file_name()
                .is_some_and(|s| s.eq_ignore_ascii_case(name))),
        "reserved experiment name"
    );
    lock_directory(dir)
}

pub(crate) fn lock_directory(dir: &Path) -> Result<fs::File> {
    fs::create_dir_all(dir)?;
    let handle = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".applio.lock"))?;
    handle
        .try_lock()
        .with_context(|| format!("another job is using {}", dir.display()))?;
    Ok(handle)
}

fn template(sr: u32) -> Result<Value> {
    let text = match sr {
        24000 => include_str!("../../configs/24000.json"),
        32000 => include_str!("../../configs/32000.json"),
        40000 => include_str!("../../configs/40000.json"),
        44100 | 48000 => include_str!("../../configs/48000.json"),
        _ => bail!("unsupported training sample rate {sr}"),
    };
    let mut cfg: Value = serde_json::from_str(text)?;
    if sr == 44100 {
        cfg["data"]["sample_rate"] = json!(sr);
        cfg["data"]["hop_length"] = json!(441);
        cfg["train"]["segment_size"] = json!(441 * 36);
        cfg["model"]["upsample_rates"] = json!([7, 7, 3, 3]);
        cfg["model"]["upsample_kernel_sizes"] = json!([14, 14, 6, 6]);
    }
    Ok(cfg)
}

const FEATURES: [&str; 3] = ["extracted", "f0", "f0_voiced"];

/// Publish an experiment stage only after all workers have succeeded. Roll
/// back earlier moves on an I/O failure. Keep any unrelated user files.
pub(crate) fn publish(dir: &Path, stage: &Path, folders: &[&str], files: &[&str]) -> Result<()> {
    let backup = tempfile::tempdir_in(dir)?;
    let mut moves: Vec<(PathBuf, PathBuf)> = Vec::new();
    for &folder in folders {
        let target = dir.join(folder);
        ensure!(
            !target.is_symlink(),
            "refusing to replace symlink {}",
            target.display()
        );
        fs::create_dir_all(&target)?;
        fs::create_dir_all(backup.path().join(folder))?;
        let source = stage.join(folder);
        let suffix = match folder {
            "sliced_audios" => ".wav",
            "extracted" => ".npy",
            _ => ".wav.npy",
        };
        for entry in fs::read_dir(&target)? {
            let e = entry?;
            let name = e.file_name();
            if e.file_type()?.is_file()
                && (source.join(&name).is_file()
                    || name
                        .to_str()
                        .and_then(|s| s.strip_suffix(suffix))
                        .is_some_and(|s| {
                            s.split('_').count() == 3
                                && s.split('_').all(|f| f.parse::<usize>().is_ok())
                        }))
            {
                moves.push((e.path(), backup.path().join(folder).join(name)));
            }
        }
        if source.is_dir() {
            for entry in fs::read_dir(source)? {
                let e = entry?;
                moves.push((e.path(), target.join(e.file_name())));
            }
        }
    }
    for &file in files {
        let dest = dir.join(file);
        if let Some(subdir) = Path::new(file)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
        {
            let target = dir.join(subdir);
            ensure!(
                !target.is_symlink(),
                "refusing to write through {}",
                target.display()
            );
            fs::create_dir_all(&target)?;
            fs::create_dir_all(backup.path().join(subdir))?;
        }
        if dest.is_file() {
            moves.push((dest.clone(), backup.path().join(file)));
        }
        if stage.join(file).is_file() {
            moves.push((stage.join(file), dest));
        }
    }
    for (i, (from, to)) in moves.iter().enumerate() {
        let result = if to.try_exists().unwrap_or(true) {
            Err(std::io::Error::other("target exists"))
        } else {
            fs::rename(from, to)
        };
        if let Err(e) = result {
            let mut failed = false;
            for (prev, next) in moves[..i].iter().rev() {
                if fs::rename(next, prev).is_err() {
                    failed = true;
                }
            }
            if failed {
                eprintln!(
                    "Recover the previous files from {}",
                    backup.keep().display()
                );
            }
            return Err(e).with_context(|| format!("publishing {}", to.display()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rollback_on_failure() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let stage = tempfile::tempdir_in(dir.path())?;
        fs::write(dir.path().join("a"), b"before")?;
        fs::write(stage.path().join("a"), b"new")?;
        fs::create_dir(dir.path().join("b"))?;
        fs::write(stage.path().join("b"), b"other")?;
        assert!(publish(dir.path(), stage.path(), &[], &["a", "b"]).is_err());
        assert_eq!(fs::read(dir.path().join("a"))?, b"before");
        Ok(())
    }
}

mod data;
mod events;
mod network;
mod optim;
