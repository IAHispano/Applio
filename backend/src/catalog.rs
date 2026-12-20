//! Discovery shared by Gradio and the CLI, including legacy model/ and index/ aliases.
use crate::settings;
use anyhow::Result;
use regex::Regex;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::LazyLock,
};
use walkdir::WalkDir;

static MODEL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:model.{0,4}|mdls?|weight.{0,4}|zips?)$").unwrap());
static INDEX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:ind.{0,4}|idxs?)$").unwrap());
static SUFFIX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[_\-.+][esvV]\d.*$").unwrap());

fn alias(part: &str) -> Option<bool> {
    if MODEL.is_match(part) {
        Some(true)
    } else if INDEX.is_match(part) {
        Some(false)
    } else {
        None
    }
}
fn folder(path: &Path) -> String {
    path.parent()
        .unwrap_or(Path::new(""))
        .to_string_lossy()
        .replace('\\', "/")
        .to_lowercase()
}
fn paired(a: &str, b: &str) -> bool {
    fn suffix(path: &str) -> Option<(bool, &str)> {
        let mut rest = path;
        while !rest.is_empty() {
            let (part, tail) = rest.split_once('/').unwrap_or((rest, ""));
            if let Some(model) = alias(part) {
                return Some((model, tail));
            }
            rest = tail;
        }
        None
    }
    a == b || matches!((suffix(a),suffix(b)),(Some((m,x)),Some((n,y))) if m!=n && x==y)
}
fn stem(p: &Path) -> &str {
    p.file_stem().and_then(|s| s.to_str()).unwrap_or_default()
}
fn best<'a>(model: &Path, indices: &'a [PathBuf]) -> Option<&'a PathBuf> {
    let dir = folder(model);
    let name = stem(model);
    let common = SUFFIX.replace(name, "");
    let prefix = name.split_once(['_', '-', '.', '+']).map(|p| p.0);
    let mut ranked = [None; 6];
    let mut local = None;
    let mut count = 0;
    for index in indices {
        let nearby = paired(&dir, &folder(index));
        if nearby {
            count += 1;
            local = Some(index);
        }
        let base = stem(index);
        let rank = if base == name {
            0
        } else if base.contains(common.as_ref()) {
            1
        } else if prefix.is_some_and(|p| base.starts_with(p)) {
            2
        } else {
            continue;
        };
        ranked[rank + if nearby { 0 } else { 3 }].get_or_insert(index);
    }
    if count == 1 {
        local
    } else {
        ranked.into_iter().flatten().next()
    }
}

fn voice_key(path: &Path) -> (String, u64) {
    static EPOCH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(.+?)_([0-9]+)e_").unwrap());
    EPOCH
        .captures(stem(path))
        .map(|c| (c[1].to_owned(), c[2].parse().unwrap_or(u64::MAX)))
        .unwrap_or_default()
}

fn visible(entry: &walkdir::DirEntry) -> bool {
    let name = entry.file_name().to_string_lossy();
    !name.starts_with(".tmp") && name != ".onnx-cache" && !name.starts_with(".onnx-export-")
}

pub(crate) fn training_files(exports_only: bool) -> Result<Value> {
    use std::collections::BTreeSet;
    let root = settings::root();
    let logs = settings::logs()?;
    let mut models = BTreeSet::new();
    let mut voices = BTreeSet::new();
    let mut indices = BTreeSet::new();
    for entry in WalkDir::new(logs)
        .into_iter()
        .filter_entry(visible)
        .flatten()
    {
        let name = entry.file_name().to_string_lossy();
        if entry.depth() == 1
            && entry.file_type().is_dir()
            && !["zips", "mute", "reference"]
                .iter()
                .any(|key| name.contains(key))
        {
            models.insert(name.into_owned());
        } else if entry.file_type().is_file() {
            let path = entry.path().strip_prefix(&root).unwrap_or(entry.path());
            if name.ends_with(".pth") {
                voices.insert(path.to_owned());
            } else if name.ends_with(".index") && !name.contains("trained") {
                indices.insert(path.to_owned());
            }
        }
    }
    if exports_only {
        return Ok(json!({"models":models,"pth":voices,"index":indices}));
    }
    let mut datasets = BTreeSet::new();
    for entry in WalkDir::new(root.join("assets/datasets"))
        .into_iter()
        .flatten()
    {
        if entry.file_type().is_file()
            && crate::audio::supported(entry.path())
            && let Some(parent) = entry.path().parent()
        {
            datasets.insert(parent.strip_prefix(&root).unwrap_or(parent).to_owned());
        }
    }
    Ok(json!({"models":models,"datasets":datasets,"pth":voices,"index":indices}))
}

pub(crate) fn custom_models() -> Value {
    let root = settings::root();
    let models = settings::models();
    let mut generators = Vec::new();
    let mut discriminators = Vec::new();
    for file in WalkDir::new(models.join("pretraineds/custom"))
        .into_iter()
        .filter_entry(visible)
        .flatten()
    {
        if !file.file_type().is_file()
            || !file
                .path()
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("pth"))
        {
            continue;
        }
        let name = file.file_name().to_string_lossy();
        if name.contains('G') {
            generators.push(file.path().to_owned());
        }
        if name.contains('D') {
            discriminators.push(file.path().to_owned());
        }
    }
    let mut embedders = WalkDir::new(models.join("embedders/embedders_custom"))
        .min_depth(1)
        .into_iter()
        .filter_entry(visible)
        .flatten()
        .filter(|e| e.file_type().is_dir())
        .map(|e| e.path().strip_prefix(&root).unwrap_or(e.path()).to_owned())
        .collect::<Vec<_>>();
    generators.sort();
    discriminators.sort();
    embedders.sort();
    json!({"G":generators,"D":discriminators,"embedders":embedders})
}

pub(crate) fn audio_files() -> Value {
    let root = settings::root();
    let mut files = WalkDir::new(root.join("assets/audios"))
        .max_depth(1)
        .into_iter()
        .flatten()
        .filter(|e| {
            e.file_type().is_file()
                && crate::audio::supported(e.path())
                && !e.file_name().to_string_lossy().contains("_output")
        })
        .map(|e| e.path().strip_prefix(&root).unwrap_or(e.path()).to_owned())
        .collect::<Vec<_>>();
    files.sort();
    json!({"files":files})
}

pub(crate) fn preset(folder: &str, name: Option<&Path>, values: Option<&Value>) -> Result<Value> {
    use anyhow::ensure;
    ensure!(
        matches!(folder, "presets" | "formant_shift"),
        "unknown preset folder"
    );
    let dir = settings::root().join("assets").join(folder);
    ensure!(!dir.is_symlink(), "invalid preset directory");
    if let Some(name) = name {
        let name = name.to_string_lossy();
        settings::validate_name(&name)?;
        let path = dir.join(format!("{name}.json"));
        ensure!(!path.is_symlink(), "invalid preset path");
        if let Some(data) = values {
            ensure!(folder == "presets" && data.is_object(), "invalid preset");
            settings::write_json(&path, data)?;
            return Ok(json!({}));
        }
        let data = settings::read_json(&path)?;
        ensure!(data.is_object(), "invalid preset contents");
        return Ok(json!({"values":data}));
    }
    ensure!(values.is_none(), "missing preset name");
    let mut names = WalkDir::new(dir)
        .max_depth(1)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file() && e.path().extension().is_some_and(|s| s == "json"))
        .map(|e| stem(e.path()).to_owned())
        .collect::<Vec<_>>();
    names.sort();
    Ok(json!({"names":names}))
}

pub fn list(model: Option<&Path>) -> Result<Value> {
    let dir = settings::logs()?;
    let root = settings::root();
    let mut files = HashMap::<PathBuf, (u8, PathBuf, bool)>::new();
    if dir.is_dir() {
        for entry in WalkDir::new(dir)
            .follow_links(true)
            .into_iter()
            .filter_entry(visible)
            .flatten()
            .filter(|e| e.file_type().is_file())
        {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy();
            let voice = match p.extension().and_then(|s| s.to_str()) {
                Some("pth" | "onnx") if !name.starts_with("G_") && !name.starts_with("D_") => true,
                Some("index") if !name.contains("trained") => false,
                _ => continue,
            };
            let relative = p.strip_prefix(&root).unwrap_or(p);
            let score = folder(relative)
                .split('/')
                .filter_map(alias)
                .map(|a| if a == voice { 2 } else { 1 })
                .max()
                .unwrap_or(0);
            let key = p.canonicalize().unwrap_or_else(|_| p.to_owned());
            if files
                .get(&key)
                .is_none_or(|(s, path, _)| score > *s || (score == *s && relative < path.as_path()))
            {
                files.insert(key, (score, relative.to_owned(), voice));
            }
        }
    }
    let (mut voices, mut indices) = (Vec::new(), Vec::new());
    for (_, path, voice) in files.into_values() {
        if voice {
            voices.push(path)
        } else {
            indices.push(path)
        }
    }
    voices.sort();
    voices.sort_by_cached_key(|p| voice_key(p));
    indices.sort();
    let matched = model.and_then(|m| best(m.strip_prefix(&root).unwrap_or(m), &indices));
    Ok(json!({"model":voices,"index":indices,"matched":matched}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_folders_and_priorities() {
        let model = Path::new("logs/modelos/日/abc_v2.pth");
        let choices = [
            "logs/other/abc_v2.index",
            "logs/index/日/xyz.index",
            "logs/index/日/abc.index",
        ]
        .map(PathBuf::from);
        assert_eq!(best(model, &choices[..2]), Some(&choices[1]));
        assert_eq!(best(model, &choices), Some(&choices[2]));
        assert!(!paired("logs/models/a", "logs/index/b"));
    }
}
