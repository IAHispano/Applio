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

pub fn list(model: Option<&Path>) -> Result<Value> {
    let dir = settings::logs()?;
    let root = settings::root();
    let mut files = HashMap::<PathBuf, (u8, PathBuf, bool)>::new();
    if dir.is_dir() {
        for entry in WalkDir::new(dir)
            .follow_links(true)
            .into_iter()
            .filter_entry(|e| {
                let s = e.file_name().to_string_lossy().to_lowercase();
                s != ".onnx-cache" && !s.starts_with(".onnx-export-")
            })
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
