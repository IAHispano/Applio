//! Install a local or remote model via a private staging directory.
//! Only known voice assets leave staging. Never extract a ZIP member by name.
use crate::{checkpoint, resources, settings};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use unicode_normalization::UnicodeNormalization;
use url::Url;

const LIMIT: u64 = 8 << 30;
fn source_url(text: &str) -> Result<Url> {
    let mut url = Url::parse(text).context("expected a model URL or a local archive")?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.username().is_empty()
            && url.password().is_none(),
        "expected a public HTTP(S) URL"
    );
    let segments = url
        .path_segments()
        .context("missing model path")?
        .collect::<Vec<_>>();
    match url.host_str() {
        Some("drive.google.com") => {
            let id = url
                .query_pairs()
                .find(|(k, _)| k == "id")
                .map(|(_, v)| v.into_owned())
                .or_else(|| {
                    segments
                        .windows(2)
                        .find(|s| s[0] == "d")
                        .map(|s| s[1].to_owned())
                })
                .context("missing Google Drive file ID")?;
            ensure!(
                !id.is_empty()
                    && id
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')),
                "bad Google Drive ID"
            );
            url = Url::parse(&format!(
                "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
            ))?;
        }
        Some("huggingface.co" | "www.huggingface.co" | "hf.co") => {
            if segments.get(2) == Some(&"tree") {
                ensure!(segments.len() >= 4, "missing Hugging Face revision");
                let repo = format!("{}/{}", segments[0], segments[1]);
                let revision = segments[3];
                let tree = segments[3..].join("/");
                let files: Value = resources::http()
                    .get(format!(
                        "https://huggingface.co/api/models/{repo}/tree/{tree}"
                    ))
                    .call()?
                    .body_mut()
                    .with_config()
                    .limit(4 << 20)
                    .read_json()?;
                let paths: Vec<_> = files
                    .as_array()
                    .context("invalid repository response")?
                    .iter()
                    .filter_map(|f| f["path"].as_str())
                    .collect();
                let file = [".zip", ".pth", ".onnx"]
                    .iter()
                    .find_map(|ext| paths.iter().find(|p| p.to_ascii_lowercase().ends_with(ext)))
                    .context("no voice model in repository")?;
                let mut direct = Url::parse(&format!(
                    "https://huggingface.co/{repo}/resolve/{revision}/"
                ))?;
                direct
                    .path_segments_mut()
                    .unwrap()
                    .pop_if_empty()
                    .extend(file.split('/'));
                url = direct;
            } else if segments.get(2) == Some(&"blob") {
                url.set_path(&url.path().replacen("/blob/", "/resolve/", 1));
            }
        }
        _ => {}
    }
    Ok(url)
}

fn clean(s: &str) -> String {
    s.nfc()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace() || matches!(c, '_' | '-' | '.'))
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("_")
        .trim_matches('.')
        .to_owned()
}

fn extract(src: &Path, stage: &Path) -> Result<Vec<PathBuf>> {
    let mut archive = zip::ZipArchive::new(File::open(src)?)
        .context("expected a voice checkpoint or ZIP archive")?;
    ensure!(archive.len() <= 4096, "archive contains too many files");
    let mut remaining = LIMIT;
    let mut paths = Vec::new();
    for i in 0..archive.len() {
        let mut item = archive.by_index(i)?;
        let name = item.name().replace('\\', "/");
        ensure!(
            item.enclosed_name().is_some()
                && !name.contains(':')
                && !name.starts_with('/')
                && !name.split('/').any(|p| p == "..")
                && !item.is_symlink(),
            "unsafe file path in model archive"
        );
        if item.is_dir()
            || name
                .split('/')
                .any(|s| s == "__MACOSX" || s.starts_with('.'))
        {
            continue;
        }
        let basename = name.rsplit('/').next().context("missing filename")?;
        let Some((stem, ext)) = basename.rsplit_once('.') else {
            continue;
        };
        let ext = ext.to_ascii_lowercase();
        if !matches!(ext.as_str(), "pth" | "index" | "onnx") {
            continue;
        }
        let size = item.size();
        ensure!(
            size > 0 && size <= remaining,
            "archive exceeds 8 GiB or contains an empty asset"
        );
        remaining -= size;
        let stem = clean(stem);
        settings::validate_name(&stem)?;
        let dest = stage.join(format!("{stem}.{ext}"));
        let mut out = File::create_new(&dest).context("duplicate model filename")?;
        let count = std::io::copy(&mut item.by_ref().take(size + 1), &mut out)?;
        ensure!(count == size, "truncated or invalid model file");
        paths.push(dest);
    }
    Ok(paths)
}

/// Keep partial files out of the training dropdown. Publish only after
/// every requested archive can be read by the native checkpoint loader.
pub fn pretrained(generator: Option<&str>, discriminator: Option<&str>) -> Result<Value> {
    ensure!(
        std::env::var_os("APPLIO_OFFLINE").is_none(),
        "downloads disabled in offline mode"
    );
    let parent = settings::models().join("pretraineds");
    let dest = parent.join("custom");
    let _lock = crate::train::lock_directory(&dest)?;
    let stage = tempfile::tempdir_in(&parent)?;
    let mut names = Vec::<String>::new();
    for (role, link) in [("G", generator), ("D", discriminator)] {
        let Some(link) = link else { continue };
        let url = source_url(link.trim())?;
        let filename = url
            .path_segments()
            .and_then(|mut s| s.next_back())
            .unwrap_or_default();
        let filename = percent_encoding::percent_decode_str(filename).decode_utf8()?;
        settings::validate_name(&filename)?;
        let stem = Path::new(filename.as_ref())
            .file_stem()
            .and_then(|s| s.to_str())
            .context("missing filename")?;
        let name = if stem.contains(role) {
            format!("{stem}.pth")
        } else {
            format!("{role}_{stem}.pth")
        };
        ensure!(
            !names.iter().any(|n| n.eq_ignore_ascii_case(&name)),
            "duplicate pretrained filenames"
        );
        let path = stage.path().join(&name);
        resources::fetch(url.as_str(), &path, None)?;
        // Read one file at a time so missing or corrupt tensor data cannot
        // replace a previously working pair, even when the metadata is valid.
        checkpoint::load(&path, tch::Device::Cpu)
            .with_context(|| format!("invalid {role} checkpoint"))?;
        names.push(name);
    }
    ensure!(
        !names.is_empty(),
        "provide a generator or discriminator URL"
    );
    let files = names.iter().map(String::as_str).collect::<Vec<_>>();
    crate::train::publish(&dest, stage.path(), &[], &files)?;
    Ok(json!({"path":dest,"files":names}))
}

pub fn install(link: &str, name: Option<&str>, sha256: Option<&str>) -> Result<Value> {
    let root = settings::logs()?;
    fs::create_dir_all(&root)?;
    let temp = tempfile::tempdir_in(&root)?;
    let stage = temp.path().join("assets");
    fs::create_dir(&stage)?;
    let local = Path::new(link);
    let (src, filename) = if local.is_file() {
        ensure!(local.metadata()?.len() <= LIMIT, "model exceeds 8 GiB");
        if let Some(expected) = sha256 {
            ensure!(
                resources::sha256(local)? == expected,
                "model checksum mismatch"
            );
        }
        (
            local.to_owned(),
            local
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string(),
        )
    } else {
        ensure!(
            std::env::var_os("APPLIO_OFFLINE").is_none(),
            "downloads disabled in offline mode"
        );
        let url = source_url(link)?;
        let filename = percent_encoding::percent_decode_str(
            url.path_segments()
                .and_then(|mut s| s.next_back())
                .unwrap_or(""),
        )
        .decode_utf8_lossy()
        .into_owned();
        let file = temp.path().join("download");
        resources::fetch(url.as_str(), &file, sha256)?;
        (file, filename)
    };
    let stem = Path::new(&filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("voice");
    let ext = Path::new(&filename)
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let direct = match ext.as_str() {
        "onnx" => Some("onnx"),
        "pth" => Some("pth"),
        "zip" => None,
        _ if checkpoint::metadata(&src).is_ok() => Some("pth"),
        _ => None,
    };
    let files = if let Some(ext) = direct {
        let path = stage.join(format!("voice.{ext}"));
        fs::copy(&src, &path)?;
        vec![path]
    } else {
        extract(&src, &stage)?
    };
    let voice = files
        .iter()
        .find(|p| p.extension().is_some_and(|s| s != "index"))
        .context("no .pth or .onnx voice found")?;
    let base = if ext.is_empty() {
        voice.file_stem().and_then(|s| s.to_str()).unwrap_or(stem)
    } else {
        stem
    };
    let default_name = clean(base);
    let name = name.unwrap_or(&default_name);
    let dest = settings::experiment(name)?;
    ensure!(
        !dest.try_exists()?,
        "{} already exists. Choose a different --model-name",
        dest.display()
    );
    let mut result = Vec::new();
    for file in &files {
        let ext = file.extension().unwrap();
        if ext == "pth" {
            let meta = checkpoint::metadata(file).context("invalid PyTorch voice")?;
            ensure!(
                meta["config"].is_array(),
                "missing RVC config in {}",
                file.display()
            );
        }
        let unique = files.iter().filter(|p| p.extension() == Some(ext)).count() == 1;
        let filename = if unique {
            let filename = format!("{name}.{}", ext.to_string_lossy());
            fs::rename(file, stage.join(&filename))?;
            filename
        } else {
            file.file_name().unwrap().to_string_lossy().to_string()
        };
        result.push(dest.join(filename));
    }
    // Reserve the target directory exclusively. No pre-existing project can
    // be replaced, even if a concurrent install used the same name.
    fs::create_dir(&dest)?;
    let mut moved = Vec::new();
    for path in &result {
        if let Err(e) = fs::rename(stage.join(path.file_name().unwrap()), path) {
            for file in moved {
                let _ = fs::remove_file(file);
            }
            let _ = fs::remove_dir(&dest);
            bail!("could not install model: {e}")
        }
        moved.push(path);
    }
    Ok(json!({"path":dest,"files":result}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn normalize_links() -> Result<()> {
        assert_eq!(
            source_url("https://huggingface.co/person/voice/blob/main/a%20b.zip")?.as_str(),
            "https://huggingface.co/person/voice/resolve/main/a%20b.zip"
        );
        assert!(source_url("file:///etc/hosts").is_err());
        assert_eq!(clean("  Día de /voz!"), "Día_de_voz");
        Ok(())
    }
    #[test]
    fn rejects_dangerous_members_before_install() -> Result<()> {
        for name in [
            "../bad.pth",
            "C:\\temp\\bad.pth",
            "sub/../../bad.index",
            "/absolute",
        ] {
            let dir = tempfile::tempdir()?;
            let src = dir.path().join("voice.zip");
            let mut writer = zip::ZipWriter::new(File::create(&src)?);
            writer.start_file(name, zip::write::SimpleFileOptions::default())?;
            writer.write_all(b"bad")?;
            writer.finish()?;
            assert!(extract(&src, dir.path()).is_err());
        }
        Ok(())
    }
}
