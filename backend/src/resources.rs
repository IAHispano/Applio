//! Model assets, optional downloads and checkpoint selection.
use crate::{model::Vocoder, settings};
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const BASE: &str = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources";
/// A missing optional catalog should not prevent offline startup.
pub(crate) fn pretrained_catalog() -> serde_json::Value {
    let path = settings::models().join("pretraineds/custom/pretrains.json");
    let mut data = settings::read_json(&path).unwrap_or_default();
    if !data.is_object() && std::env::var_os("APPLIO_OFFLINE").is_none() {
        let get = || -> Result<serde_json::Value> {
            let mut response = http()
                .get("https://huggingface.co/IAHispano/Applio/raw/main/pretrains.json")
                .config()
                .timeout_global(Some(Duration::from_secs(8)))
                .build()
                .call()?;
            Ok(response
                .body_mut()
                .with_config()
                .limit(2 << 20)
                .read_json()?)
        };
        match get() {
            Ok(value) if value.is_object() => {
                data = value;
                if let Err(e) = settings::write_json(&path, &data) {
                    eprintln!("Cannot cache pretrained catalog: {e}");
                }
            }
            Err(e) => eprintln!("Pretrained catalog unavailable: {e}"),
            _ => (),
        }
    }
    if let Some(map) = data.as_object_mut() {
        map.retain(|_, rates| rates.as_object().is_some_and(|m| !m.is_empty()));
    } else {
        data = json!({})
    }
    json!({"catalog":data})
}

pub fn sha256(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}
pub fn http() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_body(Some(Duration::from_secs(120)))
        .user_agent("Applio/3.7")
        .build()
        .into()
}
fn transfer(agent: &ureq::Agent, url: &str, path: &Path, checksum: Option<&str>) -> Result<()> {
    let part = path.with_added_extension("part");
    let info = part.with_added_extension("json");
    let prev = settings::read_object(&info).unwrap_or_default();
    let token = prev["validator"].as_str().unwrap_or_default();
    let mut offset = if !token.is_empty()
        && prev["url_hash"] == format!("{:x}", Sha256::digest(url.as_bytes()))
    {
        part.metadata().map_or(0, |m| m.len())
    } else {
        0
    };
    let mut req = agent.get(url).header("Accept-Encoding", "identity");
    if offset > 0 {
        req = req
            .header("Range", format!("bytes={offset}-"))
            .header("If-Range", token);
    }
    let mut response = match req.call() {
        Err(ureq::Error::StatusCode(416)) => {
            let _ = std::fs::remove_file(info);
            bail!("server rejected partial download")
        }
        x => x?,
    };
    let get = |k: &str| {
        response
            .headers()
            .get(k)
            .and_then(|h| h.to_str().ok())
            .unwrap_or_default()
            .to_owned()
    };
    ensure!(
        matches!(get("content-encoding").as_str(), "" | "identity"),
        "unexpected compressed model transfer"
    );
    ensure!(
        !get("content-type").starts_with("text/html"),
        "server returned HTML instead of a file"
    );
    let etag = get("etag");
    let validator = if etag.is_empty() || etag.starts_with("W/") {
        get("last-modified")
    } else {
        etag
    };
    let len = get("content-length").parse::<u64>().unwrap_or(0);
    let total = if response.status().as_u16() == 206 {
        let range = get("content-range");
        let expected = format!("bytes {offset}-");
        if !range.starts_with(&expected) || offset == 0 || validator != token {
            let _ = std::fs::remove_file(info);
            bail!("invalid resume validator")
        }
        range
            .split_once('/')
            .context("missing total size")?
            .1
            .parse()?
    } else {
        offset = 0;
        len
    };
    ensure!(total <= 8 << 30, "file exceeds 8 GiB");
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(offset == 0)
        .append(offset > 0)
        .open(&part)?;
    settings::write_json(
        &info,
        &json!({"url_hash":format!("{:x}",Sha256::digest(url.as_bytes())),"validator":validator}),
    )?;
    let mut reader = response.body_mut().as_reader();
    let mut bytes = [0u8; 65536];
    let mut received = offset;
    let progress = (total > offset).then(|| crate::progress::Progress::download(total, offset));
    loop {
        let n = reader.read(&mut bytes)?;
        if n == 0 {
            break;
        }
        received += n as u64;
        ensure!(received <= 8 << 30, "file exceeds 8 GiB");
        out.write_all(&bytes[..n])?;
        if let Some(p) = &progress {
            p.advance(n as u64, format_args!(""));
        }
    }
    ensure!(
        received > 0 && (len == 0 || received - offset == len) && (total == 0 || received == total),
        "incomplete transfer"
    );
    out.sync_all()?;
    drop(out);
    if let Some(expected) = checksum
        && sha256(&part)? != expected
    {
        let _ = std::fs::remove_file(info);
        bail!("checksum mismatch for {}", path.display());
    }
    std::fs::rename(part, path)?;
    let _ = std::fs::remove_file(info);
    Ok(())
}

pub fn fetch(url: &str, dest: &Path, hash: Option<&str>) -> Result<()> {
    let present = || {
        dest.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
            && hash.is_none_or(|s| sha256(dest).is_ok_and(|actual| actual == s))
    };
    if present() {
        return Ok(());
    }
    ensure!(
        std::env::var_os("APPLIO_OFFLINE").is_none(),
        "missing asset in offline mode: {}",
        dest.display()
    );
    settings::parent(dest)?;
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dest.with_added_extension("lock"))?;
    lock.lock()?;
    if present() {
        return Ok(());
    }
    eprintln!("Downloading {}", dest.display());
    let agent = http();
    for attempt in 0..4 {
        match transfer(&agent, url, dest, hash) {
            Ok(()) => return Ok(()),
            Err(e) if attempt < 3 => {
                if matches!(
                    e.downcast_ref::<ureq::Error>(),
                    Some(ureq::Error::StatusCode(400 | 401 | 403 | 404))
                ) {
                    return Err(e);
                }
                eprintln!("Retrying {} ({e})", dest.display());
                std::thread::sleep(Duration::from_millis(250 << attempt));
            }
            Err(e) => return Err(e).with_context(|| format!("downloading {}", dest.display())),
        }
    }
    unreachable!()
}

pub fn embedder(name: &str, custom: Option<&Path>) -> Result<PathBuf> {
    let folder = match name {
        "custom" => {
            return Ok(custom
                .context("custom embedder directory required")?
                .to_owned());
        }
        "contentvec" | "spin" | "spin-v2" => name.to_string(),
        "chinese-hubert-base" | "japanese-hubert-base" | "korean-hubert-base" => {
            name.replace('-', "_")
        }
        _ => bail!("unknown embedder {name}"),
    };
    let dir = settings::models().join("embedders").join(&folder);
    for f in ["config.json", "pytorch_model.bin"] {
        if f == "pytorch_model.bin" && dir.join("model.safetensors").exists() {
            continue;
        }
        fetch(
            &format!("{BASE}/embedders/{folder}/{f}"),
            &dir.join(f),
            None,
        )?;
    }
    Ok(dir)
}
/// CREPE's published PyTorch state dictionaries, read directly by Rust.
pub fn crepe(dir: &Path, tiny: bool) -> Result<PathBuf> {
    let (name, digest) = if tiny {
        (
            "tiny.pth",
            "d4993eea36ed1a0ad9ac549c740dae5265b049ce72004f00c2f59e01c0be8432",
        )
    } else {
        (
            "full.pth",
            "133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986",
        )
    };
    let path = dir.join(name);
    if !path.is_file() {
        fetch(
            &format!(
                "https://raw.githubusercontent.com/maxrmorrison/torchcrepe/19e2ec3d494c0797a5ff2a11408ec5838fba6681/torchcrepe/assets/{name}"
            ),
            &path,
            Some(digest),
        )?;
    }
    Ok(path)
}
pub fn predictor(name: &str) -> Result<PathBuf> {
    ensure!(
        matches!(name, "rmvpe.pt" | "fcpe.pt" | "swift.onnx"),
        "unknown pitch model"
    );
    let path = settings::models().join("predictors").join(name);
    fetch(&format!("{BASE}/predictors/{name}"), &path, None)?;
    Ok(path)
}

/// Resolve or download the official HSVC V5 One-Shot `HSVCReferenceEncoder` sidecar.
pub fn hsvc_ref_encoder() -> Result<PathBuf> {
    const NAME: &str = "HSVC-Base-48k_v5_21M_ref_encoder.pth";
    const SHA256: &str = "c53e15efa0726497f5c20a0d91e5bf066ef48d6c67976c4159ace5df518aa784";
    const URL: &str = "https://huggingface.co/IAHispano/HSVC-Base-48k_v5_21M/resolve/main/HSVC-Base-48k_v5_21M_ref_encoder.pth";
    let local = settings::models().join("pretraineds/hsvc").join(NAME);
    if local.is_file() {
        return Ok(local);
    }
    if let Some(dirs) = directories::BaseDirs::new() {
        let cached = dirs.home_dir().join(".cache/hsvc/pretrained").join(NAME);
        if cached.is_file() {
            return Ok(cached);
        }
    }
    fetch(URL, &local, Some(SHA256))?;
    Ok(local)
}
pub fn pretrained(v: Vocoder, sr: i64) -> Result<(PathBuf, PathBuf)> {
    let (remote, dir) = match (v, sr) {
        (Vocoder::Hifi, 32000 | 40000 | 48000) => ("pretrained_v2", "hifi-gan"),
        (Vocoder::Refine, 24000 | 32000) => ("refinegan", "refinegan"),
        _ => bail!(
            "no default pretrained pair for {v:?} at {sr} Hz; use --no-pretrained or supply custom checkpoints"
        ),
    };
    let file = |part: &str| -> Result<PathBuf> {
        let name = format!("f0{part}{}k.pth", sr / 1000);
        let path = settings::models().join("pretraineds").join(dir).join(&name);
        fetch(&format!("{BASE}/{remote}/{name}"), &path, None)?;
        Ok(path)
    };
    Ok((file("G")?, file("D")?))
}
pub fn prerequisites(pretrains: bool, models: bool, exe: bool) -> Result<()> {
    if models {
        for name in ["rmvpe.pt", "fcpe.pt", "swift.onnx"] {
            predictor(name)?;
        }
        for tiny in [true, false] {
            crepe(&settings::models().join("predictors"), tiny)?;
        }
        embedder("contentvec", None)?;
    }
    if pretrains {
        for rate in [32000, 40000, 48000] {
            pretrained(Vocoder::Hifi, rate)?;
        }
        for rate in [24000, 32000] {
            pretrained(Vocoder::Refine, rate)?;
        }
    }
    if exe && cfg!(windows) {
        for name in ["ffmpeg.exe", "ffprobe.exe"] {
            fetch(
                &format!("{BASE}/{name}"),
                &settings::root().join(name),
                None,
            )?;
        }
    }
    Ok(())
}
