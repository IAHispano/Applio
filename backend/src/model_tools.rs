use crate::{
    checkpoint::{self, Weights},
    model, settings,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use tch::{Device, Kind};

pub fn metadata(path: &Path) -> Result<Value> {
    if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("onnx"))
    {
        Ok(crate::onnx::Onnx::load(path, Device::Cpu)?.metadata)
    } else {
        checkpoint::metadata(path)
    }
}
pub fn information(meta: &Value) -> String {
    let mut result = String::new();
    for (name, key) in [
        ("Model Name", "model_name"),
        ("Model Creator", "author"),
        ("Epochs", "epoch"),
        ("Steps", "step"),
        ("Vocoder", "vocoder"),
        ("Sampling Rate", "sr"),
        ("Dataset Length", "dataset_length"),
        ("Creation Date", "creation_date"),
        ("Embedder Model", "embedder_model"),
        ("Max Speakers ID", "speakers_id"),
        ("Hash", "model_hash"),
    ] {
        let text = match &meta[key] {
            Value::Null => "None".to_owned(),
            Value::String(s) => s.clone(),
            v => v.to_string(),
        };
        result.push_str(&format!("{name}: {text}\n"));
    }
    result
}
pub fn blend(name: &str, a: &Path, b: &Path, ratio: f64) -> Result<PathBuf> {
    settings::validate_name(name)?;
    ensure!((0.0..=1.).contains(&ratio), "blend ratio must be 0 to 1");
    let (a, b) = (
        checkpoint::load(a, Device::Cpu)?,
        checkpoint::load(b, Device::Cpu)?,
    );
    let sr = model::sample_rate(&a.meta["sr"])?;
    ensure!(
        sr == model::sample_rate(&b.meta["sr"])?,
        "The sample rates of the two models are not the same."
    );
    let mut tensors = Weights::new();
    let layers = |w: &Weights| {
        w.keys()
            .filter(|k| !k.starts_with("enc_q."))
            .cloned()
            .collect::<Vec<_>>()
    };
    ensure!(
        layers(&a.weights) == layers(&b.weights),
        "The model architectures are not the same."
    );
    for key in layers(&a.weights) {
        let (mut l, mut r) = (
            a.weights[&key].to_kind(Kind::Float),
            b.weights[&key].to_kind(Kind::Float),
        );
        if key == "emb_g.weight" && l.dim() == 2 && r.dim() == 2 {
            let n = l.size()[0].min(r.size()[0]);
            l = l.narrow(0, 0, n);
            r = r.narrow(0, 0, n);
        }
        ensure!(
            l.size() == r.size(),
            "The model architectures differ at {key}."
        );
        tensors.insert(key, (l * ratio + r * (1. - ratio)).to_kind(Kind::Half));
    }
    let speakers = tensors
        .get("emb_g.weight")
        .context("missing speaker embedding")?
        .size2()?
        .0;
    let mut config = a.meta["config"].clone();
    if let Some(c) = config.as_array_mut().filter(|c| c.len() == 18) {
        c[15] = json!(speakers)
    }
    let metadata = json!({
        "model_name":name,"info":format!("Models merged with alpha {ratio}."),"sr":sr,"config":config,
        "version":a.meta["version"],"f0":a.meta["f0"],"vocoder":a.meta["vocoder"].as_str().unwrap_or("HiFi-GAN"),
        "speakers_id":speakers,"embedder_model":a.meta["embedder_model"],
        "creation_date":chrono::Local::now().naive_local().to_string()
    });
    let out = settings::logs()?.join(format!("{name}.pth"));
    checkpoint::save(&out, "weight", &tensors, &metadata)?;
    Ok(out)
}

/// Resolve the string-valued metadata contract used by desktop clients.
/// Old RVC files keep some of these fields only in the filename or sidecar.
pub fn inspect(path: &Path) -> Result<Value> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let meta = metadata(path)?;
    let side = settings::read_object(&path.with_file_name("model_info.json")).unwrap_or_default();
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let is_hsvc = meta["architecture"]
        .as_str()
        .is_some_and(|a| a.eq_ignore_ascii_case("hsvc"))
        || meta["hsvc_config"].is_object();
    let mut fields = json!({"architecture": if is_hsvc { "HSVC" } else { "RVC" }});
    for (key, fallback) in [
        ("model_name", stem.as_ref()),
        ("author", "None"),
        ("epoch", "None"),
        ("step", "None"),
        ("sr", "None"),
        ("f0", "None"),
        ("version", if is_hsvc { "v5" } else { "v2" }),
        ("vocoder", if is_hsvc { "HSVC" } else { "HiFi-GAN" }),
        (
            "embedder_model",
            if is_hsvc { "spin-v2" } else { "contentvec" },
        ),
        ("creation_date", "None"),
        ("model_hash", "None"),
        ("dataset_length", "None"),
        ("speakers_id", "0"),
    ] {
        let value = [&meta[key], &side[key]]
            .into_iter()
            .find_map(|v| match v {
                Value::String(s) if !s.trim().is_empty() && s != "None" => {
                    Some(s.trim().to_owned())
                }
                Value::Number(_) => Some(v.to_string()),
                Value::Bool(b) => Some(if *b { "True" } else { "False" }.into()),
                _ => None,
            })
            .unwrap_or_else(|| fallback.to_owned());
        fields[if key == "epoch" { "epochs" } else { key }] = json!(value);
    }
    if fields["epochs"] == "None"
        && let Some(info) = meta["info"].as_str()
        && let Some((before, _)) = info.to_lowercase().split_once("epoch")
    {
        let digits = before
            .trim_end()
            .rsplit(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap_or_default();
        if !digits.is_empty() {
            fields["epochs"] = json!(digits)
        }
    }
    for (field, marker) in [("epochs", "_e"), ("step", "_s")] {
        if fields[field] == "None"
            && let Some((_, tail)) = stem.rsplit_once(marker)
        {
            let digits = tail
                .chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>();
            if !digits.is_empty() {
                fields[field] = json!(digits)
            }
        }
    }
    if fields["sr"] == "None"
        && let Some(sr) = meta["config"]
            .as_array()
            .and_then(|c| c.last())
            .and_then(Value::as_u64)
    {
        fields["sr"] = json!(format!("{}k", sr / 1000))
    }
    if fields["model_hash"] == "None" {
        let mut hash = Sha256::new();
        std::io::copy(
            &mut std::fs::File::open(path)?.take(8 * 1024 * 1024),
            &mut hash,
        )?;
        fields["model_hash"] = json!(&format!("{:x}", hash.finalize())[..16]);
    }
    Ok(fields)
}

/// Change only the free-form info field of an exported voice checkpoint.
pub fn change_info(
    source: &Path,
    info: &str,
    name: Option<&str>,
    output: Option<&Path>,
) -> Result<PathBuf> {
    let dest = match output {
        Some(p) => settings::resolve(p)?,
        None => {
            let name = name
                .or_else(|| source.file_stem()?.to_str())
                .context("provide a model name")?;
            settings::experiment(name)?.join(format!("{name}.pth"))
        }
    };
    settings::distinct_output(source, &dest)?;
    let mut ck = checkpoint::load(source, Device::Cpu)?;
    model::Config::from_checkpoint(&ck)?;
    ck.meta["info"] = json!(info);
    checkpoint::save(&dest, "weight", &ck.weights, &ck.meta)?;
    Ok(dest)
}
