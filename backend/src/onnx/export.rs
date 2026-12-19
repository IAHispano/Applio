use super::{graph::Graph, proto};
use crate::{
    checkpoint,
    model::{Config, Synthesizer},
    resources, runtime, settings,
};
use anyhow::{Context, Result, ensure};
use prost::Message;
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path};
use tch::Device;

pub fn export(input: &Path, dest: &Path, half: bool, decoder_only: bool) -> Result<Value> {
    ensure!(
        dest.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx")),
        "ONNX output must use a separate .onnx file"
    );
    ensure!(
        !dest.exists() || fs::canonicalize(input)? != fs::canonicalize(dest)?,
        "ONNX output would overwrite the checkpoint"
    );
    let digest = resources::sha256(input)?;
    let ck = checkpoint::load(input, Device::Cpu)?;
    let cfg = Config::from_checkpoint(&ck)?;
    // Validate parameter names and dimensions before building a graph.
    let params = ck
        .weights
        .iter()
        .map(|(k, t)| (k.clone(), t.shallow_clone()))
        .collect();
    drop(Synthesizer::new(
        cfg.clone(),
        Some(params),
        Device::Cpu,
        false,
    )?);
    let mut meta = ck.meta;
    meta["sr"] = json!(cfg.sr);
    meta["f0"] = json!(cfg.f0);
    meta["speakers_id"] = json!(cfg.model.spk_embed_dim);
    meta["version"] = json!(if cfg.model.text_enc_hidden_dim == 256 {
        "v1"
    } else {
        "v2"
    });
    meta["vocoder"] = json!(cfg.vocoder);
    meta["precision"] = json!(if half { "float16" } else { "float32" });
    meta["checkpoint_sha256"] = json!(digest);
    meta["decoder_only"] = json!(decoder_only);
    let graph = Graph::new(cfg.clone(), ck.weights, half);
    let y = if decoder_only {
        graph.decoder_only()?
    } else {
        graph.synthesizer()?
    };
    let model = graph.finish(
        y,
        if decoder_only && half {
            proto::HALF
        } else {
            proto::FLOAT
        },
        &meta,
    );
    let dir = settings::parent(dest)?;
    let stage = tempfile::tempdir_in(dir)?;
    let path = stage.path().join("model.onnx");
    {
        let mut file = fs::File::create(&path)?;
        file.write_all(&model.encode_to_vec())?;
        file.sync_all()?;
    }
    drop(model);
    // Constructing the session checks operators, data types, and graph
    // connectivity before the destination is replaced.
    drop(runtime::ort_session(&path, Device::Cpu).context("validating the exported ONNX graph")?);
    ensure!(
        digest == resources::sha256(input)?,
        "checkpoint changed during export"
    );
    let manifest = json!({
        "schema":1,"export_version":1,"checkpoint_sha256":digest,"onnx_sha256":resources::sha256(&path)?,
        "precision":meta["precision"],"upsample_factor":cfg.hop(),"latent_channels":cfg.model.inter_channels,
        "speaker_channels":cfg.model.gin_channels,"decoder_only":decoder_only
    });
    let backup = stage.path().join("prior.onnx");
    let previous = dest.exists();
    if decoder_only && previous {
        fs::copy(dest, &backup)?;
    }
    fs::rename(path, dest)?;
    if decoder_only
        && let Err(e) = settings::write_json(&dest.with_extension("onnx.json"), &manifest)
    {
        if previous {
            fs::rename(backup, dest)?;
        } else {
            fs::remove_file(dest)?;
        }
        return Err(e);
    }
    Ok(manifest)
}
