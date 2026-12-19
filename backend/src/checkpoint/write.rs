use super::{AdamState, TYPES, Weights, adam};
use anyhow::{Context, Result, ensure};
use byteorder::{BigEndian, LittleEndian as Le, WriteBytesExt};
use serde_json::Value;
use std::io::Write;
use std::path::Path;
use tch::{Device, Tensor};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

// torch.load(weights_only=True) accepts protocol 2 with typed CPU storages.
#[derive(Default)]
struct Pickle(Vec<u8>);
impl Pickle {
    fn raw(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }
    fn string(&mut self, s: &str) -> Result<()> {
        self.raw(b"X");
        self.0.write_u32::<Le>(u32::try_from(s.len())?)?;
        self.raw(s.as_bytes());
        Ok(())
    }
    fn int(&mut self, n: i64) {
        if let Ok(x) = i32::try_from(n) {
            self.raw(b"J");
            self.raw(&x.to_le_bytes());
        } else {
            self.raw(&[0x8a, 8]);
            self.raw(&n.to_le_bytes());
        }
    }
    fn tuple(&mut self, values: &[i64]) {
        self.raw(b"(");
        for &v in values {
            self.int(v)
        }
        self.raw(b"t");
    }
    fn json(&mut self, v: &Value) -> Result<()> {
        match v {
            Value::Null => self.raw(b"N"),
            Value::Bool(b) => self.raw(&[if *b { 0x88 } else { 0x89 }]),
            Value::String(s) => self.string(s)?,
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    self.int(i)
                } else {
                    self.raw(b"G");
                    self.0
                        .write_f64::<BigEndian>(n.as_f64().context("non-numeric metadata")?)?;
                }
            }
            Value::Array(a) => {
                self.raw(b"](");
                for e in a {
                    self.json(e)?
                }
                self.raw(b"e");
            }
            Value::Object(m) => {
                self.raw(b"}(");
                for (k, v) in m {
                    self.string(k)?;
                    self.json(v)?
                }
                self.raw(b"u");
            }
        }
        Ok(())
    }
    fn tensor(&mut self, t: &Tensor, idx: usize) -> Result<()> {
        let ty = TYPES
            .iter()
            .find(|(k, _)| *k == t.kind())
            .context("unsupported output dtype")?
            .1;
        self.raw(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        self.string("storage")?;
        self.raw(format!("ctorch\n{ty}\n").as_bytes());
        self.string(&idx.to_string())?;
        self.string("cpu")?;
        self.int(t.numel() as i64);
        self.raw(b"tQ");
        self.int(0);
        self.tuple(&t.size());
        self.tuple(&t.stride());
        self.raw(b"\x89ccollections\nOrderedDict\n)RtR");
        Ok(())
    }
}

pub fn save(path: &Path, section: &str, weights: &Weights, meta: &Value) -> Result<()> {
    save_groups(path, &[(section, weights)], meta)
}

/// Write storages one at a time to bound peak memory during GPU checkpointing.
pub fn save_groups(path: &Path, groups: &[(&str, &Weights)], meta: &Value) -> Result<()> {
    save_archive(path, groups, meta, None)
}

pub fn save_training(
    path: &Path,
    model: &Weights,
    adam: AdamState<'_>,
    meta: &Value,
) -> Result<()> {
    save_archive(path, &[("model", model)], meta, Some(adam))
}

fn save_archive(
    path: &Path,
    groups: &[(&str, &Weights)],
    meta: &Value,
    optimizer: Option<AdamState<'_>>,
) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    let mut zip = ZipWriter::new(file.as_file_mut());
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let mut pk = Pickle::default();
    pk.raw(b"\x80\x02}(");
    for (k, v) in meta.as_object().context("expected metadata dictionary")? {
        ensure!(
            !groups.iter().any(|(s, _)| s == k),
            "duplicate checkpoint field {k}"
        );
        pk.string(k)?;
        pk.json(v)?;
    }
    let mut idx = 0;
    let mut emit = |pk: &mut Pickle, t: &Tensor| -> Result<()> {
        let t = t.detach().to_device(Device::Cpu).contiguous();
        pk.tensor(&t, idx)?;
        let mut buf = vec![0; t.numel() * t.kind().elt_size_in_bytes()];
        t.f_copy_data_u8(&mut buf, t.numel())?;
        zip.start_file(format!("archive/data/{idx}"), options)?;
        zip.write_all(&buf)?;
        idx += 1;
        Ok(())
    };
    for (group, weights) in groups {
        pk.string(group)?;
        pk.raw(b"}(");
        let names = if optimizer.is_some() {
            adam::ordered_names(weights)
        } else {
            weights.keys().map(String::as_str).collect()
        };
        for &name in &names {
            pk.string(name)?;
            emit(&mut pk, &weights[name])?;
        }
        pk.raw(b"u");
        if let Some(adam) = &optimizer {
            pk.string("optimizer")?;
            pk.raw(b"}(");
            pk.string("state")?;
            pk.raw(b"}(");
            let step = Tensor::from(adam.step as f32);
            for (id, name) in names.iter().enumerate() {
                pk.int(id as i64);
                pk.raw(b"}(");
                pk.string("step")?;
                emit(&mut pk, &step)?;
                for (prefix, key) in [("m", "exp_avg"), ("v", "exp_avg_sq")] {
                    pk.string(key)?;
                    let moment = adam
                        .moments
                        .get(&format!("{prefix}.{name}"))
                        .context("missing AdamW moment")?;
                    emit(&mut pk, moment)?;
                }
                pk.raw(b"u");
            }
            pk.raw(b"u");
            pk.string("param_groups")?;
            pk.json(&serde_json::json!([{
                "params":(0..names.len()).collect::<Vec<_>>(),"param_names":names,
                "lr":adam.lr,"initial_lr":meta["learning_rate"],"betas":adam.betas,
                "eps":adam.eps,"weight_decay":0.01,"amsgrad":false,"maximize":false,
                "capturable":false,"differentiable":false,"foreach":null,"fused":null,
                "decoupled_weight_decay":true
            }]))?;
            pk.raw(b"u");
        }
    }
    pk.raw(b"u.");
    for (key, bytes) in [
        ("data.pkl", pk.0.as_slice()),
        ("version", b"3\n"),
        ("byteorder", b"little"),
    ] {
        zip.start_file(format!("archive/{key}"), options)?;
        zip.write_all(bytes)?;
    }
    zip.finish()?.sync_all()?;
    file.persist(path)?;
    Ok(())
}
