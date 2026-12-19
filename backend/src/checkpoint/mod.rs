//! PyTorch zip checkpoint compatibility for models, feature extractors and training.
mod adam;
mod pickle;
pub use adam::AdamState;
mod write;
use anyhow::{Context, Result, bail, ensure};
use pickle::{Id, Node, Tree};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use tch::{Device, Kind, Tensor};
pub use write::{save, save_groups, save_training};
use zip::ZipArchive;

pub type Weights = BTreeMap<String, Tensor>;
#[derive(Debug)]
pub struct Checkpoint {
    pub meta: Value,
    pub weights: Weights,
    pub optimizer: Weights,
}
const MAX_STORAGE: usize = 1024 * 1024 * 1024;
const MAX_CHECKPOINT: usize = 4 * MAX_STORAGE;

const TYPES: &[(Kind, &str)] = &[
    (Kind::Float, "FloatStorage"),
    (Kind::Half, "HalfStorage"),
    (Kind::BFloat16, "BFloat16Storage"),
    (Kind::Double, "DoubleStorage"),
    (Kind::Int64, "LongStorage"),
    (Kind::Int, "IntStorage"),
    (Kind::Int16, "ShortStorage"),
    (Kind::Int8, "CharStorage"),
    (Kind::Uint8, "ByteStorage"),
    (Kind::Bool, "BoolStorage"),
];

fn read_member(zip: &mut ZipArchive<File>, key: &str, limit: usize) -> Result<Vec<u8>> {
    let member = zip
        .by_name(key)
        .with_context(|| format!("missing storage {key}"))?;
    let size = usize::try_from(member.size())?;
    ensure!(size <= limit, "oversized checkpoint member {key}");
    let mut bytes = Vec::with_capacity(size);
    member.take(size as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() == size, "invalid checkpoint storage size");
    Ok(bytes)
}
struct Reader {
    zip: ZipArchive<File>,
    prefix: String,
    tree: Tree,
    remaining: usize,
}

impl Reader {
    fn open(path: &Path) -> Result<Self> {
        let mut zip =
            ZipArchive::new(File::open(path)?).context("expected a torch.save ZIP checkpoint")?;
        let prefix = zip
            .file_names()
            .find_map(|s| s.strip_suffix("/data.pkl"))
            .context("missing data.pkl")?
            .to_owned();
        if let Ok(mut entry) = zip.by_name(&format!("{prefix}/byteorder")) {
            let mut s = String::new();
            entry.by_ref().take(16).read_to_string(&mut s)?;
            ensure!(
                s.trim() == "little",
                "only little-endian checkpoints are supported"
            );
        }
        let bytes = read_member(&mut zip, &format!("{prefix}/data.pkl"), 16 * 1024 * 1024)?;
        let tree = pickle::decode(&bytes)?;
        tree.dict(tree.root)?;
        Ok(Self {
            zip,
            prefix,
            tree,
            remaining: MAX_CHECKPOINT,
        })
    }

    fn tensor(&mut self, id: Id, device: Device) -> Result<Tensor> {
        let t = &self.tree;
        let Node::Tensor(args) = t.get(id) else {
            bail!("expected weight tensor")
        };
        let [storage, offset, shape, strides, ..] = t.seq(*args)? else {
            bail!("invalid tensor args")
        };
        let Node::Storage(slot) = t.get(*storage) else {
            bail!("invalid persistent tensor reference")
        };
        let [tag, ty, key, _, numel, ..] = t.seq(*slot)? else {
            bail!("invalid storage args")
        };
        ensure!(t.string(*tag)? == "storage", "expected storage tag");
        let storage_type = t
            .string(*ty)?
            .strip_prefix("torch ")
            .context("invalid tensor storage")?;
        let kind = TYPES
            .iter()
            .find(|(_, n)| *n == storage_type)
            .context("unsupported tensor storage")?
            .0;
        let n = usize::try_from(t.int(*numel)?)?;
        let size = n
            .checked_mul(kind.elt_size_in_bytes())
            .context("storage overflow")?;
        ensure!(size <= MAX_STORAGE, "oversized storage");
        self.remaining = self
            .remaining
            .checked_sub(size)
            .context("checkpoint too large")?;
        let dims = t.dims(*shape)?;
        let strides = t.dims(*strides)?;
        let offset = t.int(*offset)?;
        ensure!(
            offset >= 0 && dims.len() == strides.len() && strides.iter().all(|&s| s >= 0),
            "invalid tensor strides"
        );
        let elements = dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
            .context("invalid tensor dimensions")?;
        ensure!(
            elements <= n && dims.iter().all(|&d| d <= MAX_STORAGE as i64),
            "oversized tensor view"
        );
        let storage_key = t.string(*key)?;
        ensure!(
            storage_key.len() <= 128 && !storage_key.contains('/'),
            "bad storage key"
        );
        let bytes = read_member(
            &mut self.zip,
            &format!("{}/data/{storage_key}", self.prefix),
            size,
        )?;
        ensure!(bytes.len() == size, "wrong storage length");
        let flat = Tensor::f_from_data_size(&bytes, &[n as i64], kind)?;
        Ok(flat
            .f_as_strided(dims.as_slice(), strides.as_slice(), offset)?
            .f_contiguous()?
            .f_to_device(device)?)
    }

    fn metadata(&self) -> Result<Value> {
        let mut meta = json!({});
        let mut budget = 4_194_304;
        for (k, &id) in self.tree.dict(self.tree.root)? {
            if !matches!(
                k.as_str(),
                "model" | "weight" | "state_dict" | "optimizer" | "applio_optimizer"
            ) && !matches!(self.tree.get(id), Node::Tensor(_))
            {
                meta[k] = self.tree.json(id, 0, &mut budget)?;
            }
        }
        Ok(meta)
    }
    fn group(&mut self, id: Id, device: Device) -> Result<Weights> {
        let mut result = Weights::new();
        for (name, slot) in self.tree.dict(id)?.clone() {
            if !matches!(self.tree.get(slot), Node::Tensor(_)) {
                continue;
            }
            let name = adam::normalized(&name);
            let value = self
                .tensor(slot, device)
                .with_context(|| format!("reading {name}"))?;
            ensure!(result.insert(name, value).is_none(), "duplicate parameter");
        }
        Ok(result)
    }
    fn read(mut self, device: Device, with_optimizer: bool) -> Result<Checkpoint> {
        let mut meta = self.metadata()?;
        let root = self.tree.dict(self.tree.root)?;
        let slot = ["weight", "model", "state_dict"]
            .iter()
            .find_map(|k| {
                root.get(*k)
                    .copied()
                    .filter(|&id| matches!(self.tree.get(id), Node::Dict(_)))
            })
            .unwrap_or(self.tree.root);
        let optimizer = if let Some(&opt) = root.get("applio_optimizer").filter(|_| with_optimizer)
        {
            self.group(opt, device)?
        } else if let Some(&opt) = root
            .get("optimizer")
            .filter(|&&id| with_optimizer && matches!(self.tree.get(id), Node::Dict(_)))
        {
            self.adam(slot, opt, device, &mut meta)?
        } else {
            Weights::new()
        };
        let weights = self.group(slot, device)?;
        ensure!(!weights.is_empty(), "no weights in checkpoint");
        Ok(Checkpoint {
            weights,
            meta,
            optimizer,
        })
    }
}

pub fn metadata(path: impl AsRef<Path>) -> Result<Value> {
    let path = path.as_ref();
    Reader::open(path)
        .and_then(|r| r.metadata())
        .with_context(|| format!("inspecting {}", path.display()))
}
pub fn load(path: impl AsRef<Path>, device: Device) -> Result<Checkpoint> {
    let path = path.as_ref();
    if path.extension().is_some_and(|ext| ext == "safetensors") {
        let weights = Tensor::read_safetensors(path)?
            .into_iter()
            .map(|(k, t)| {
                (
                    k.replace(".parametrizations.weight.original0", ".weight_g")
                        .replace(".parametrizations.weight.original1", ".weight_v"),
                    t.to_device(device),
                )
            })
            .collect();
        return Ok(Checkpoint {
            weights,
            meta: json!({}),
            optimizer: Weights::new(),
        });
    }
    Reader::open(path)
        .and_then(|r| r.read(device, false))
        .with_context(|| format!("loading {}", path.display()))
}
pub fn resume(path: &Path, device: Device) -> Result<Checkpoint> {
    Reader::open(path)
        .and_then(|r| r.read(device, true))
        .with_context(|| format!("resuming {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.pth");
        let weights = Weights::from([
            (
                "emb_g.weight".into(),
                Tensor::arange(12, (Kind::Float, Device::Cpu))
                    .view([3, 4])
                    .transpose(0, 1)
                    .to_kind(Kind::Half),
            ),
            ("epoch".into(), Tensor::from(20i64)),
        ]);
        let meta = json!({"name":"音声","values":[5,"Hello",false,null,0.5,[1,-3,270]],"step":12345678912i64});
        save(&path, "weight", &weights, &meta)?;
        let ck = load(&path, Device::Cpu)?;
        assert_eq!(meta, ck.meta);
        for (key, t) in weights {
            assert!(ck.weights[&key].equal(&t));
        }
        Ok(())
    }
}
