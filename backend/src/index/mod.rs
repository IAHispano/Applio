//! Flat / inverted-file L2 retrieval. Use LibTorch GEMM for clustering and
//! centroid assignment, and scan just the selected lists for the eight neighbors.
mod format;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use tch::{Device, Kind, Tensor};

#[derive(Default)]
struct Bucket {
    vectors: Vec<f32>,
    ids: Vec<u64>,
}
pub struct Index {
    pub dim: usize,
    centers: Vec<f32>,
    // Cache the matrix and squared norms across queries. The mutex only
    // protects shallow tensor handles, never the CPU search itself.
    prepared: std::sync::OnceLock<std::sync::Mutex<(Tensor, Tensor)>>,
    buckets: Vec<Bucket>,
    probes: usize,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, clap::ValueEnum)]
pub enum Algorithm {
    #[default]
    #[value(name = "Auto")]
    Auto,
    #[value(name = "Faiss")]
    Faiss,
    #[value(name = "KMeans")]
    KMeans,
}

fn assign(x: &Tensor, centers: &Tensor) -> Tensor {
    let (t, norms) = prepare(centers);
    nearest(x, t, norms)
}
fn prepare(centers: &Tensor) -> (Tensor, Tensor) {
    let norms = centers
        .square()
        .sum_dim_intlist([1i64].as_slice(), false, Kind::Float);
    let t = centers.transpose(0, 1) * -2.;
    (t, norms)
}
fn nearest(x: &Tensor, t: Tensor, norms: Tensor) -> Tensor {
    // Restrict the temporary distance matrix to 32 MiB.
    let rows = (8_388_608 / t.size()[1]).clamp(1, 8192);
    let chunks: Vec<_> = x
        .split(rows, 0)
        .into_iter()
        .map(|batch| (batch.matmul(&t) + &norms).argmin(1, false))
        .collect();
    Tensor::cat(&chunks, 0)
}

fn kmeans(features: &Tensor, k: i64, rounds: usize) -> Tensor {
    let (n, d) = features.size2().unwrap();
    let opts = (Kind::Float, features.device());
    let permutation = || Tensor::randperm(n, (Kind::Int64, features.device()));
    let mut centers = features.index_select(0, &permutation().narrow(0, 0, k));
    // Large training sets use running mini-batch means. Recompute exact
    // means per Lloyd iteration for small sets.
    let batch_size = if k > 2048 { 8192 } else { 32768 };
    let mut counts = Tensor::zeros([k, 1], opts);
    for _ in 0..rounds {
        let batch = if n > batch_size {
            features.index_select(0, &permutation().narrow(0, 0, batch_size))
        } else {
            counts = counts.zeros_like();
            features.shallow_clone()
        };
        let ids = assign(&batch, &centers);
        let sums = Tensor::zeros([k, d], opts).index_add(0, &ids, &batch);
        let old = &centers * &counts;
        counts = counts.index_add(0, &ids, &Tensor::ones([batch.size()[0], 1], opts));
        let updated = (old + sums) / counts.clamp_min(1.);
        centers = updated.where_self(&counts.gt(0.), &centers);
    }
    centers
}
impl Index {
    pub fn len(&self) -> usize {
        self.buckets
            .iter()
            .map(|l| l.vectors.len() / self.dim)
            .sum()
    }
    pub fn is_empty(&self) -> bool {
        self.buckets.iter().all(|l| l.vectors.is_empty())
    }
    pub fn build(features: &Tensor, algorithm: Algorithm) -> Result<Self> {
        let _guard = tch::no_grad_guard();
        let (n, d) = features.size2()?;
        ensure!(
            (1..=4096).contains(&d) && n > 0 && n * d <= 1_073_741_824,
            "invalid index shape"
        );
        ensure!(
            features.isfinite().all().int64_value(&[]) != 0,
            "non-finite training features"
        );
        let x = features.to_kind(Kind::Float);
        let x = if (n > 200_000 || algorithm == Algorithm::KMeans) && n > 10_000 {
            eprintln!("Clustering {n} vectors into 10,000 representatives");
            kmeans(&x, 10_000, 25)
        } else {
            x
        };
        let n = x.size()[0];
        let dim = d as usize;
        let vectors = Vec::<f32>::try_from(x.to_device(Device::Cpu).flatten(0, -1))?;
        if n < 39 {
            return Ok(Self {
                prepared: Default::default(),
                dim,
                centers: vec![],
                probes: 1,
                buckets: vec![Bucket {
                    vectors,
                    ids: vec![],
                }],
            });
        }
        let k = (n / 39).min((16. * (n as f64).sqrt()) as i64);
        eprintln!("Training {k} IVF lists on {n} vectors");
        let centers = kmeans(&x, k, 10);
        // Search and the final quantization must break centroid ties the same way.
        let centers = centers.to_device(Device::Cpu);
        let assignments =
            Vec::<i64>::try_from(assign(&Tensor::from_slice(&vectors).view([n, d]), &centers))?;
        let mut buckets: Vec<_> = (0..k).map(|_| Bucket::default()).collect();
        for (i, (v, id)) in vectors.chunks_exact(dim).zip(assignments).enumerate() {
            let bucket = &mut buckets[id as usize];
            bucket.ids.push(i as u64);
            bucket.vectors.extend_from_slice(v);
        }
        let centers = Vec::<f32>::try_from(centers.to_device(Device::Cpu).flatten(0, -1))?;
        Ok(Self {
            prepared: Default::default(),
            dim,
            buckets,
            centers,
            probes: 1,
        })
    }

    fn search(&self, query: &[f32], lists: &[i64], output: &mut [f32]) {
        let mut best = [(f32::INFINITY, &[][..]); 8];
        for &idx in lists {
            for v in self.buckets[idx as usize].vectors.chunks_exact(self.dim) {
                let dist = v
                    .iter()
                    .zip(query)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>();
                if dist < best[7].0 {
                    let pos = best.partition_point(|(d, _)| *d <= dist);
                    best.copy_within(pos..7, pos + 1);
                    best[pos] = (dist, v);
                }
            }
        }
        if !best[0].0.is_finite() {
            output.copy_from_slice(query);
            return;
        }
        // Normalize against the closest score to avoid 0/0 for exact
        // matches. An inverted list may contain fewer than eight entries.
        let min = best[0].0.max(1e-12);
        let weights = best.map(|(distance, _)| (min / distance.max(1e-12)).powi(2));
        let total: f32 = weights.iter().sum();
        for ((_, vec), weight) in best.into_iter().zip(weights) {
            for (dest, v) in output.iter_mut().zip(vec) {
                *dest += v * (weight / total);
            }
        }
    }

    pub fn retrieve(&self, features: &Tensor) -> Result<Tensor> {
        let (n, d) = features.size2()?;
        ensure!(
            d == self.dim as i64 && n > 0,
            "index has {} columns, features have {d}",
            self.dim
        );
        let q = features.to_device(Device::Cpu).to_kind(Kind::Float);
        let choices = if self.centers.is_empty() {
            vec![0i64; n as usize]
        } else {
            if self.probes == 1 {
                let cache = self.prepared.get_or_init(|| {
                    std::sync::Mutex::new(prepare(&Tensor::from_slice(&self.centers).view([-1, d])))
                });
                let (t, norms) = {
                    let pair = cache.lock().unwrap();
                    (pair.0.shallow_clone(), pair.1.shallow_clone())
                };
                Vec::<i64>::try_from(nearest(&q, t, norms))?
            } else {
                let centers = Tensor::from_slice(&self.centers).view([-1, d]);
                let rows = (8_388_608 / centers.size()[0]).clamp(1, 1024);
                let mut ids = Vec::new();
                for batch in q.split(rows, 0) {
                    let distances = Tensor::cdist(&batch, &centers, 2., None);
                    let (_, indices) = distances.topk(self.probes as i64, 1, false, true);
                    ids.extend(Vec::<i64>::try_from(indices.view([-1]))?);
                }
                ids
            }
        };
        let raw = Vec::<f32>::try_from(q.flatten(0, -1))?;
        let mut out = vec![0f32; raw.len()];
        out.par_chunks_mut(self.dim)
            .zip(raw.par_chunks(self.dim))
            .zip(choices.par_chunks(self.probes))
            .for_each(|((dst, query), probes)| self.search(query, probes, dst));
        Ok(Tensor::from_slice(&out)
            .view([n, d])
            .to_device(features.device()))
    }
}

pub fn generate(dir: &Path, algorithm: Algorithm, device: Device, force: bool) -> Result<PathBuf> {
    let name = dir
        .file_name()
        .context("missing model name")?
        .to_string_lossy();
    let dest = dir.join(format!("{name}.index"));
    if dest.exists() && !force {
        return Ok(dest);
    }
    let mut files = std::fs::read_dir(dir.join("extracted"))
        .context("run feature extraction before indexing")?
        .map(|r| r.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.sort();
    let mut all = Vec::new();
    for file in files
        .iter()
        .filter(|p| p.extension().is_some_and(|s| s == "npy"))
    {
        let v = Tensor::read_npy(file).with_context(|| format!("reading {}", file.display()))?;
        let v = if v.dim() == 1 { v.unsqueeze(0) } else { v };
        ensure!(
            v.dim() == 2 && matches!(v.size()[1], 256 | 768),
            "invalid feature file {}",
            file.display()
        );
        if let Some(first) = all.first() {
            ensure!(
                v.size()[1] == Tensor::size(first)[1],
                "inconsistent feature dimensions"
            )
        }
        if v.size()[0] > 0 {
            all.push(v.to_kind(Kind::Float))
        }
    }
    ensure!(!all.is_empty(), "no embeddings found in {}", dir.display());
    let features = Tensor::cat(&all, 0).to_device(device);
    drop(all);
    let index = Index::build(&features, algorithm)?;
    index.save(&dest)?;
    Ok(dest)
}

/// The Python streaming path searches the full vector table, unlike
/// file inference which queries the index's configured number of lists.
/// Keep vectors and norms on the same device as the embedder.
pub(crate) struct StreamIndex {
    bank: Tensor,
    norms: Tensor,
}
impl StreamIndex {
    pub fn new(index: &Index, device: Device) -> Option<Self> {
        let rows = index.len();
        // Keep the IVF path available for very large external indexes or
        // devices with insufficient memory for a second copy of the table.
        if rows * index.dim > 128 * 1024 * 1024 {
            return None;
        }
        let data = index
            .buckets
            .iter()
            .flat_map(|b| b.vectors.iter().copied())
            .collect::<Vec<_>>();
        let bank = Tensor::from_slice(&data)
            .view([rows as i64, index.dim as i64])
            .f_to_device(device)
            .ok()?;
        let norms = bank
            .split(8192, 0)
            .iter()
            .map(|x| {
                Ok(x.f_square()?
                    .f_sum_dim_intlist([1i64].as_slice(), false, Kind::Float)?)
            })
            .collect::<Result<Vec<_>>>()
            .ok()?;
        Some(Self {
            bank,
            norms: Tensor::cat(&norms, 0).unsqueeze(0),
        })
    }
    pub fn retrieve(&self, x: &Tensor) -> Result<Tensor> {
        let (rows, d) = self.bank.size2()?;
        ensure!(x.size2()?.1 == d, "incompatible index dimensions");
        let mut results = Vec::new();
        let k = rows.min(8);
        let sum = |x: Tensor| x.sum_dim_intlist([1i64].as_slice(), true, Kind::Float);
        for query in x.split((8_388_608 / rows).clamp(1, 1024), 0) {
            let distances = ((&self.norms - query.matmul(&self.bank.transpose(0, 1)) * 2.)
                + sum(query.square()))
            .clamp_min(1e-8);
            let (scores, ids) = distances.topk(k, 1, false, true);
            let w = scores.reciprocal().square();
            let weights = &w / sum(w.shallow_clone());
            let neighbors = self.bank.index_select(0, &ids.view([-1])).view([-1, k, d]);
            results.push(sum(neighbors * weights.unsqueeze(-1)).squeeze_dim(1));
        }
        Ok(Tensor::cat(&results, 0))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_matches_and_small_lists() -> Result<()> {
        for n in [1, 4, 38, 39, 200] {
            let features = Tensor::arange(n * 4, (Kind::Float, Device::Cpu)).view([n, 4]);
            let idx = Index::build(&features, Algorithm::Auto)?;
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("v.index");
            idx.save(&path)?;
            let second = Index::load(&path)?;
            assert_eq!(second.len() as i64, n);
            let bank = StreamIndex::new(&second, Device::Cpu).unwrap();
            assert!(
                bank.retrieve(&features)?
                    .allclose(&features, 1e-5, 1e-5, false)
            );
            assert!(
                second
                    .retrieve(&features)?
                    .allclose(&features, 1e-5, 1e-5, false)
            );
        }
        Ok(())
    }
}
