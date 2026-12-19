//! Wire format for the CPU IndexFlatL2 and IndexIVFFlat files used by RVC.
//! Deserialization is deliberately limited to flat float vectors, L2 metric,
//! a flat quantizer and in-memory array lists.
use super::{Bucket, Index};
use crate::settings;
use anyhow::{Context, Result, bail, ensure};
use byteorder::{LittleEndian as Le, ReadBytesExt, WriteBytesExt};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::Path;

fn tag(r: &mut impl Read) -> Result<[u8; 4]> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn size(r: &mut impl Read) -> Result<usize> {
    Ok(usize::try_from(r.read_u64::<Le>()?)?)
}
fn header(r: &mut impl Read) -> Result<([u8; 4], usize, usize)> {
    let kind = tag(r)?;
    let dim = r.read_u32::<Le>()? as usize;
    let n = size(r)?;
    let _ = (size(r)?, size(r)?);
    let trained = r.read_u8()?;
    let metric = r.read_u32::<Le>()?;
    ensure!(
        (1..=4096).contains(&dim) && n > 0 && n <= 50_000_000,
        "invalid index dimensions"
    );
    ensure!(
        trained == 1 && metric == 1,
        "only trained L2 indexes are supported"
    );
    Ok((kind, dim, n))
}
fn floats(r: &mut BufReader<File>, count: usize, end: u64) -> Result<Vec<f32>> {
    ensure!(
        count <= 1_073_741_824 && (count as u64) * 4 <= end.saturating_sub(r.stream_position()?),
        "truncated or oversized feature index"
    );
    let mut x = vec![0f32; count];
    r.read_f32_into::<Le>(&mut x)?;
    ensure!(x.iter().all(|v| v.is_finite()), "non-finite index values");
    Ok(x)
}
fn write_header(w: &mut impl Write, tag: &[u8; 4], dim: usize, n: usize) -> Result<()> {
    w.write_all(tag)?;
    w.write_u32::<Le>(dim as u32)?;
    for v in [n, 1 << 20, 1 << 20] {
        w.write_u64::<Le>(v as u64)?
    }
    w.write_u8(1)?;
    w.write_u32::<Le>(1)?;
    Ok(())
}
fn write_floats(w: &mut impl Write, values: &[f32]) -> Result<()> {
    for &v in values {
        w.write_f32::<Le>(v)?;
    }
    Ok(())
}
fn flat(w: &mut impl Write, dim: usize, values: &[f32]) -> Result<()> {
    write_header(w, b"IxF2", dim, values.len() / dim)?;
    w.write_u64::<Le>(values.len() as u64)?;
    write_floats(w, values)
}
impl Index {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening index {}", path.display()))?;
        let end = file.metadata()?.len();
        let mut r = BufReader::new(file);
        let (kind, dim, n) = header(&mut r)?;
        ensure!(dim * n <= 1_073_741_824, "feature index exceeds 4 GiB");
        if &kind == b"IxF2" {
            ensure!(size(&mut r)? == dim * n, "flat index length mismatch");
            let vectors = floats(&mut r, n * dim, end)?;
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
        ensure!(
            &kind == b"IwFl",
            "unsupported FAISS index type {:?}; expected FlatL2 or IVFFlat",
            String::from_utf8_lossy(&kind)
        );
        let lists = size(&mut r)?;
        let probes = size(&mut r)?;
        ensure!(
            lists <= 1_000_000 && lists > 0 && probes > 0,
            "invalid IVF partition count"
        );
        let (qkind, qdim, qn) = header(&mut r)?;
        ensure!(
            &qkind == b"IxF2" && qdim == dim && qn == lists && size(&mut r)? == dim * lists,
            "invalid IVF quantizer"
        );
        let centers = floats(&mut r, dim * lists, end)?;
        let map = r.read_u8()?;
        let direct = size(&mut r)?;
        ensure!(map <= 1 && direct <= n, "unsupported IVF direct map");
        r.seek_relative((direct * 8) as i64)?;
        ensure!(
            &tag(&mut r)? == b"ilar" && size(&mut r)? == lists && size(&mut r)? == dim * 4,
            "expected IVF float array lists"
        );
        let encoding = tag(&mut r)?;
        let count = size(&mut r)?;
        let mut counts = vec![0usize; lists];
        match &encoding {
            b"full" => {
                ensure!(count == lists, "wrong number of IVF lists");
                for v in &mut counts {
                    *v = size(&mut r)?;
                }
            }
            b"sprs" => {
                ensure!(
                    count <= 2 * lists && count % 2 == 0,
                    "invalid sparse list count"
                );
                for _ in 0..count / 2 {
                    let i = size(&mut r)?;
                    ensure!(i < lists, "invalid IVF list");
                    counts[i] = size(&mut r)?;
                }
            }
            _ => bail!("unsupported IVF list encoding"),
        }
        ensure!(
            counts.iter().try_fold(0usize, |x, &y| x.checked_add(y)) == Some(n),
            "IVF row count mismatch"
        );
        let mut buckets = Vec::with_capacity(lists);
        for rows in counts {
            let vectors = floats(&mut r, rows * dim, end)?;
            let mut ids = vec![0u64; rows];
            r.read_u64_into::<Le>(&mut ids)?;
            buckets.push(Bucket { vectors, ids });
        }
        Ok(Self {
            prepared: Default::default(),
            dim,
            centers,
            buckets,
            probes: probes.min(lists),
        })
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut tmp = tempfile::NamedTempFile::new_in(settings::parent(path)?)?;
        let mut w = BufWriter::new(tmp.as_file_mut());
        if self.centers.is_empty() {
            flat(&mut w, self.dim, &self.buckets[0].vectors)?;
        } else {
            write_header(&mut w, b"IwFl", self.dim, self.len())?;
            let k = self.buckets.len() as u64;
            w.write_u64::<Le>(k)?;
            w.write_u64::<Le>(self.probes as u64)?;
            flat(&mut w, self.dim, &self.centers)?;
            w.write_u8(0)?;
            w.write_u64::<Le>(0)?;
            w.write_all(b"ilar")?;
            w.write_u64::<Le>(k)?;
            w.write_u64::<Le>((self.dim * 4) as u64)?;
            w.write_all(b"full")?;
            w.write_u64::<Le>(k)?;
            for list in &self.buckets {
                w.write_u64::<Le>(list.ids.len() as u64)?;
            }
            for list in &self.buckets {
                write_floats(&mut w, &list.vectors)?;
                for &id in &list.ids {
                    w.write_u64::<Le>(id)?;
                }
            }
        }
        w.flush()?;
        drop(w);
        tmp.persist(path)?;
        Ok(())
    }
}
