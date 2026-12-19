use super::*;
use crate::model::frozen::BatchNorm;

pub struct Crepe {
    blocks: Vec<(Layer, BatchNorm)>,
    classifier: Layer,
    device: Device,
}
impl Crepe {
    pub fn load(dir: &Path, tiny: bool, device: Device) -> Result<Self> {
        let path = crate::resources::crepe(dir, tiny)?;
        let mut w = frozen(&path, device)?;
        let mut blocks = Vec::new();
        for i in 1..=6 {
            blocks.push((
                w.layer(&format!("conv{i}"))?,
                w.bn(&format!("conv{i}_BN"), 0.0010000000474974513)?,
            ));
        }
        Ok(Self {
            blocks,
            classifier: w.layer("classifier")?,
            device,
        })
    }
    pub fn logits(&self, audio: &[f32]) -> Tensor {
        let _guard = tch::no_grad_guard();
        let frames = Tensor::from_slice(audio)
            .constant_pad_nd([512, 512])
            .unfold(0, 1024, 160);
        let mut batches = Vec::new();
        for batch in frames.split(512, 0) {
            let mut x = batch.contiguous().to_device(self.device);
            x = &x - x.mean_dim([1i64].as_slice(), true, Kind::Float);
            x = &x / x.std_dim([1i64].as_slice(), true, true).clamp_min(1e-10);
            x = x.unsqueeze(1).unsqueeze(-1);
            for (i, (l, bn)) in self.blocks.iter().enumerate() {
                let (left, right, stride) = if i == 0 { (254, 254, 4) } else { (31, 32, 1) };
                x = x.constant_pad_nd([0, 0, left, right]).conv2d(
                    &l.weight,
                    l.bias.as_ref(),
                    [stride, 1],
                    0,
                    1,
                    1,
                );
                x = bn
                    .norm(&x.relu())
                    .max_pool2d([2, 1], [2, 1], [0, 0], [1, 1], false);
            }
            batches.push(
                self.classifier
                    .linear(&x.transpose(1, 2).flatten(1, -1))
                    .sigmoid()
                    .to_device(Device::Cpu),
            )
        }
        Tensor::cat(&batches, 0)
    }
    pub fn infer(&self, audio: &[f32]) -> Result<Vec<f32>> {
        let logits = Vec::<f32>::try_from(self.logits(audio).view([-1]))?;
        let mut hz = Vec::new();
        let mut confidence = Vec::new();
        let n = logits.len() / 360;
        // A triangular dither over one CREPE pitch bin avoids quantization.
        let noise = Tensor::rand([2, n as i64], (Kind::Float, Device::Cpu));
        let noise = Vec::<f32>::try_from((noise.select(0, 0) - noise.select(0, 1)) * 20.)?;
        for chunk in logits.chunks(512 * 360) {
            for (bin, row) in viterbi(chunk).into_iter().zip(chunk.as_chunks::<360>().0) {
                confidence.push(row[bin]);
                let cents = bin as f32 * 20. + 1997.3794 + noise[hz.len()];
                hz.push(10. * (cents / 1200.).exp2());
            }
        }
        Ok((0..n)
            .map(|i| {
                let range = i.saturating_sub(1)..(i + 2).min(n);
                let mut probs = confidence[range.clone()].to_vec();
                probs.sort_by(f32::total_cmp);
                if probs[(probs.len() - 1) / 2] < 0.1 {
                    0.
                } else {
                    hz[range].iter().sum::<f32>() / probs.len() as f32
                }
            })
            .collect())
    }
}

// Viterbi in log space. At 50–1100 Hz the permitted states are all away
// from the 360-bin edges, so transition normalization is constant. The
// softmax normalizer is also shared by all paths at a given frame.
fn viterbi(logits: &[f32]) -> Vec<usize> {
    const MIN: usize = 39;
    const MAX: usize = 308;
    let n = logits.len() / 360;
    let mut scores = [f64::NEG_INFINITY; MAX];
    let mut back = vec![[0u16; MAX]; n];
    let transitions: [f64; 12] = std::array::from_fn(|i| ((12 - i) as f64).ln());
    for (i, row) in logits.as_chunks::<360>().0.iter().enumerate() {
        let prev = scores;
        for j in MIN..MAX {
            let mut best = if i == 0 { 0. } else { f64::NEG_INFINITY };
            if i > 0 {
                for k in (j - 11).max(MIN)..(j + 12).min(MAX) {
                    let score = prev[k] + transitions[j.abs_diff(k)];
                    if score > best {
                        back[i][j] = k as u16;
                        best = score
                    }
                }
            }
            scores[j] = row[j] as f64 + best;
        }
    }
    let mut state = (MIN..MAX)
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap();
    let mut path = vec![0; n];
    for i in (0..n).rev() {
        path[i] = state;
        state = back[i][state] as usize
    }
    path
}
