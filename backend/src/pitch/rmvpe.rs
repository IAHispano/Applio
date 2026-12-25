use super::*;
use crate::model::frozen::BatchNorm;

struct Block {
    one: Layer,
    b1: BatchNorm,
    two: Layer,
    b2: BatchNorm,
    shortcut: Option<Layer>,
}
fn conv(l: &Layer, x: &Tensor, pad: i64) -> Tensor {
    x.conv2d(&l.weight, l.bias.as_ref(), 1, pad, 1, 1)
}
struct Stack(Vec<Block>);
impl Stack {
    fn new(w: &mut Frozen, p: &str) -> Result<Self> {
        let mut blocks = Vec::new();
        for i in 0..4 {
            let path = format!("{p}.{i}");
            let key = format!("{path}.shortcut");
            let shortcut = if w.values.contains_key(&format!("{key}.weight")) {
                Some(w.layer(&key)?)
            } else {
                None
            };
            blocks.push(Block {
                one: w.layer(&format!("{path}.conv.0"))?,
                b1: w.bn(&format!("{path}.conv.1"), 1e-5)?,
                two: w.layer(&format!("{path}.conv.3"))?,
                b2: w.bn(&format!("{path}.conv.4"), 1e-5)?,
                shortcut,
            })
        }
        Ok(Self(blocks))
    }
    fn forward(&self, mut x: Tensor) -> Tensor {
        for block in &self.0 {
            let h = block.b1.norm(&conv(&block.one, &x, 1)).relu();
            let y = block.b2.norm(&conv(&block.two, &h, 1)).relu();
            x = y + match &block.shortcut {
                Some(l) => conv(l, &x, 0),
                None => x,
            };
        }
        x
    }
}
struct Up {
    transpose: Layer,
    bn: BatchNorm,
    stack: Stack,
}
pub struct Rmvpe {
    graph: Option<std::cell::RefCell<crate::runtime::graph::Replay>>,
    mel: Mel,
    input: BatchNorm,
    enc: Vec<Stack>,
    mid: Vec<Stack>,
    dec: Vec<Up>,
    cnn: Layer,
    gru: Vec<Tensor>,
    out: Layer,
    device: Device,
}

impl Rmvpe {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let mut w = frozen(path, device)?;
        let enc = (0..5)
            .map(|i| Stack::new(&mut w, &format!("unet.encoder.layers.{i}.conv")))
            .collect::<Result<_>>()?;
        let mid = (0..4)
            .map(|i| Stack::new(&mut w, &format!("unet.intermediate.layers.{i}.conv")))
            .collect::<Result<_>>()?;
        let mut dec = Vec::new();
        for i in 0..5 {
            let p = format!("unet.decoder.layers.{i}");
            dec.push(Up {
                transpose: w.layer(&format!("{p}.conv1.0"))?,
                bn: w.bn(&format!("{p}.conv1.1"), 1e-5)?,
                stack: Stack::new(&mut w, &format!("{p}.conv2"))?,
            })
        }
        let mut gru = Vec::new();
        for direction in ["", "_reverse"] {
            for key in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"] {
                gru.push(w.take(&format!("fc.0.gru.{key}_l0{direction}"))?);
            }
        }
        // cuDNN can reuse a packed bidirectional GRU instead of compacting it
        // on every window. The parameter views own the resulting storage.
        if crate::runtime::nvidia(device) && Tensor::internal_use_cudnn_rnn_flatten_weight() {
            let _packed = Tensor::f_internal_cudnn_rnn_flatten_weight(
                &gru,
                4,
                gru[0].size()[1],
                3,
                gru[1].size()[1],
                0,
                1,
                true,
                true,
            )?;
        }
        Ok(Self {
            graph: None,
            device,
            mel: Mel::pitch(device, true),
            input: w.bn("unet.encoder.bn", 1e-5)?,
            enc,
            mid,
            dec,
            cnn: w.layer("cnn")?,
            gru,
            out: w.layer("fc.1")?,
        })
    }
    pub(super) fn enable_replay(&mut self) {
        self.graph = Some(Default::default());
    }
    fn salience(&self, mel: &Tensor) -> Tensor {
        let mut x = self.input.norm(&mel.transpose(1, 2).unsqueeze(1));
        let mut skips = Vec::new();
        for stage in &self.enc {
            let skip = stage.forward(x);
            x = skip.avg_pool2d([2, 2], [2, 2], [0, 0], false, true, None);
            skips.push(skip);
        }
        for stage in &self.mid {
            x = stage.forward(x)
        }
        for (stage, skip) in self.dec.iter().zip(skips.into_iter().rev()) {
            let h = x.conv_transpose2d(&stage.transpose.weight, None::<&Tensor>, 2, 1, 1, 1, 1);
            x = stage
                .stack
                .forward(Tensor::cat(&[stage.bn.norm(&h).relu(), skip], 1));
        }
        let x = conv(&self.cnn, &x, 1).transpose(1, 2).flatten(2, 3);
        let hx = Tensor::zeros([2, 1, 256], (Kind::Float, self.device));
        let (output, _) = x.gru(&hx, &self.gru, true, 1, 0., false, true, true);
        self.out.linear(&output).sigmoid()
    }
    pub fn infer(&self, audio: &[f32], threshold: f32) -> Result<Vec<f32>> {
        Ok(self.infer_with_conf(audio, threshold)?.0)
    }

    pub fn infer_with_conf(&self, audio: &[f32], threshold: f32) -> Result<(Vec<f32>, Vec<f32>)> {
        let _guard = tch::no_grad_guard();
        let audio = Tensor::from_slice(audio).unsqueeze(0);
        let mel = self.mel.log(&self.mel.magnitude(&audio, true, 0.));
        let n = mel.size()[2];
        let pad = (32 - n % 32) % 32;
        let mel = if pad < n {
            mel.reflection_pad1d([0, pad])
        } else {
            mel.replication_pad1d([0, pad])
        };
        let salience = if let Some(graph) = &self.graph {
            graph
                .borrow_mut()
                .run(&[&mel], |x| Ok(self.salience(x[0])))?
        } else {
            self.salience(&mel)
        }
        .narrow(1, 0, n);
        let values = Vec::<f32>::try_from(salience.view([-1]).to_device(Device::Cpu))?;
        let mut f0 = Vec::with_capacity(values.len() / 360);
        let mut conf = Vec::with_capacity(values.len() / 360);
        for row in values.as_chunks::<360>().0 {
            let (idx, &peak) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            conf.push(peak);
            if peak <= threshold {
                f0.push(0.);
                continue;
            }
            let mut weight = 0.;
            let mut sum = 0.;
            for (i, &w) in row
                .iter()
                .enumerate()
                .take(idx + 5)
                .skip(idx.saturating_sub(4))
            {
                weight += w as f64;
                sum += w as f64 * (20. * i as f64 + 1_997.379_408_437_619);
            }
            f0.push((10. * (sum / weight / 1200.).exp2()) as f32);
        }
        Ok((f0, conf))
    }
}
