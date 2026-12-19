use super::*;
use crate::model::frozen::Affine;

struct Conformer {
    norm: Affine,
    expand: Layer,
    depth: Layer,
    project: Layer,
}
pub struct Fcpe {
    mel: Mel,
    input: Layer,
    group: Affine,
    conv: Layer,
    blocks: Vec<Conformer>,
    norm: Affine,
    output: Layer,
    cents: Tensor,
}
impl Fcpe {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let mut w = frozen(path, device)?;
        let mut blocks = Vec::new();
        for i in 0..6 {
            let p = format!("net.encoder_layers.{i}.conformer.net");
            blocks.push(Conformer {
                norm: w.norm(&format!("{p}.0"), 1e-5)?,
                expand: w.layer(&format!("{p}.2"))?,
                depth: w.layer(&format!("{p}.4.conv"))?,
                project: w.layer(&format!("{p}.6"))?,
            })
        }
        Ok(Self {
            mel: Mel::pitch(device, false),
            input: w.layer("input_stack.0")?,
            group: w.norm("input_stack.1", 1e-5)?,
            conv: w.layer("input_stack.3")?,
            blocks,
            norm: w.norm("norm", 1e-5)?,
            output: w.layer("output_proj")?,
            cents: w.take("cent_table")?,
        })
    }
    pub fn infer(&self, audio: &[f32], threshold: f64) -> Result<Vec<f32>> {
        let _guard = tch::no_grad_guard();
        let wave = Tensor::from_slice(audio).unsqueeze(0);
        let mel = self.mel.log(&self.mel.magnitude(&wave, false, 1e-9));
        let mel = if mel.size()[2] < (audio.len() / 160 + 1) as i64 {
            mel.replication_pad1d([0, 1])
        } else {
            mel
        };
        let h = self.group.group(&self.input.apply(&mel), 4).leaky_relu();
        let mut x = self.conv.apply(&h).transpose(1, 2);
        for b in &self.blocks {
            let y = b.expand.apply(&b.norm.norm(&x).transpose(1, 2)).glu(1);
            let y = b.depth.conv(&y, 1, 15, 1, y.size()[1]).silu();
            x += b.project.apply(&y).transpose(1, 2);
        }
        let y = self.output.linear(&self.norm.norm(&x)).sigmoid();
        let (confidence, center) = y.max_dim(-1, true);
        let index = (center + Tensor::arange_start(-4, 5, (Kind::Int64, y.device()))).clamp(0, 359);
        let bins = self
            .cents
            .view([1, 1, -1])
            .expand_as(&y)
            .gather(-1, &index, false);
        let weights = y.gather(-1, &index, false);
        let sum = |x: Tensor| x.sum_dim_intlist([-1i64].as_slice(), true, Kind::Float);
        let cents = sum(&weights * bins) / sum(weights);
        // This contour is returned on the host. Do the final frequency
        // conversion there to avoid launching an NVRTC kernel per window.
        let cents = cents
            .masked_fill(&confidence.le(threshold), f64::NEG_INFINITY)
            .to_device(Device::Cpu);
        let pitch = (cents / 1200.).exp2() * 10.;
        Ok(Vec::try_from(pitch.view([-1]))?)
    }
}
