//! ONNX Runtime adapter for full RVC models.
mod decoder;
pub use decoder::Hybrid;
mod encoder;
mod export;
mod graph;
mod proto;
mod vocoder;
use anyhow::{Context, Result, bail, ensure};
pub use export::export;
use ort::{
    session::Session,
    value::{DynValue, Tensor as OrtTensor},
};
use serde_json::Value;
use std::path::Path;
use tch::{Device, Tensor};

pub struct Onnx {
    session: Session,
    pub metadata: Value,
    pub f0: bool,
    pub rate: u32,
    pub v1: bool,
}
impl Onnx {
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let session = crate::runtime::ort_session(path, device)?;
        let metadata: Value = serde_json::from_str(
            &session
                .metadata()?
                .custom("model_info")
                .context("ONNX file lacks Applio model_info metadata")?,
        )?;
        let rate = crate::model::sample_rate(&metadata["sr"])?;
        ensure!((8000..=96000).contains(&rate), "invalid ONNX sample rate");
        ensure!(
            session.inputs().iter().any(|i| i.name() == "phone"),
            "decoder-only ONNX graph. Use the original voice checkpoint with --inference-engine onnx"
        );
        let f0 = session.inputs().iter().any(|i| i.name() == "pitch");
        let v1 = metadata["version"] == "v1";
        Ok(Self {
            session,
            metadata,
            f0,
            rate: rate as u32,
            v1,
        })
    }
    pub fn infer(
        &mut self,
        phone: &Tensor,
        coarse: Option<&Tensor>,
        hz: Option<&Tensor>,
        sid: i64,
        skip: i64,
    ) -> Result<Tensor> {
        let (b, n, d) = phone.size3()?;
        ensure!(
            b == 1 && (0..n).contains(&skip) && sid >= 0,
            "invalid ONNX input"
        );
        let mut inputs = Vec::<(String, DynValue)>::new();
        for input in self.session.inputs() {
            let name = input.name();
            let value = match name {
                "phone" => OrtTensor::from_array((
                    [1, n, d],
                    Vec::<f32>::try_from(phone.to_device(Device::Cpu).flatten(0, -1))?,
                ))?
                .into_dyn(),
                "phone_lengths" => OrtTensor::from_array(([1], vec![n]))?.into_dyn(),
                "sid" | "ds" => OrtTensor::from_array(([1], vec![sid]))?.into_dyn(),
                "rate" => {
                    OrtTensor::from_array(([1], vec![1f32 - skip as f32 / n as f32]))?.into_dyn()
                }
                "pitch" => OrtTensor::from_array((
                    [1, n],
                    Vec::<i64>::try_from(
                        coarse
                            .context("pitch required")?
                            .to_device(Device::Cpu)
                            .flatten(0, -1),
                    )?,
                ))?
                .into_dyn(),
                "nsff0" | "pitchf" => OrtTensor::from_array((
                    [1, n],
                    Vec::<f32>::try_from(
                        hz.context("pitch required")?
                            .to_device(Device::Cpu)
                            .flatten(0, -1),
                    )?,
                ))?
                .into_dyn(),
                _ => bail!("unknown ONNX input {name}"),
            };
            inputs.push((name.to_owned(), value));
        }
        let outputs = self.session.run(inputs)?;
        let output = outputs.get("audio").context("missing audio output")?;
        let data = if let Ok((_, samples)) = output.try_extract_tensor::<f32>() {
            Tensor::from_slice(samples)
        } else {
            Tensor::from_slice(output.try_extract_tensor::<half::f16>()?.1)
                .to_kind(tch::Kind::Float)
        };
        Ok(data.view([1, 1, -1]))
    }
}
