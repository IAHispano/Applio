//! Optional hybrid inference. The text encoder, inverse flow and harmonic
//! source remain native tensors. Only the convolutional decoder runs in ORT.
use crate::{
    model::{Decoder, Synthesizer, Vocoder},
    resources, runtime, settings,
};
use anyhow::{Context, Result, bail, ensure};
use ort::{
    session::Session,
    value::{DynValue, Tensor as OrtTensor},
};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tch::{Device, Kind, Tensor};

pub struct Hybrid {
    pub network: Synthesizer,
    session: Session,
    half: bool,
}

fn validated(path: &Path, net: &Synthesizer, digest: &str, precision: &str) -> Result<bool> {
    let meta = settings::read_object(&path.with_extension("onnx.json"))?;
    ensure!(
        meta["schema"] == 1
            && meta["export_version"] == 1
            && meta["checkpoint_sha256"] == digest
            && meta["upsample_factor"] == net.config.hop()
            && meta["latent_channels"] == net.config.model.inter_channels
            && meta["speaker_channels"] == net.config.model.gin_channels,
        "decoder manifest does not match the voice model"
    );
    let dtype = meta["precision"]
        .as_str()
        .context("missing decoder precision")?;
    ensure!(
        matches!(dtype, "float16" | "float32") && (precision == "auto" || precision == dtype),
        "incompatible decoder precision"
    );
    ensure!(
        resources::sha256(path)? == meta["onnx_sha256"],
        "invalid decoder checksum"
    );
    Ok(dtype == "float16")
}

impl Hybrid {
    pub fn load(
        checkpoint: &Path,
        device: Device,
        requested: &str,
        precision: &str,
    ) -> Result<Self> {
        let digest = resources::sha256(checkpoint)?;
        let network = Synthesizer::load(checkpoint, device)?;
        ensure!(
            network.config.vocoder == Vocoder::Hifi && network.config.f0,
            "hybrid decoding requires pitch-guided HiFi-GAN. For other voices export a full ONNX model and use that file directly"
        );
        let (path, half) = if requested.eq_ignore_ascii_case("auto") {
            let precision = match precision {
                "auto" if runtime::nvidia(device) => "float16",
                "auto" => "float32",
                "float32" | "float16" => precision,
                _ => bail!("unsupported ONNX precision {precision}"),
            };
            let dir = std::env::var_os("APPLIO_ONNX_CACHE_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    checkpoint
                        .parent()
                        .unwrap_or(Path::new("."))
                        .join(".onnx-cache")
                });
            fs::create_dir_all(&dir)?;
            let path = dir.join(format!("{digest}.v1.{precision}.onnx"));
            let lock = fs::File::options()
                .create(true)
                .truncate(false)
                .write(true)
                .open(path.with_extension("lock"))?;
            lock.lock()?;
            if validated(&path, &network, &digest, precision).is_err() {
                eprintln!("Exporting {precision} ONNX decoder to {}", path.display());
                super::export(checkpoint, &path, precision == "float16", true)?;
                validated(&path, &network, &digest, precision)?;
            }
            (path, precision == "float16")
        } else {
            let path = PathBuf::from(requested);
            let half = validated(&path, &network, &digest, precision)?;
            (path, half)
        };
        ensure!(
            resources::sha256(checkpoint)? == digest,
            "voice checkpoint changed during decoder setup"
        );
        let session = runtime::ort_session(&path, device)?;
        ensure!(
            session
                .inputs()
                .iter()
                .map(|x| x.name())
                .eq(["latent", "source", "speaker"]),
            "unexpected ONNX decoder inputs"
        );
        Ok(Self {
            network,
            session,
            half,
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
        let _guard = tch::no_grad_guard();
        let (latent, pitch, speaker) = self.network.latent(phone, coarse, hz, sid, skip)?;
        let Decoder::Hifi(hifi) = &self.network.decoder else {
            bail!("invalid decoder type")
        };
        let source = hifi
            .excitation(pitch.as_ref())
            .context("decoder requires pitch guidance")?;
        let input = |x: Tensor| -> Result<DynValue> {
            let shape = x.size();
            let cpu = x.to_device(Device::Cpu).flatten(0, -1);
            Ok(if self.half {
                OrtTensor::from_array((shape, Vec::<half::f16>::try_from(cpu)?))?.into_dyn()
            } else {
                OrtTensor::from_array((shape, Vec::<f32>::try_from(cpu)?))?.into_dyn()
            })
        };
        let outputs=self.session.run(ort::inputs!["latent"=>input(latent)?,"source"=>input(source)?,"speaker"=>input(speaker)?])?;
        let audio = outputs.get("audio").context("missing audio output")?;
        let data = if self.half {
            Tensor::from_slice(audio.try_extract_tensor::<half::f16>()?.1).to_kind(Kind::Float)
        } else {
            Tensor::from_slice(audio.try_extract_tensor::<f32>()?.1)
        };
        Ok(data.view([1, 1, -1]))
    }
}
