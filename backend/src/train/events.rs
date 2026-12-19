//! TensorBoard-compatible Event protobufs in a checksummed TFRecord stream.
use super::{
    data::{Dataset, Hyper, Loader},
    network::Loss,
};
use crate::{model::Synthesizer, settings};
use anyhow::Result;
use prost::Message;
use std::{
    fs::File,
    io::{BufWriter, Cursor, Write},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
use tch::{Device, Kind, Tensor};

#[derive(Message)]
struct Event {
    #[prost(double, tag = "1")]
    wall_time: f64,
    #[prost(int64, tag = "2")]
    step: i64,
    #[prost(string, optional, tag = "3")]
    file_version: Option<String>,
    #[prost(message, optional, tag = "5")]
    summary: Option<Summary>,
}
#[derive(Message)]
struct Summary {
    #[prost(message, repeated, tag = "1")]
    value: Vec<Entry>,
}
#[derive(Message)]
struct Entry {
    #[prost(string, tag = "1")]
    tag: String,
    #[prost(float, optional, tag = "2")]
    simple_value: Option<f32>,
    #[prost(message, optional, tag = "4")]
    image: Option<Image>,
    #[prost(message, optional, tag = "6")]
    audio: Option<Audio>,
}
#[derive(Message)]
struct Image {
    #[prost(int32, tag = "1")]
    height: i32,
    #[prost(int32, tag = "2")]
    width: i32,
    #[prost(int32, tag = "3")]
    colorspace: i32,
    #[prost(bytes, tag = "4")]
    encoded_image_string: Vec<u8>,
}
#[derive(Message)]
struct Audio {
    #[prost(float, tag = "1")]
    sample_rate: f32,
    #[prost(int64, tag = "2")]
    num_channels: i64,
    #[prost(int64, tag = "3")]
    length_frames: i64,
    #[prost(bytes, tag = "4")]
    encoded_audio_string: Vec<u8>,
    #[prost(string, tag = "5")]
    content_type: String,
}

fn image(tag: &str, mel: Tensor) -> Result<Entry> {
    let (h, w) = mel.size2()?;
    let data = Vec::<f32>::try_from(mel.flip([0]).flatten(0, -1).to_device(Device::Cpu))?;
    let pixels = data
        .iter()
        .flat_map(|x| {
            let v = ((x + 11.5) / 13.).clamp(0., 1.);
            [
                (v * 470. - 90.).clamp(0., 255.) as u8,
                (v * v * v * 240.) as u8,
                ((v * 3.5).sin() * 140. + 38.) as u8,
            ]
        })
        .collect::<Vec<_>>();
    let mut buffer = Vec::new();
    let mut encoder = png::Encoder::new(&mut buffer, w as u32, h as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.write_header()?.write_image_data(&pixels)?;
    Ok(Entry {
        tag: tag.to_owned(),
        image: Some(Image {
            height: h as i32,
            width: w as i32,
            colorspace: 3,
            encoded_image_string: buffer,
        }),
        ..Default::default()
    })
}
fn audio(step: u64, rate: u32, wave: &Tensor) -> Result<Entry> {
    let mut buf = Cursor::new(Vec::new());
    let samples = Vec::<f32>::try_from(wave.to_device(Device::Cpu).flatten(0, -1))?;
    let mut wav = hound::WavWriter::new(
        &mut buf,
        hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for &s in &samples {
        wav.write_sample((s * 32768.) as i16)?;
    }
    wav.finalize()?;
    Ok(Entry {
        tag: format!("gen/audio_{step:07}"),
        audio: Some(Audio {
            sample_rate: rate as f32,
            num_channels: 1,
            length_frames: samples.len() as i64,
            encoded_audio_string: buf.into_inner(),
            content_type: "audio/wav".to_string(),
        }),
        ..Default::default()
    })
}
fn crc(data: &[u8]) -> [u8; 4] {
    crc32c::crc32c(data)
        .rotate_right(15)
        .wrapping_add(0xa282ead8)
        .to_le_bytes()
}
pub struct Events {
    writer: BufWriter<File>,
}
impl Events {
    pub fn new(dir: &Path) -> Result<Self> {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH)?;
        let path = dir.join(format!(
            "events.out.tfevents.{}.applio.{}.{}",
            ts.as_secs(),
            std::process::id(),
            ts.subsec_nanos()
        ));
        let mut events = Self {
            writer: BufWriter::new(File::create_new(path)?),
        };
        events.write(0, vec![])?;
        Ok(events)
    }
    fn write(&mut self, step: u64, entries: Vec<Entry>) -> Result<()> {
        let header = entries.is_empty();
        let data = Event {
            wall_time: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64(),
            step: step as i64,
            file_version: header.then(|| "brain.Event:2".to_string()),
            summary: (!header).then_some(Summary { value: entries }),
        }
        .encode_to_vec();
        let len = (data.len() as u64).to_le_bytes();
        for part in [&len[..], &crc(&len), &data, &crc(&data)] {
            self.writer.write_all(part)?
        }
        self.writer.flush()?;
        Ok(())
    }
    pub fn scalars(
        &mut self,
        step: u64,
        loss: Loss,
        lr: f64,
        g_norm: f64,
        d_norm: f64,
    ) -> Result<()> {
        self.write(
            step,
            [
                ("loss/g/total", loss.total()),
                ("loss/d/adv", loss.discriminator),
                ("learning_rate", lr),
                ("grad/norm_d", d_norm),
                ("grad/norm_g", g_norm),
                ("loss/g/adv", loss.adv),
                ("loss/g/fm", loss.fm),
                ("loss/g/mel", loss.mel),
                ("loss/g/kl", loss.kl),
            ]
            .into_iter()
            .map(|(tag, x)| Entry {
                tag: tag.to_owned(),
                simple_value: Some(x as f32),
                ..Default::default()
            })
            .collect(),
        )
    }
    pub fn preview(
        &mut self,
        step: u64,
        model: &Synthesizer,
        dataset: &Dataset,
        h: &Hyper,
        embedder: &str,
    ) -> Result<()> {
        let _guard = tch::no_grad_guard();
        let device = model.params["emb_g.weight"].device();
        let mut loader = Loader::new(h, device, false);
        let batch = loader.batch(dataset, &[0], h)?;
        let n = batch.lengths.int64_value(&[0]);
        let clip = |x: &Tensor| x.narrow(1, 0, n);
        let mut wave = model.infer(
            &clip(&batch.phone),
            Some(&clip(&batch.pitch)),
            Some(&clip(&batch.hz)),
            batch.speakers.int64_value(&[0]),
            0,
        )?;
        let mel = loader.mel.log(&batch.spec).squeeze_dim(0);
        let orig = mel.narrow(1, 0, n.min(h.train.segment_size / h.data.hop_length));
        let rendered = loader
            .mel
            .log(&loader.mel.magnitude(&wave.squeeze_dim(1), false, 1e-6))
            .squeeze_dim(0);
        let mut values = vec![
            image("slice/mel_org", orig)?,
            image(
                "slice/mel_gen",
                rendered.narrow(
                    1,
                    0,
                    rendered.size()[1].min(h.train.segment_size / h.data.hop_length),
                ),
            )?,
            image("all/mel", mel)?,
        ];
        if matches!(embedder, "contentvec" | "spin" | "spin-v2") {
            for root in [settings::logs()?, settings::fixtures()] {
                let root = root.join("reference");
                let path = root.join(embedder).join("feats.npy");
                if !path.exists()
                    || !root.join("pitch_coarse.npy").is_file()
                    || !root.join("pitch_fine.npy").is_file()
                {
                    continue;
                }
                let feats = Tensor::read_npy(path)?
                    .to_kind(Kind::Float)
                    .repeat_interleave_self_int(2, 0, None);
                let pitch = Tensor::read_npy(root.join("pitch_coarse.npy"))?.to_kind(Kind::Int64);
                let hz = Tensor::read_npy(root.join("pitch_fine.npy"))?.to_kind(Kind::Float);
                let len = feats.size()[0].min(pitch.size()[0]).min(hz.size()[0]);
                if feats.size().get(1) == Some(&h.model.text_enc_hidden_dim) && len > 0 {
                    let input = |x: Tensor| x.narrow(0, 0, len).unsqueeze(0).to_device(device);
                    wave =
                        model.infer(&input(feats), Some(&input(pitch)), Some(&input(hz)), 0, 0)?;
                }
                break;
            }
        }
        values.push(audio(step, h.data.sample_rate as u32, &wave)?);
        self.write(step, values)
    }
}
