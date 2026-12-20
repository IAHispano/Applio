//! Native audio I/O. Callbacks only transfer samples through bounded
//! single-producer/single-consumer queues. All inference runs off-thread.
use super::StreamOptions;
use crate::audio::{Quality, Resampler};
use anyhow::{Context, Result, bail, ensure};
use cpal::{
    Device, FromSample, SampleFormat, SizedSample, StreamConfig, SupportedStreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use rtrb::{Consumer, Producer, RingBuffer};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::mpsc::{self, Receiver, Sender};

#[derive(Default, Debug, Clone, Deserialize, clap::Args)]
#[serde(default)]
pub struct Selection {
    #[arg(long = "input-device")]
    pub input_device_id: Option<usize>,
    #[arg(long = "output-device")]
    pub output_device_id: Option<usize>,
    #[arg(long = "monitor-device")]
    pub output_monitor_id: Option<usize>,
    #[arg(long = "input-channel", allow_negative_numbers = true)]
    pub asio_input_channel: Option<i32>,
    #[arg(long = "output-channel", allow_negative_numbers = true)]
    pub asio_output_channel: Option<i32>,
    #[arg(long = "monitor-channel", allow_negative_numbers = true)]
    pub asio_output_monitor_channel: Option<i32>,
    #[arg(long = "output-stereo")]
    pub asio_output_stereo: bool,
}

fn devices() -> Result<Vec<(String, Device)>> {
    let mut list = Vec::new();
    for id in cpal::available_hosts() {
        let host = cpal::host_from_id(id)?;
        match host.devices() {
            Ok(devices) => list.extend(devices.map(|d| (id.name().to_owned(), d))),
            Err(e) => eprintln!("Audio device enumeration: {e}"),
        }
    }
    Ok(list)
}
pub fn list() -> Result<Value> {
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for (index, (host, dev)) in devices()?.into_iter().enumerate() {
        let name = dev.name().unwrap_or_else(|_| format!("Audio {index}"));
        let input = dev.default_input_config().ok();
        let output = dev.default_output_config().ok();
        let desc = |cfg: &SupportedStreamConfig| {
            json!({
                "index":index,"host_api":host,"name":name,
                "max_input_channels":input.as_ref().map_or(0,SupportedStreamConfig::channels),
                "max_output_channels":output.as_ref().map_or(0,SupportedStreamConfig::channels),
                "default_samplerate":cfg.sample_rate().0
            })
        };
        if let Some(c) = &input {
            inputs.push(desc(c));
        }
        if let Some(c) = &output {
            outputs.push(desc(c));
        }
    }
    Ok(json!({"inputs":inputs,"outputs":outputs}))
}

fn choose(dev: &Device, input: bool, rate: u32) -> Result<SupportedStreamConfig> {
    let default = if input {
        dev.default_input_config()?
    } else {
        dev.default_output_config()?
    };
    if default.sample_rate().0 == rate {
        return Ok(default);
    }
    let ranges: Vec<_> = if input {
        dev.supported_input_configs()?.collect()
    } else {
        dev.supported_output_configs()?.collect()
    };
    let selected = ranges
        .into_iter()
        .filter(|r| r.min_sample_rate().0 <= rate && r.max_sample_rate().0 >= rate)
        .min_by_key(|r| {
            (
                r.sample_format() != default.sample_format(),
                r.channels().abs_diff(default.channels()),
            )
        });
    Ok(selected
        .map(|s| s.with_sample_rate(cpal::SampleRate(rate)))
        .unwrap_or(default))
}

fn channel(selected: Option<i32>, channels: u16) -> Result<Option<usize>> {
    let index = selected.filter(|&x| x >= 0).map(|x| x as usize);
    ensure!(
        index.is_none_or(|i| i < channels as usize),
        "selected channel exceeds available channel count"
    );
    Ok(index)
}

fn capture<T: SizedSample>(
    dev: &Device,
    cfg: &StreamConfig,
    mut input: Producer<f32>,
    selected: Option<usize>,
    errors: Sender<String>,
) -> Result<cpal::Stream>
where
    f32: FromSample<T>,
{
    let channels = cfg.channels as usize;
    Ok(dev.build_input_stream(
        cfg,
        move |samples: &[T], _| {
            for frame in samples.chunks_exact(channels) {
                let sample = if let Some(i) = selected {
                    frame[i].to_sample::<f32>()
                } else {
                    frame.iter().map(|&s| s.to_sample::<f32>()).sum::<f32>() / channels as f32
                };
                let _ = input.push(sample);
            }
        },
        move |err| {
            let _ = errors.send(err.to_string());
        },
        None,
    )?)
}

fn play<T: SizedSample + FromSample<f32>>(
    dev: &Device,
    cfg: &StreamConfig,
    mut output: Consumer<f32>,
    selected: Option<usize>,
    stereo: bool,
    errors: Sender<String>,
) -> Result<cpal::Stream> {
    let channels = cfg.channels as usize;
    Ok(dev.build_output_stream(
        cfg,
        move |samples: &mut [T], _| {
            for frame in samples.chunks_exact_mut(channels) {
                let next = T::from_sample(output.pop().unwrap_or_default().clamp(-1., 1.));
                if let Some(i) = selected {
                    frame.fill(T::EQUILIBRIUM);
                    frame[i] = next;
                    if stereo && i + 1 < channels {
                        frame[i + 1] = next;
                    }
                } else {
                    frame.fill(next);
                }
            }
        },
        move |err| {
            let _ = errors.send(err.to_string());
        },
        None,
    )?)
}
macro_rules! by_format {
    ($format:expr,$method:ident,$($arg:expr),+) => {
        match $format{
            SampleFormat::F32=>$method::<f32>($($arg),+),
            SampleFormat::F64=>$method::<f64>($($arg),+),
            SampleFormat::I8=>$method::<i8>($($arg),+),
            SampleFormat::I16=>$method::<i16>($($arg),+),
            SampleFormat::I24=>$method::<cpal::I24>($($arg),+),
            SampleFormat::I32=>$method::<i32>($($arg),+),
            SampleFormat::I64=>$method::<i64>($($arg),+),
            SampleFormat::U8=>$method::<u8>($($arg),+),
            SampleFormat::U16=>$method::<u16>($($arg),+),
            SampleFormat::U32=>$method::<u32>($($arg),+),
            SampleFormat::U64=>$method::<u64>($($arg),+),
            _=>bail!("unsupported device sample format"),
        }
    }
}
struct Output {
    _stream: cpal::Stream,
    queue: Producer<f32>,
    resample: Option<Resampler>,
}
impl Output {
    fn new(
        device: &Device,
        rate: u32,
        selected: Option<i32>,
        stereo: bool,
        errors: Sender<String>,
    ) -> Result<Self> {
        let cfg = choose(device, false, rate)?;
        let channel = channel(selected, cfg.channels())?;
        let (queue, consumer) = RingBuffer::new(cfg.sample_rate().0 as usize * 2);
        let stream = by_format!(
            cfg.sample_format(),
            play,
            device,
            &cfg.config(),
            consumer,
            channel,
            stereo,
            errors
        )?;
        stream.play()?;
        Ok(Self {
            _stream: stream,
            queue,
            resample: (rate != cfg.sample_rate().0)
                .then(|| Resampler::new(rate, cfg.sample_rate().0, Quality::Realtime)),
        })
    }
    fn send(&mut self, block: &[f32], gain: f32) {
        let resampled = self.resample.as_ref().map(|r| r.process(block));
        let samples = resampled.as_deref().unwrap_or(block);
        enqueue(&mut self.queue, samples, gain);
    }
}

fn enqueue(queue: &mut Producer<f32>, samples: &[f32], gain: f32) {
    // Drop an entire block if playback has stalled. Never enqueue a
    // partial block and never wait in a callback for the model.
    if gain == 1. {
        let _ = queue.push_entire_slice(samples);
    } else if let Ok(mut chunk) = queue.write_chunk(samples.len()) {
        let (a, b) = chunk.as_mut_slices();
        for (dest, sample) in a.iter_mut().chain(b).zip(samples) {
            *dest = sample * gain;
        }
        chunk.commit_all();
    }
}

pub struct Devices {
    _stream: cpal::Stream,
    input: Consumer<f32>,
    frames: usize,
    resample: Resampler,
    output: Output,
    monitor: Option<Output>,
    errors: Receiver<String>,
}
impl Devices {
    pub fn open(selection: &Selection, config: &StreamOptions) -> Result<Self> {
        let list = devices()?;
        let select = |idx: Option<usize>, input: bool| -> Result<Device> {
            if let Some(i) = idx {
                return list
                    .get(i)
                    .map(|(_, d)| d.clone())
                    .context("device index out of range");
            }
            let host = cpal::default_host();
            if input {
                host.default_input_device()
            } else {
                host.default_output_device()
            }
            .context("no default audio device")
        };
        let input_device = select(selection.input_device_id, true)?;
        let output_device = select(selection.output_device_id, false)?;
        let rate = config.audio_sample_rate;
        let cfg = choose(&input_device, true, rate)?;
        let ch = channel(selection.asio_input_channel, cfg.channels())?;
        let frames =
            (config.block_frame * cfg.sample_rate().0 as usize + rate as usize / 2) / rate as usize;
        let (producer, input) = RingBuffer::new(frames * 3);
        let (tx, errors) = mpsc::channel();
        let stream = by_format!(
            cfg.sample_format(),
            capture,
            &input_device,
            &cfg.config(),
            producer,
            ch,
            tx.clone()
        )?;
        let output = Output::new(
            &output_device,
            rate,
            selection.asio_output_channel,
            selection.asio_output_stereo,
            tx.clone(),
        )?;
        let monitor = selection
            .output_monitor_id
            .map(|i| {
                Output::new(
                    &select(Some(i), false)?,
                    rate,
                    selection.asio_output_monitor_channel,
                    selection.asio_output_stereo,
                    tx,
                )
            })
            .transpose()?;
        stream.play()?;
        Ok(Self {
            _stream: stream,
            input,
            frames,
            resample: Resampler::new(cfg.sample_rate().0, rate, Quality::Realtime),
            output,
            monitor,
            errors,
        })
    }
    pub fn read(&mut self, block: usize) -> Result<Option<Vec<f32>>> {
        if let Ok(e) = self.errors.try_recv() {
            bail!("audio stream error: {e}");
        }
        let ready = self.input.slots();
        if ready < self.frames {
            return Ok(None);
        }
        // Prefer recent input when the GPU falls behind.
        let stale = (ready / self.frames - 1) * self.frames;
        if stale > 0 {
            self.input.read_chunk(stale)?.commit_all();
        }
        let mut raw = vec![0.; self.frames];
        self.input.pop_entire_slice(&mut raw)?;
        if self.frames == block && self.resample.is_identity() {
            return Ok(Some(raw));
        }
        let mut x = self.resample.process(&raw);
        x.resize(block, 0.);
        Ok(Some(x))
    }
    pub fn write(&mut self, block: &[f32], cfg: &StreamOptions) {
        self.output.send(block, cfg.output_audio_gain);
        if let Some(monitor) = &mut self.monitor {
            monitor.send(block, cfg.monitor_audio_gain);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_wraps_and_drops_only_whole_blocks() {
        for gain in [1., 0.5] {
            let (mut output, mut input) = RingBuffer::new(4);
            enqueue(&mut output, &[1., 2., 3.], gain);
            enqueue(&mut output, &[4., 5.], gain);
            assert_eq!(input.slots(), 3);
            input.read_chunk(2).unwrap().commit_all();
            enqueue(&mut output, &[6., 7., 8.], gain);
            let mut block = [0.; 4];
            input.pop_entire_slice(&mut block).unwrap();
            assert_eq!(block, [3., 6., 7., 8.].map(|x| x * gain));
        }
    }
}
