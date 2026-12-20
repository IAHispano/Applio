use super::{Recording, Stream, StreamOptions};
use crate::{infer::Options, ipc};
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use tch::Device;

struct Driver {
    stream: Stream,
    params: Value,
    recorder: Option<Recording>,
    ms: f64,
}

// The Gradio slider uses zero for automatic sizing. Normalize only
// explicit changes so unrelated live controls keep the chosen size.
fn chunk_settings(params: &mut Value) {
    if params["block_frame"] == 0 {
        params["automatic_block_size"] = json!(true);
        params.as_object_mut().unwrap().remove("block_frame");
    } else if params.get("block_frame").is_some() && params.get("automatic_block_size").is_none() {
        params["automatic_block_size"] = json!(false);
    }
}

impl Driver {
    fn new(raw: &Value, device: Device) -> Result<Self> {
        let mut params = ipc::parameters(raw)?;
        chunk_settings(&mut params);
        let mut stream = Stream::new(
            serde_json::from_value(params.clone())?,
            serde_json::from_value(params.clone())?,
            device,
        )?;
        let ms = stream.warmup()?;
        params["block_frame"] = json!(stream.config.block_frame);
        let recorder = if params["record_audio"] == true {
            Some(Recording::new(
                &recording_path(&params)?,
                stream.config.audio_sample_rate,
            )?)
        } else {
            None
        };
        Ok(Self {
            stream,
            params,
            recorder,
            ms,
        })
    }
    fn ready(&self) -> Value {
        json!({"type":"stream_ready","block_frame":self.stream.config.block_frame,"warmup_ms":self.ms,"audio_sample_rate":self.stream.config.audio_sample_rate})
    }
    fn configure(&mut self, req: &Value, fixed: bool) -> Result<Value> {
        let mut next = self.params.clone();
        let mut changes = ipc::parameters(&req["changes"])?;
        if let Some(key) = req["key"].as_str() {
            let single = ipc::parameters(&json!({(key):req["value"]}))?;
            changes
                .as_object_mut()
                .unwrap()
                .extend(single.as_object().unwrap().clone());
        }
        chunk_settings(&mut changes);
        let options = serde_json::to_value(Options::default())?;
        let config = serde_json::to_value(StreamOptions::default())?;
        for (key, value) in changes.as_object().unwrap() {
            if matches!(
                key.as_str(),
                "clean_audio" | "clean_strength" | "post_process" | "pedalboard_kwargs" | "kwargs"
            ) {
                continue;
            }
            ensure!(
                options.get(key).is_some() || config.get(key).is_some(),
                "unknown realtime setting {key}"
            );
            next[key] = value.clone();
        }
        let mut cfg: StreamOptions = serde_json::from_value(next.clone())?;
        if cfg.automatic_block_size && changes.get("automatic_block_size").is_some() {
            cfg.block_frame = cfg.automatic_size(self.ms);
            next["block_frame"] = json!(cfg.block_frame);
        }
        ensure!(
            cfg.audio_sample_rate == self.stream.config.audio_sample_rate
                && (!fixed || cfg.block_frame == self.stream.config.block_frame),
            "restart the device to change its format"
        );
        self.stream
            .change(serde_json::from_value(next.clone())?, cfg)?;
        self.params = next;
        Ok(json!({"type":"config_applied","block_frame":self.stream.config.block_frame}))
    }
    fn finish_recording(&mut self) -> Result<Option<PathBuf>> {
        self.recorder.take().map(Recording::finish).transpose()
    }
    fn process(&mut self, x: &[f32]) -> Result<super::Block> {
        let block = self.stream.process(x)?;
        self.ms = block.latency_ms;
        if let Some(rec) = &mut self.recorder {
            rec.push(&block.audio)?;
        }
        Ok(block)
    }
    fn handle(&mut self, req: &Value, fixed: bool) -> Result<Value> {
        match req["command"].as_str().unwrap_or("configure") {
            "ping" => Ok(json!({"type":"pong"})),
            "configure" | "config" => self.configure(req, fixed),
            "record_start" => {
                ensure!(self.recorder.is_none(), "already recording");
                let path = recording_path(req)?;
                self.recorder = Some(Recording::new(&path, self.stream.config.audio_sample_rate)?);
                Ok(json!({"type":"recording","path":path}))
            }
            "record_stop" => Ok(json!({"type":"recorded","path":self.finish_recording()?})),
            "block" if !fixed => {
                let mut bytes = BASE64_STANDARD
                    .decode(req["audio"].as_str().context("missing base64 audio")?)?;
                // Browser worklets may still have the previous frame size queued
                // immediately after a configuration change.
                if req["pad_block"] == true && bytes.len().is_multiple_of(4) {
                    bytes.resize(self.stream.config.block_frame * 4, 0);
                }
                ensure!(
                    bytes.len() == self.stream.config.block_frame * 4,
                    "expected {} bytes of mono float32 audio",
                    self.stream.config.block_frame * 4
                );
                let x = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect::<Vec<_>>();
                let block = self.process(&x)?;
                let gain = self.stream.config.output_audio_gain;
                let data = block
                    .audio
                    .iter()
                    .flat_map(|x| (x * gain).to_le_bytes())
                    .collect::<Vec<_>>();
                Ok(
                    json!({"type":"audio","audio":BASE64_STANDARD.encode(data),"volume":block.volume,"latency_ms":block.latency_ms}),
                )
            }
            "reset" => {
                if let Some(seed) = req["seed"].as_i64() {
                    tch::manual_seed(seed);
                }
                self.stream.reset();
                Ok(self.ready())
            }
            "stop" | "shutdown" => Ok(json!({"type":"stopped","path":self.finish_recording()?})),
            other => bail!("unknown realtime request {other}"),
        }
    }
}

fn recording_path(req: &Value) -> Result<PathBuf> {
    let p = Path::new(
        req["record_audio_path"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("assets/audios/record_audio.wav"),
    );
    let ext = req["export_format"]
        .as_str()
        .or_else(|| p.extension()?.to_str())
        .unwrap_or("wav")
        .to_ascii_lowercase();
    ensure!(
        matches!(
            ext.as_str(),
            "wav" | "flac" | "mp3" | "m4a" | "ogg" | "opus" | "aac"
        ),
        "unsupported recording format"
    );
    Ok(p.with_extension(ext))
}

pub fn worker(device: Device, hardware: bool) -> Result<()> {
    ipc::ready()?;
    let mut input = std::io::BufReader::new(std::io::stdin());
    let mut active: Option<Driver> = None;
    loop {
        let req = match ipc::next(&mut input) {
            Ok(Some(req)) => req,
            Ok(None) => break,
            Err(e) => {
                ipc::reply(&Value::Null, Err(e))?;
                continue;
            }
        };
        let id = &req["id"];
        if req["command"] == "open" {
            match Driver::new(&req["params"], device) {
                Ok(driver) => {
                    if hardware {
                        #[cfg(feature = "audio-device")]
                        return hardware_loop(
                            driver,
                            serde_json::from_value(req["devices"].clone())?,
                            Some(input),
                            id,
                        );
                        #[cfg(not(feature = "audio-device"))]
                        bail!("device support is disabled in this build")
                    }
                    if let Some(previous) = &mut active {
                        previous.finish_recording()?;
                    }
                    ipc::reply(id, Ok(driver.ready()))?;
                    active = Some(driver);
                }
                Err(e) => ipc::reply(id, Err(e))?,
            }
        } else if req["command"] == "ping" {
            ipc::reply(id, Ok(json!({"type":"pong"})))?;
        } else if let Some(live) = active.as_mut() {
            ipc::reply(id, live.handle(&req, false))?;
        } else if req["command"] != "shutdown" {
            ipc::reply(id, Err(anyhow::anyhow!("open a voice first")))?;
        }
        if req["command"] == "shutdown" || req["command"] == "stop" {
            break;
        }
    }
    if let Some(mut live) = active {
        live.finish_recording()?;
    }
    Ok(())
}

#[cfg(feature = "audio-device")]
pub fn live(
    options: Options,
    config: StreamOptions,
    selection: super::device::Selection,
    record: Option<PathBuf>,
    device: Device,
) -> Result<()> {
    let mut params = serde_json::to_value(&options)?;
    params
        .as_object_mut()
        .unwrap()
        .extend(serde_json::to_value(config)?.as_object().unwrap().clone());
    if let Some(path) = record {
        params["record_audio"] = json!(true);
        params["record_audio_path"] = json!(path);
        if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
            params["export_format"] = json!(ext);
        }
    }
    let driver = Driver::new(&params, device)?;
    hardware_loop(
        driver,
        selection,
        None::<std::io::BufReader<std::io::Stdin>>,
        &Value::Null,
    )
}

#[cfg(feature = "audio-device")]
fn hardware_loop(
    mut driver: Driver,
    selection: super::device::Selection,
    input: Option<impl std::io::BufRead + Send + 'static>,
    initial_id: &Value,
) -> Result<()> {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        time::{Duration, Instant},
    };
    let mut devices = super::device::Devices::open(&selection, &driver.stream.config)?;
    let running = Arc::new(AtomicBool::new(true));
    let exit = running.clone();
    ctrlc::set_handler(move || exit.store(false, Ordering::Relaxed))?;
    let external = input.is_some();
    let (tx, rx) = mpsc::sync_channel(16);
    if let Some(mut input) = input {
        std::thread::spawn(move || {
            loop {
                match ipc::next(&mut input) {
                    Ok(Some(req)) => {
                        if tx.send(req).is_err() {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        let _ = ipc::reply(&Value::Null, Err(e));
                    }
                }
            }
        });
        ipc::reply(initial_id, Ok(driver.ready()))?;
    } else {
        eprintln!("Realtime capture active. Press Ctrl-C to stop.");
    }
    let mut log = Instant::now();
    let result = (|| -> Result<()> {
        while running.load(Ordering::Relaxed) {
            if external {
                match rx.try_recv() {
                    Ok(req) => {
                        ipc::reply(&req["id"], driver.handle(&req, true))?;
                        if matches!(req["command"].as_str(), Some("stop" | "shutdown")) {
                            break;
                        }
                    }
                    Err(mpsc::TryRecvError::Disconnected) => break,
                    _ => {}
                }
            }
            let Some(x) = devices.read(driver.stream.config.block_frame)? else {
                std::thread::park_timeout(Duration::from_millis(2));
                continue;
            };
            let output = driver.process(&x)?;
            devices.write(&output.audio, &driver.stream.config);
            if log.elapsed() >= Duration::from_millis(100) {
                let db = 20. * output.volume.max(1e-6).log10();
                if external {
                    ipc::send(
                        &json!({"type":"latency","latency_ms":output.latency_ms,"volume":db}),
                    )?;
                } else {
                    eprint!(
                        "\rConversion {:.1} ms | Input {db:.1} dB     ",
                        output.latency_ms
                    );
                }
                log = Instant::now();
            }
        }
        Ok(())
    })();
    drop(devices);
    driver.finish_recording()?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_selection_only_changes_on_explicit_requests() {
        let mut auto = json!({"block_frame": 0});
        chunk_settings(&mut auto);
        assert_eq!(auto, json!({"automatic_block_size": true}));
        let mut manual = json!({"block_frame": 4800});
        chunk_settings(&mut manual);
        assert_eq!(manual["automatic_block_size"], false);
        let mut pitch = json!({"pitch": 2});
        chunk_settings(&mut pitch);
        assert_eq!(pitch, json!({"pitch": 2}));
        let mut explicit = json!({"block_frame": 4800, "automatic_block_size": true});
        chunk_settings(&mut explicit);
        assert_eq!(explicit["automatic_block_size"], true);
    }
}
