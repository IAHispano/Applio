//! Persistent offline worker. One conversion at a time shares the same
//! embedder, retrieval index, pitch model and voice whenever possible.
use crate::{
    analysis,
    infer::{Converter, Options},
    ipc, model_tools,
    pitch::Purpose,
    settings,
    tts::Speech,
};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use tch::Device;

pub struct Session {
    device: Device,
    current: Option<Converter>,
    recent: Vec<VoiceInfo>,
}

struct VoiceInfo {
    path: PathBuf,
    modified: std::time::SystemTime,
    size: u64,
    data: Value,
}
fn text<'a>(req: &'a Value, key: &str) -> Result<&'a str> {
    req[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .with_context(|| format!("missing {key}"))
}
fn latest() -> Result<Option<PathBuf>> {
    Ok(walkdir::WalkDir::new(settings::logs()?)
        .max_depth(3)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| {
            e.file_type().is_file()
                && e.path()
                    .extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("pth"))
        })
        .filter(|e| {
            !["G_", "D_"]
                .iter()
                .any(|prefix| e.file_name().to_string_lossy().starts_with(prefix))
        })
        .max_by_key(|e| e.metadata().ok().and_then(|m| m.modified().ok()))
        .map(|e| e.into_path()))
}
impl Session {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            current: None,
            recent: Vec::new(),
        }
    }
    // Gradio asks about the same voice from several tabs. Keep only the
    // display fields, never an ONNX session or tensors, and re-stat on use.
    fn model_info(&mut self, model: &Path) -> Result<Value> {
        let path = settings::resolve(model)?;
        let stat = path
            .metadata()
            .with_context(|| format!("inspecting {}", path.display()))?;
        let modified = stat.modified().ok();
        if let Some(i) = self.recent.iter().position(|entry| entry.path == path) {
            let entry = self.recent.remove(i);
            if Some(entry.modified) == modified && entry.size == stat.len() {
                let info = entry.data.clone();
                self.recent.push(entry);
                return Ok(info);
            }
        }
        let meta = model_tools::metadata(&path)?;
        let info =
            json!({"message":model_tools::information(&meta),"speakers_id":meta["speakers_id"]});
        // Bound both the number and size of display records. A checkpoint
        // can contain arbitrarily long author or training fields.
        if let Some(modified) = modified
            && serde_json::to_vec(&info)?.len() <= 65536
        {
            if self.recent.len() == 16 {
                self.recent.remove(0);
            }
            self.recent.push(VoiceInfo {
                path,
                modified,
                size: stat.len(),
                data: info.clone(),
            });
        }
        Ok(info)
    }
    pub fn converter(&mut self, options: Options) -> Result<&mut Converter> {
        if let Some(ref mut c) = self.current {
            c.reconfigure(options, Purpose::Offline)?;
        } else {
            self.current = Some(Converter::new(options, self.device, Purpose::Offline)?);
        }
        self.current.as_mut().context("missing conversion session")
    }
    pub fn handle(&mut self, req: &Value) -> Result<Value> {
        let cmd = text(req, "command")?;
        let path = |key| text(req, key).map(Path::new);
        let optional = |key: &str| req[key].as_str().filter(|s| !s.is_empty()).map(Path::new);
        let mut params = ipc::parameters(&req["params"])?;
        for key in ["pthPath", "sid"] {
            if !req[key].is_null() {
                let fields = ipc::parameters(&json!({(key): &req[key]}))?;
                params
                    .as_object_mut()
                    .unwrap()
                    .extend(fields.as_object().unwrap().clone());
            }
        }
        // Desktop defaults predate the CLI defaults.
        if params["index_rate"].is_null() {
            params["index_rate"] = json!(0.75);
        }
        if params["protect"].is_null() {
            params["protect"] = json!(0.5);
        }
        let options = || serde_json::from_value::<Options>(params.clone());
        let mut data = match cmd {
            "preferences" => settings::preferences(req.get("changes"), req["initialize"] == true)?,
            "custom_models" => crate::catalog::custom_models(),
            "training_files" => crate::catalog::training_files(req["exportsOnly"] == true)?,
            "audio_files" => crate::catalog::audio_files(),
            "preset" => {
                crate::catalog::preset(text(req, "folder")?, optional("name"), req.get("values"))?
            }
            "pretrained_catalog" => crate::resources::pretrained_catalog(),
            "system_info" => crate::runtime::system_info(self.device)?,
            #[cfg(feature = "audio-device")]
            "devices" => crate::realtime::device::list()?,
            "model_information" => self.model_info(path("pthPath")?)?,
            "catalog" => {
                let model = optional("pthPath");
                let mut files = crate::catalog::list(model)?;
                // A missing or partially written voice should not hide the rest of the library.
                if req["includeSpeakers"] == true {
                    files["speakers_id"] = model
                        .and_then(|path| self.model_info(path).ok())
                        .map_or(Value::Null, |mut info| info["speakers_id"].take());
                }
                files
            }
            "ping" => return Ok(json!({"type":"pong"})),
            "shutdown" | "stop" => return Ok(json!({"type":"stopped"})),
            "unload" => {
                self.current = None;
                return Ok(json!({"type":"unloaded"}));
            }
            "warmup" | "preload_model" => {
                let mut opts = options()?;
                if cmd == "warmup" && opts.pth_path.as_os_str().is_empty() {
                    let Some(model) = latest()? else {
                        return Ok(json!({"type":"log","message":"No voice models to preload"}));
                    };
                    opts.pth_path = model;
                }
                let session = self.converter(opts)?;
                let msg = format!("Preloaded {}", session.options.pth_path.display());
                if cmd == "warmup" {
                    return Ok(json!({"type":"log","message":msg}));
                }
                json!({"info":msg})
            }
            "infer" => {
                let src = path("inputPath")?;
                let dest = self.converter(options()?)?.file(src, path("outputPath")?)?;
                json!({"outputPath":dest,"info":format!("File {} inferred successfully.",src.display())})
            }
            "infer_batch" | "batch_infer" => {
                let paths = self
                    .converter(options()?)?
                    .batch(path("inputFolder")?, path("outputFolder")?)?;
                json!({"info":format!("Converted {} files.",paths.len()),"files":paths})
            }
            "tts" => {
                let tts: Speech = serde_json::from_value(ipc::parameters(req)?)?;
                tts.run(self, options()?)?
            }
            "inspect_model" => {
                json!({"metadata":model_tools::inspect(&settings::resolve(path("pthPath")?)?)?})
            }
            "analyze_audio" => analysis::analyze(path("inputPath")?, optional("plotPath"))?,
            "f0_curve" => analysis::f0(
                path("inputPath")?,
                req["method"].as_str().unwrap_or("rmvpe"),
                optional("outputImage"),
                optional("outputTxt"),
                self.device,
            )?,
            "model_blender" => {
                let ratio = match req.get("ratio") {
                    None => 0.5,
                    Some(Value::String(v)) => v.parse()?,
                    Some(v) => v.as_f64().context("invalid blend ratio")?,
                };
                let dest = model_tools::blend(
                    text(req, "modelName")?,
                    &settings::resolve(path("pth1")?)?,
                    &settings::resolve(path("pth2")?)?,
                    ratio,
                )?;
                json!({"file":dest,"message":format!("Models merged at {}",dest.display())})
            }
            _ => bail!("unknown command: {cmd}"),
        };
        data["type"] = json!("done");
        data["success"] = json!(true);
        Ok(data)
    }
}
pub fn run(device: Device) -> Result<()> {
    let mut session = Session::new(device);
    let mut stdin = std::io::stdin().lock();
    ipc::send(&json!({"type":"ready","pid":std::process::id(),"ui_queries":true}))?;
    loop {
        let req = match ipc::next(&mut stdin) {
            Ok(None) => break,
            Ok(Some(v)) => v,
            Err(e) => {
                ipc::reply(&Value::Null, Err(e))?;
                continue;
            }
        };
        let response =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| session.handle(&req)))
                .unwrap_or_else(|_| {
                    session.current = None;
                    Err(anyhow::anyhow!(
                        "engine failure. The session was reset, see stderr for details"
                    ))
                });
        ipc::reply(&req["id"], response)?;
        if matches!(req["command"].as_str(), Some("stop" | "shutdown")) {
            break;
        }
    }
    Ok(())
}
