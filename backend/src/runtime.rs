pub(crate) mod graph;
mod precision;
use anyhow::{Context, Result, bail, ensure};
pub use precision::Precision;
use std::path::{Path, PathBuf};
use tch::Device;

pub fn packages() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("APPLIO_PYTHON_PACKAGES") {
        return Some(dir.into());
    }
    Some(
        Path::new(option_env!("APPLIO_TORCH_LIB")?)
            .parent()?
            .parent()?
            .to_owned(),
    )
}
pub fn device(request: &str) -> Result<Device> {
    let s = request.trim().to_ascii_lowercase();
    Ok(match s.as_str() {
        "auto" | "" if tch::Cuda::is_available() => Device::Cuda(0),
        "auto" | "" | "mps" | "0" if tch::utils::has_mps() && !tch::Cuda::is_available() => {
            Device::Mps
        }
        "-" | "cpu" | "auto" | "" => Device::Cpu,
        "mps" => bail!("Metal is unavailable"),
        _ => {
            let index = if s == "cuda" {
                0
            } else {
                s.strip_prefix("cuda:")
                    .unwrap_or(&s)
                    .parse::<usize>()
                    .context("expected auto, cpu, mps or cuda:N")?
            };
            ensure!(
                tch::Cuda::is_available() && index < (tch::Cuda::device_count() as usize),
                "CUDA device {index} is unavailable"
            );
            Device::Cuda(index)
        }
    })
}

pub fn ort_session(path: &Path, device: Device) -> Result<ort::session::Session> {
    use ort::session::Session;
    static LOADED: std::sync::OnceLock<std::result::Result<ort::environment::Environment, String>> =
        std::sync::OnceLock::new();
    let env = LOADED
        .get_or_init(|| {
            let dll = std::env::var_os("ORT_DYLIB_PATH")
                .map(PathBuf::from)
                .or_else(|| {
                    let capi = packages()?.join("onnxruntime/capi");
                    std::fs::read_dir(capi)
                        .ok()?
                        .flatten()
                        .map(|e| e.path())
                        .find(|p| {
                            let s = p.file_name().unwrap_or_default().to_string_lossy();
                            s.starts_with("libonnxruntime.so")
                                || s == "onnxruntime.dll"
                                || (s.starts_with("libonnxruntime.") && s.ends_with(".dylib"))
                        })
                })
                .unwrap_or_else(|| {
                    PathBuf::from(format!(
                        "{}onnxruntime{}",
                        std::env::consts::DLL_PREFIX,
                        std::env::consts::DLL_SUFFIX
                    ))
                });
            let init = ort::init_from(&dll).map_err(|e| {
                format!(
                    "could not load {} ({e}). Set ORT_DYLIB_PATH to the ONNX Runtime library",
                    dll.display()
                )
            })?;
            init.build().map_err(|e| e.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)?;
    let mut builder = Session::builder(&env)?
        .with_intra_threads(2)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if let Device::Cuda(index) = device {
        builder = builder
            .with_execution_providers([ort::ep::CUDA::default()
                .with_device_id(index as i32)
                .build()])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    Ok(builder.commit_from_file(path)?)
}

/// Optional display data for Gradio. LibTorch determines which devices are
/// actually available, even when the vendor's monitoring tool isn't present.
pub fn system_info(device: Device) -> Result<serde_json::Value> {
    use crate::settings;
    use serde_json::json;
    let count = tch::Cuda::device_count();
    let mut gpus = Vec::new();
    if count > 0 {
        let output = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,memory.total,compute_cap,uuid",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
            .unwrap_or_default();
        let rows: Vec<_> = output
            .lines()
            .map(|line| line.split(',').map(str::trim).collect::<Vec<_>>())
            .filter(|row| row.len() == 5)
            .collect();
        let visible = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
        for index in 0..count {
            let id = index.to_string();
            let query = visible
                .split(',')
                .nth(index as usize)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&id);
            if let Some(row) = rows
                .iter()
                .find(|r| r[0] == query || r[4].starts_with(query))
            {
                let cap = row[3].parse::<f64>().unwrap_or_default();
                gpus.push(json!({"index":index,"name":row[1],"vram_mib":row[2].parse::<u64>().ok(),"compute_cap":cap,"legacy":cap>0.&&cap<7.5}));
            } else {
                gpus.push(json!({"index":index,"name":format!("GPU {index}"),"vram_mib":null}));
            }
        }
    } else if tch::utils::has_mps() {
        gpus.push(json!({"index":0,"name":"Apple Silicon GPU (MPS)","vram_mib":null}));
    }
    Ok(
        json!({"device":format!("{device:?}"),"cuda_devices":count,"mps":tch::utils::has_mps(),"gpus":gpus,
        "cuda_graphs":cfg!(cuda_graphs),"soxr":crate::audio::soxr::available(),"audio_device":cfg!(feature="audio-device"),"os":std::env::consts::OS,"arch":std::env::consts::ARCH,
        "root":settings::root(),"models":settings::models(),"logs":settings::logs()?,"config":settings::config_path()}),
    )
}
