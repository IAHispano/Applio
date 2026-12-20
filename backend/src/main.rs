use anyhow::{Context, Result};
use applio::{
    index::{self, Algorithm},
    infer::{Converter, Options},
    model_tools,
    pitch::Purpose,
    resources, runtime, settings, train,
};
use clap::{CommandFactory, Parser, Subcommand};
use serde_json::{Value, json};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "applio",
    about = "Applio voice conversion and training",
    disable_version_flag = true
)]
struct Cli {
    #[arg(long, short = 'V', global = true)]
    version: bool,
    /// Use auto, cpu, mps or cuda:N.
    #[arg(long, global = true, env = "APPLIO_DEVICE", default_value = "auto")]
    device: String,
    /// Seed for repeatable inference.
    #[arg(long, global = true)]
    seed: Option<i64>,
    /// Print machine-readable results on stdout and progress on stderr.
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    command: Option<Command>,
}
#[derive(Subcommand)]
enum Command {
    /// Keep a conversion session open and process newline-delimited JSON.
    Worker,
    /// List voice and index files and optionally match an index to a voice.
    Catalog {
        #[arg(long)]
        pth_path: Option<PathBuf>,
    },
    /// Generate speech via the online Edge TTS service and optionally convert it.
    Tts {
        #[command(flatten)]
        speech: applio::tts::Speech,
        #[command(flatten)]
        options: Options,
    },
    /// Compare the waveform, spectrum and spectral features in a PNG plot.
    #[command(alias = "audio_analyzer", alias = "analyze-audio")]
    AudioAnalyzer {
        #[arg(long)]
        input_path: PathBuf,
        #[arg(long, alias = "output-path")]
        save_plot_path: Option<PathBuf>,
    },
    /// Export a pitch plot and time in seconds, frequency in Hz CSV.
    #[command(alias = "f0_curve")]
    F0Curve {
        #[arg(long)]
        input_path: PathBuf,
        #[arg(long, default_value = "rmvpe", alias = "f0-method")]
        method: String,
        #[arg(long)]
        output_image: Option<PathBuf>,
        #[arg(long)]
        output_txt: Option<PathBuf>,
    },
    /// Install a model from a public link or local ZIP, .pth or ONNX file.
    Download {
        #[arg(long)]
        model_link: String,
        #[arg(long)]
        model_name: Option<String>,
        #[arg(long)]
        sha256: Option<String>,
    },
    /// Validate and install custom training weights together.
    DownloadPretrained {
        #[arg(long)]
        generator: Option<String>,
        #[arg(long)]
        discriminator: Option<String>,
    },
    /// Serve TensorBoard on localhost, with the current logs directory.
    Tensorboard {
        #[arg(long, default_value_t = 6006)]
        port: u16,
    },
    /// Inspect a model with desktop-compatible metadata and sidecar fields.
    InspectModel {
        #[arg(long)]
        pth_path: PathBuf,
    },
    /// Convert one audio file.
    Infer {
        #[arg(long)]
        input_path: PathBuf,
        #[arg(long)]
        output_path: PathBuf,
        #[command(flatten)]
        options: Options,
    },
    /// Convert a directory, reusing model weights and skipping existing outputs.
    #[command(alias = "batch_infer")]
    BatchInfer {
        #[arg(long)]
        input_folder: PathBuf,
        #[arg(long)]
        output_folder: PathBuf,
        #[command(flatten)]
        options: Options,
    },
    /// Convert a file block by block using the low-latency streaming engine.
    Stream {
        #[arg(long)]
        input_path: PathBuf,
        #[arg(long)]
        output_path: PathBuf,
        #[command(flatten)]
        options: Options,
        #[command(flatten)]
        stream: applio::realtime::StreamOptions,
    },
    /// List native sound devices and the IDs used by the realtime command.
    #[cfg(feature = "audio-device")]
    Devices,
    /// Capture and convert a live microphone, optionally with a monitor.
    #[cfg(feature = "audio-device")]
    Realtime {
        #[command(flatten)]
        options: Options,
        #[command(flatten)]
        stream: applio::realtime::StreamOptions,
        #[command(flatten)]
        devices: applio::realtime::device::Selection,
        #[arg(long)]
        record_audio_path: Option<PathBuf>,
    },
    /// Control a persistent audio stream through newline-delimited JSON.
    RealtimeWorker {
        #[arg(long)]
        hardware: bool,
    },
    /// Slice a training dataset into one or more numbered speakers.
    Preprocess(train::Preprocess),
    /// Compute HuBERT features, pitch labels and the training manifest.
    Extract(train::Extract),
    #[command(hide = true)]
    Filelist {
        #[arg(long)]
        model_path: PathBuf,
        #[arg(long)]
        sample_rate: u32,
        #[arg(long, default_value_t = 2)]
        include_mutes: u32,
    },
    /// Train a voice model, resume from a checkpoint, and build an index.
    Train {
        #[command(flatten)]
        opts: train::Train,
        /// The parent owns a private pipe. Closing it requests a safe stop.
        #[arg(long, hide = true)]
        stop_on_stdin: bool,
    },
    /// Build a FAISS-compatible retrieval index.
    Index {
        #[arg(long)]
        model_name: String,
        #[arg(long, default_value = "Auto", value_enum, ignore_case = true)]
        index_algorithm: Algorithm,
        #[arg(long)]
        force: bool,
    },
    /// Rebuild TensorBoard validation inputs from a reference recording.
    CreateReference(train::Reference),
    /// Create an inference checkpoint from an existing training generator.
    ExportModel(train::ExportModel),
    /// Update the free-form information in a copy of an exported voice.
    ChangeInfo {
        #[arg(long)]
        pth_path: PathBuf,
        #[arg(long)]
        info: String,
        #[arg(long, conflicts_with = "output_path")]
        model_name: Option<String>,
        #[arg(long)]
        output_path: Option<PathBuf>,
    },
    /// Get the official generator and discriminator paths, downloading if needed.
    Pretrained {
        #[arg(long, default_value = "HiFi-GAN")]
        vocoder: applio::model::Vocoder,
        #[arg(long)]
        sample_rate: i64,
    },
    /// Inspect a checkpoint without executing Python or loading its weights.
    #[command(alias = "model_information")]
    ModelInformation {
        #[arg(long)]
        pth_path: PathBuf,
    },
    /// Export a dynamic ONNX model or a low-latency NSF decoder.
    #[command(alias = "model_onnx_export")]
    ModelOnnxExport {
        #[arg(long)]
        pth_path: PathBuf,
        #[arg(long)]
        output_path: Option<PathBuf>,
        #[arg(long,num_args=0..=1,default_missing_value="true",default_value_t=false,action=clap::ArgAction::Set,value_parser=clap::builder::BoolishValueParser::new())]
        is_half: bool,
        #[arg(long)]
        decoder_only: bool,
    },
    /// Interpolate two compatible voice models.
    #[command(alias = "model_blender")]
    ModelBlender {
        #[arg(long)]
        model_name: String,
        #[arg(long = "pth-path-1")]
        pth_path_1: PathBuf,
        #[arg(long = "pth-path-2")]
        pth_path_2: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        ratio: f64,
    },
    /// Download pitch predictors, embedders and default training weights.
    Prerequisites {
        #[arg(long, overrides_with = "no_pretraineds_hifigan")]
        pretraineds_hifigan: bool,
        #[arg(long)]
        no_pretraineds_hifigan: bool,
        #[arg(long, overrides_with = "no_models")]
        models: bool,
        #[arg(long)]
        no_models: bool,
        #[arg(long, overrides_with = "no_exe")]
        exe: bool,
        #[arg(long)]
        no_exe: bool,
    },
    /// Display the selected inference device and model storage.
    SystemInfo,
}
fn execute(cmd: Command, device: &str, seed: Option<i64>) -> Result<(String, Value)> {
    match cmd {
        Command::Worker => unreachable!(),
        Command::Catalog { pth_path } => {
            let result = applio::catalog::list(pth_path.as_deref())?;
            Ok((serde_json::to_string_pretty(&result)?, result))
        }
        Command::Tts { speech, options } => {
            let mut session = applio::worker::Session::new(runtime::device(device)?);
            let result = speech.run(&mut session, options)?;
            Ok((
                format!(
                    "Speech saved to {}",
                    result["outputPath"].as_str().unwrap_or_default()
                ),
                result,
            ))
        }
        Command::AudioAnalyzer {
            input_path,
            save_plot_path,
        } => {
            let result = applio::analysis::analyze(&input_path, save_plot_path.as_deref())?;
            Ok((
                format!(
                    "{}\nPlot saved at {}",
                    result["info"].as_str().unwrap_or_default(),
                    result["plot"].as_str().unwrap_or_default()
                ),
                result,
            ))
        }
        Command::F0Curve {
            input_path,
            method,
            output_image,
            output_txt,
        } => {
            let result = applio::analysis::f0(
                &input_path,
                &method,
                output_image.as_deref(),
                output_txt.as_deref(),
                runtime::device(device)?,
            )?;
            Ok((
                format!(
                    "Pitch curve saved to {} and {}",
                    result["outputTxt"].as_str().unwrap_or_default(),
                    result["outputImage"].as_str().unwrap_or_default()
                ),
                result,
            ))
        }
        Command::Download {
            model_link,
            model_name,
            sha256,
        } => {
            let result =
                applio::install::install(&model_link, model_name.as_deref(), sha256.as_deref())?;
            Ok((
                format!(
                    "Model installed at {}",
                    result["path"].as_str().unwrap_or_default()
                ),
                result,
            ))
        }
        Command::DownloadPretrained {
            generator,
            discriminator,
        } => {
            let files =
                applio::install::pretrained(generator.as_deref(), discriminator.as_deref())?;
            Ok(("Pretrained weights installed".into(), files))
        }
        Command::Tensorboard { port } => {
            let mut server = std::process::Command::new("tensorboard");
            server.arg("--logdir").arg(settings::logs()?).args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--path_prefix",
                "/tensorboard",
            ]);
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                Err(server.exec()).context("launching tensorboard")
            }
            #[cfg(not(unix))]
            {
                let status = server.status().context("launching tensorboard")?;
                anyhow::ensure!(status.success(), "TensorBoard exited with {status}");
                Ok(("TensorBoard stopped".into(), json!({})))
            }
        }
        Command::InspectModel { pth_path } => {
            let meta = model_tools::inspect(&settings::resolve(&pth_path)?)?;
            Ok((serde_json::to_string_pretty(&meta)?, meta))
        }
        Command::Infer {
            input_path,
            output_path,
            options,
        } => {
            let mut converter =
                Converter::new(options, runtime::device(device)?, Purpose::Offline)?;
            let dest = converter.file(&input_path, &output_path)?;
            Ok((
                format!("Converted {}", dest.display()),
                json!({"path":dest}),
            ))
        }
        Command::BatchInfer {
            input_folder,
            output_folder,
            options,
        } => {
            let mut converter =
                Converter::new(options, runtime::device(device)?, Purpose::Offline)?;
            let files = converter.batch(&input_folder, &output_folder)?;
            Ok((
                format!(
                    "Converted {} files to {}",
                    files.len(),
                    output_folder.display()
                ),
                json!({"files":files}),
            ))
        }
        Command::Stream {
            input_path,
            output_path,
            options,
            stream,
        } => {
            let mut realtime =
                applio::realtime::Stream::new(options, stream, runtime::device(device)?)?;
            let stats = realtime.file(&input_path, &output_path)?;
            Ok((
                format!(
                    "Streamed {} blocks to {}",
                    stats["blocks"],
                    output_path.display()
                ),
                stats,
            ))
        }
        #[cfg(feature = "audio-device")]
        Command::Devices => {
            let list = applio::realtime::device::list()?;
            Ok((serde_json::to_string_pretty(&list)?, list))
        }
        #[cfg(feature = "audio-device")]
        Command::Realtime {
            options,
            stream,
            devices,
            record_audio_path,
        } => {
            applio::realtime::live(
                options,
                stream,
                devices,
                record_audio_path,
                runtime::device(device)?,
            )?;
            Ok(("Realtime stopped".into(), json!({})))
        }
        Command::RealtimeWorker { .. } => unreachable!(),
        Command::Preprocess(opts) => {
            let result = opts.run()?;
            Ok((
                format!(
                    "Preprocessed {} segments from {} recordings ({})",
                    result["segments"],
                    result["files"],
                    result["duration"].as_str().unwrap_or_default()
                ),
                result,
            ))
        }
        Command::Extract(opts) => {
            let result = opts.run(device)?;
            Ok((
                format!("Extracted {} segments for training", result["segments"]),
                result,
            ))
        }
        Command::Filelist {
            model_path,
            sample_rate,
            include_mutes,
        } => {
            let out = train::filelist(&model_path, sample_rate, include_mutes)?;
            Ok((format!("Prepared {} entries", out["rows"]), out))
        }
        Command::Train {
            opts,
            stop_on_stdin,
        } => {
            use std::sync::{
                Arc,
                atomic::{AtomicBool, Ordering},
            };
            let stop = Arc::new(AtomicBool::new(false));
            let signal = Arc::clone(&stop);
            ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))?;
            if stop_on_stdin {
                let pipe = Arc::clone(&stop);
                std::thread::Builder::new()
                    .name("training-stop".into())
                    .spawn(move || {
                        use std::io::Read;
                        let _ = std::io::stdin().read(&mut [0u8]);
                        pipe.store(true, Ordering::Relaxed);
                    })?;
            }
            let result = opts.run_until(device, seed, &stop)?;
            if result["stopped"] == true {
                let message = if let Some(dir) = result["checkpoint_dir"].as_str() {
                    format!(
                        "Training stopped at step {}. Saved G/D checkpoints in {dir}. Resume with Fresh Training disabled.",
                        result["step"]
                    )
                } else {
                    "Training stopped before the first update. Existing checkpoints are unchanged."
                        .into()
                };
                return Ok((message, result));
            }
            Ok((
                format!(
                    "Trained {} through epoch {} ({} steps). Saved {}",
                    opts.model_name,
                    result["epoch"],
                    result["step"],
                    result["path"].as_str().unwrap_or_default()
                ),
                result,
            ))
        }
        Command::Index {
            model_name,
            index_algorithm,
            force,
        } => {
            let dest = index::generate(
                &settings::experiment(&model_name)?,
                index_algorithm,
                runtime::device(device)?,
                force,
            )?;
            Ok((
                format!("Index saved to {}", dest.display()),
                json!({"path":dest}),
            ))
        }
        Command::CreateReference(opts) => {
            let data = opts.run(runtime::device(device)?)?;
            Ok((
                format!(
                    "Validation features saved to {}",
                    data["path"].as_str().unwrap_or_default()
                ),
                data,
            ))
        }
        Command::ExportModel(opts) => {
            let data = opts.run()?;
            Ok((
                format!(
                    "Model saved to {}",
                    data["path"].as_str().unwrap_or_default()
                ),
                data,
            ))
        }
        Command::ChangeInfo {
            pth_path,
            info,
            model_name,
            output_path,
        } => {
            let dest = model_tools::change_info(
                &settings::resolve(&pth_path)?,
                &info,
                model_name.as_deref(),
                output_path.as_deref(),
            )?;
            Ok((
                format!("Model saved to {}", dest.display()),
                json!({"path":dest}),
            ))
        }
        Command::Pretrained {
            vocoder,
            sample_rate,
        } => {
            let (g, d) = resources::pretrained(vocoder, sample_rate)?;
            Ok((
                format!("{}\n{}", g.display(), d.display()),
                json!({"generator":g,"discriminator":d}),
            ))
        }
        Command::ModelInformation { pth_path } => {
            let meta = model_tools::metadata(&settings::resolve(&pth_path)?)?;
            Ok((model_tools::information(&meta), meta))
        }
        Command::ModelOnnxExport {
            pth_path,
            output_path,
            is_half,
            decoder_only,
        } => {
            let src = settings::resolve(&pth_path)?;
            let dest = match output_path {
                Some(p) => settings::resolve(&p)?,
                None => src.with_extension(if decoder_only { "decoder.onnx" } else { "onnx" }),
            };
            let mut manifest = applio::onnx::export(&src, &dest, is_half, decoder_only)?;
            manifest["path"] = json!(dest);
            Ok((format!("ONNX model saved to {}", dest.display()), manifest))
        }
        Command::ModelBlender {
            model_name,
            pth_path_1,
            pth_path_2,
            ratio,
        } => {
            let out = model_tools::blend(
                &model_name,
                &settings::resolve(&pth_path_1)?,
                &settings::resolve(&pth_path_2)?,
                ratio,
            )?;
            Ok((
                format!("Models merged at {}", out.display()),
                json!({"path":out}),
            ))
        }
        Command::Prerequisites {
            no_pretraineds_hifigan,
            no_models,
            no_exe,
            ..
        } => {
            resources::prerequisites(!no_pretraineds_hifigan, !no_models, !no_exe)?;
            Ok(("Prerequisites installed successfully.".into(), json!({})))
        }
        Command::SystemInfo => {
            let d = runtime::device(device)?;
            let info = runtime::system_info(d)?;
            Ok((serde_json::to_string_pretty(&info)?, info))
        }
    }
}
fn run() -> Result<()> {
    let cli = Cli::parse();
    if cli.version {
        let data: Value = serde_json::from_str(include_str!("../../assets/config_template.json"))?;
        println!(
            "Applio v{} (Rust)",
            data["version"].as_str().context("missing version")?
        );
        return Ok(());
    }
    let Some(command) = cli.command else {
        Cli::command().print_help()?;
        return Ok(());
    };
    if std::env::var_os("OMP_NUM_THREADS").is_none() {
        tch::set_num_threads(
            std::thread::available_parallelism().map_or(1, |n| n.get().min(4)) as i32,
        );
    }
    if let Some(seed) = cli.seed {
        tch::manual_seed(seed);
    }
    if let Command::Worker = command {
        return applio::worker::run(runtime::device(&cli.device)?);
    }
    if let Command::RealtimeWorker { hardware } = command {
        return applio::realtime::worker(runtime::device(&cli.device)?, hardware);
    }
    let (message, data) = execute(command, &cli.device, cli.seed)?;
    if cli.json {
        println!("{}", json!({"message":message,"result":data}));
    } else {
        println!("{message}");
    }
    Ok(())
}
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn validate_cli() {
        use clap::CommandFactory;
        super::Cli::command().debug_assert();
    }
}
