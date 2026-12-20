//! Self-contained integration tests. These models exercise the real layers
//! with small random weights. Numerical accuracy is covered by parity.rs.
use anyhow::{Context, Result, ensure};
use applio::{
    audio::{Audio, write_wav},
    checkpoint::{self, Weights},
    model::{Config, Synthesizer, Vocoder},
    settings,
};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};
use tch::{Device, Kind, Tensor};

const CPU: (Kind, Device) = (Kind::Float, Device::Cpu);

fn model_config() -> Value {
    let mut config: Value = serde_json::from_str(include_str!("../configs/40000.json")).unwrap();
    config["train"]["segment_size"] = json!(4000);
    for (key, value) in [
        ("hidden_channels", 16),
        ("inter_channels", 16),
        ("gin_channels", 16),
        ("filter_channels", 32),
        ("n_layers", 1),
        ("upsample_initial_channel", 64),
        ("spk_embed_dim", 2),
    ] {
        config["model"][key] = json!(value);
    }
    config["model"]["resblock_kernel_sizes"] = json!([3]);
    config["model"]["resblock_dilation_sizes"] = json!([[1, 3, 5]]);
    config
}

#[test]
fn portable_voice_roundtrip() -> Result<()> {
    tch::set_num_threads(2);
    let dir = tempfile::tempdir()?;
    for f0 in [false, true] {
        let config = Config {
            sr: 40000,
            spec_channels: 1025,
            f0,
            vocoder: Vocoder::Hifi,
            model: serde_json::from_value(model_config()["model"].take())?,
        };
        let voice = Synthesizer::new(config.clone(), None, Device::Cpu, true)?;
        let dest = dir.path().join("voice.pth");
        let meta = json!({"config":config.as_array(),"f0":f0,"vocoder":config.vocoder,"version":"v2","sr":40000,"model_name":"音"});
        let weights = voice
            .params
            .into_iter()
            .filter(|(k, _)| !k.starts_with("enc_q."))
            .collect();
        checkpoint::save(&dest, "weight", &weights, &meta)?;
        assert_eq!(checkpoint::metadata(&dest)?, meta);
        let voice = Synthesizer::load(dest, Device::Cpu)?;
        let phone = Tensor::randn([1, 20, 768], CPU);
        let pitch = Tensor::ones([1, 20], (Kind::Int64, Device::Cpu)) * 100;
        let hz = Tensor::ones([1, 20], CPU) * 160.;
        let render =
            |sid, skip| voice.infer(&phone, f0.then_some(&pitch), f0.then_some(&hz), sid, skip);
        let audio = render(1, 6)?;
        assert_eq!(audio.size(), [1, 1, 14 * 400]);
        assert_eq!(audio.isfinite().all().int64_value(&[]), 1);
        assert!(audio.abs().max().double_value(&[]) > 0.);
        assert!(render(2, 0).is_err());
        assert!(render(0, 20).is_err());
    }
    Ok(())
}

fn norm(weights: &mut Weights, name: &str, dim: i64) {
    weights.insert(format!("{name}.weight"), Tensor::ones([dim], CPU));
    weights.insert(format!("{name}.bias"), Tensor::zeros([dim], CPU));
}

fn models(dir: &Path) -> Result<()> {
    let embedder = dir.join("embedders/contentvec");
    let config = json!({
        "conv_stride":[5,4,4,4], "hidden_size":768, "num_attention_heads":12,
        "num_hidden_layers":1, "num_conv_pos_embedding_groups":768
    });
    settings::write_json(&embedder.join("config.json"), &config)?;
    let mut weights = Weights::new();
    for (i, kernel) in [10, 4, 4, 4].into_iter().enumerate() {
        let input = if i == 0 { 1 } else { 4 };
        weights.insert(
            format!("feature_extractor.conv_layers.{i}.conv.weight"),
            Tensor::randn([4, input, kernel, 1], CPU).squeeze_dim(3) * 0.1,
        );
    }
    norm(
        &mut weights,
        "feature_extractor.conv_layers.0.layer_norm",
        4,
    );
    for key in [
        "encoder.layer_norm",
        "encoder.layers.0.layer_norm",
        "encoder.layers.0.final_layer_norm",
    ] {
        norm(&mut weights, key, 768);
    }
    for (key, out, input) in [
        ("feature_projection.projection", 768, 4),
        ("encoder.layers.0.feed_forward.intermediate_dense", 16, 768),
        ("encoder.layers.0.feed_forward.output_dense", 768, 16),
    ] {
        weights.insert(
            format!("{key}.weight"),
            Tensor::randn([out, input], CPU) * 0.01,
        );
    }
    for key in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        weights.insert(
            format!("encoder.layers.0.attention.{key}.weight"),
            Tensor::randn([768, 768], CPU) * 0.01,
        );
    }
    weights.insert(
        "encoder.pos_conv_embed.conv.weight".to_owned(),
        Tensor::randn([768, 1, 4], CPU) * 0.01,
    );
    checkpoint::save(
        &embedder.join("pytorch_model.bin"),
        "weight",
        &weights,
        &json!({}),
    )?;
    let mut weights = Weights::new();
    for i in 1..=6 {
        let (input, kernel) = if i == 1 { (1, 512) } else { (2, 64) };
        weights.insert(
            format!("conv{i}.weight"),
            Tensor::randn([2, input, kernel, 1], CPU) * 0.01,
        );
        norm(&mut weights, &format!("conv{i}_BN"), 2);
        weights.insert(format!("conv{i}_BN.running_mean"), Tensor::zeros([2], CPU));
        weights.insert(format!("conv{i}_BN.running_var"), Tensor::ones([2], CPU));
    }
    weights.insert(
        "classifier.weight".into(),
        Tensor::randn([360, 8], CPU) * 0.01,
    );
    weights.insert("classifier.bias".into(), Tensor::randn([360], CPU));
    checkpoint::save(
        &dir.join("predictors/tiny.pth"),
        "weight",
        &weights,
        &json!({}),
    )
}

fn command(root: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_applio"));
    cmd.current_dir(root)
        .env("APPLIO_ROOT", root)
        .env("APPLIO_MODELS_DIR", root.join("models"))
        .env("APPLIO_LOGS_DIR", root.join("logs"))
        .env("APPLIO_CONFIG_FILE", root.join("test.json"))
        .env("APPLIO_OFFLINE", "1")
        .env("APPLIO_PROGRESS", "always")
        .env("OMP_NUM_THREADS", "2")
        .env("MKL_NUM_THREADS", "2")
        .args(["--device", "cpu", "--json", "--seed", "14"])
        .args(args);
    cmd
}

fn run(root: &Path, args: &[&str]) -> Result<Value> {
    let out = command(root, args).output()?;
    ensure!(
        out.status.success(),
        "{args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    if matches!(args[0], "preprocess" | "extract" | "train") {
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(log.contains("100%|") && log.contains("1/1"), "{log}");
    }
    let mut result: Value = serde_json::from_slice(&out.stdout).with_context(|| {
        format!(
            "unexpected stdout: {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })?;
    Ok(result["result"].take())
}

fn prepare(root: &Path) -> Result<()> {
    let exp = root.join("logs/smoke");
    fs::create_dir_all(root.join("audio/1"))?;
    models(&root.join("models"))?;
    let tone: Vec<_> = (0..12800).map(|i| (i as f32 * 0.079).sin() * 0.1).collect();
    write_wav(&root.join("audio/1/test.wav"), &tone, 16000, true)?;
    let prep = run(
        root,
        &[
            "preprocess",
            "--model-name",
            "smoke",
            "--sample-rate",
            "40000",
            "--dataset-path",
            "audio",
            "--cut-preprocess",
            "Skip",
        ],
    )?;
    assert_eq!(prep["segments"], 1);
    settings::write_json(&exp.join("config.json"), &model_config())?;
    let features = run(
        root,
        &[
            "extract",
            "--model-name",
            "smoke",
            "--sample-rate",
            "40000",
            "--f0-method",
            "crepe-tiny",
            "--include-mutes",
            "0",
        ],
    )?;
    assert_eq!(features["speakers_id"], 2);
    Ok(())
}

#[test]
#[ignore = "runs real CPU training and writes temporary discriminator checkpoints"]
fn stop_between_saves_and_resume_next_batch() -> Result<()> {
    use std::{
        io::{BufRead, BufReader},
        process::Stdio,
    };
    tch::set_num_threads(2);
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    prepare(root)?;
    let exp = root.join("logs/smoke");
    let list = exp.join("filelist.txt");
    let row = fs::read_to_string(&list)?;
    fs::write(&list, format!("{}\n", row.trim()).repeat(4))?;
    let args = [
        "train",
        "--model-name",
        "smoke",
        "--sample-rate",
        "40000",
        "--save-every-epoch",
        "50",
        "--save-only-latest",
        "--no-save-every-weights",
        "--no-pretrained",
        "--batch-size",
        "1",
        "--total-epoch",
        "1",
    ];
    let mut child = command(root, &args)
        .arg("--stop-on-stdin")
        .env("APPLIO_PROGRESS", "never")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut log = String::new();
    for line in BufReader::new(child.stderr.take().unwrap()).lines() {
        let line = line?;
        if line.contains("1/4") {
            // The same EOF as Gradio. An in-flight second update can finish.
            drop(child.stdin.take());
        }
        log.push_str(&line);
        log.push('\n');
    }
    let out = child.wait_with_output()?;
    ensure!(out.status.success(), "{log}");
    let result: Value = serde_json::from_slice(&out.stdout)?;
    let result = &result["result"];
    assert_eq!(result["stopped"], true);
    assert_eq!(result["epoch"], 0);
    assert!(result["index"].is_null() && result["path"].is_null());
    let step = result["step"].as_u64().unwrap();
    assert!((1..4).contains(&step), "{log}");
    for name in ["G_2333333.pth", "D_2333333.pth"] {
        let meta = checkpoint::metadata(exp.join(name))?;
        assert_eq!(meta["iteration"], 0);
        assert_eq!(meta["step"], step);
        assert_eq!(meta["applio_partial"]["done"], step);
    }
    let resumed = command(root, &args).arg("--no-index").output()?;
    let log = String::from_utf8_lossy(&resumed.stderr);
    ensure!(resumed.status.success(), "{log}");
    assert!(
        log.contains(&format!("Resuming epoch 1 at batch {}/4", step + 1)),
        "{log}"
    );
    let result: Value = serde_json::from_slice(&resumed.stdout)?;
    assert_eq!(result["result"]["stopped"], false);
    for name in ["G_2333333.pth", "D_2333333.pth"] {
        let meta = checkpoint::metadata(exp.join(name))?;
        assert_eq!(meta["iteration"], 1);
        assert_eq!(meta["step"], 4);
        assert!(meta.get("applio_partial").is_none());
    }
    Ok(())
}

#[test]
#[ignore = "runs two full discriminator updates, writes temporary checkpoints and loads ONNX Runtime"]
fn scratch_training_resume_and_conversion() -> Result<()> {
    tch::set_num_threads(2);
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("test 音");
    prepare(&root)?;
    let exp = root.join("logs/smoke");
    for epoch in [1, 2] {
        let mut args = vec![
            "train",
            "--model-name",
            "smoke",
            "--sample-rate",
            "40000",
            "--save-every-epoch",
            "1",
            "--save-only-latest",
            "--no-pretrained",
            "--batch-size",
            "1",
            "--total-epoch",
        ];
        if epoch == 1 {
            args.push("1");
        } else {
            args.extend(["2", "--checkpointing"]);
        }
        let report = run(&root, &args)?;
        assert_eq!(report["step"], epoch);
        assert_eq!(report["first_epoch"], epoch);
        assert!(report["generator_loss"].as_f64().unwrap() > 0.);
        assert!(report["discriminator_loss"].as_f64().unwrap() > 0.);
        assert!(Path::new(report["index"].as_str().unwrap()).is_file());
    }
    let g = exp.join("G_2333333.pth");
    let ck = checkpoint::resume(&g, Device::Cpu)?;
    assert_eq!(ck.meta["iteration"], 2);
    assert_eq!(ck.optimizer.len(), ck.weights.len() * 2);
    assert!(ck.optimizer["m.emb_g.weight"].abs().max().double_value(&[]) > 0.);
    run(
        &root,
        &[
            "export-model",
            "--pth-path",
            "logs/smoke/G_2333333.pth",
            "--output-path",
            "voice.pth",
        ],
    )?;
    let voice = checkpoint::load(root.join("voice.pth"), Device::Cpu)?;
    assert_eq!(voice.meta["speakers_id"], 2);
    for (name, value) in &voice.weights {
        assert!(!name.starts_with("enc_q."));
        assert!(value.equal(&ck.weights[name].to_kind(Kind::Half)));
    }
    run(&root, &["model-onnx-export", "--pth-path", "voice.pth"])?;
    for model in ["voice.pth", "voice.onnx"] {
        let out = format!("{model}.wav");
        run(
            &root,
            &[
                "infer",
                "--input-path",
                "audio/1/test.wav",
                "--output-path",
                &out,
                "--pth-path",
                model,
                "--sid",
                "1",
                "--index-path",
                "logs/smoke/smoke.index",
                "--f0-method",
                "crepe-tiny",
            ],
        )?;
        let converted = Audio::load(root.join(out))?;
        assert_eq!(converted.rate, 40000);
        assert!((converted.duration() - 0.8).abs() < 0.03);
        assert!(converted.samples.iter().any(|s| s.abs() > 1e-4));
    }
    Ok(())
}
