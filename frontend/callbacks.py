"""Gradio callbacks. The CLI and all RVC operations live in Rust."""

from datetime import datetime, timedelta
import os
import subprocess
import sys

from frontend.applio_engine import EngineError, call, offline, query, release_idle


def _options(params):
    # Gradio may supply null for an unset control or a float for a speaker ID.
    result = {k: v for k, v in params.items() if v is not None}
    result["sid"] = int(result.get("sid") or 0)
    return result


def run_infer_script(
    pitch: int,
    index_rate: float,
    volume_envelope: float,
    protect: float,
    f0_method: str,
    input_path: str,
    output_path: str,
    pth_path: str,
    index_path: str,
    f0_autotune: bool,
    f0_autotune_strength: float,
    proposed_pitch: bool,
    proposed_pitch_threshold: float,
    export_format: str,
    embedder_model: str,
    embedder_model_custom: str = None,
    formant_shifting: bool = False,
    formant_qfrency: float = 1.0,
    formant_timbre: float = 1.0,
    sid: int = 0,
    inference_engine: str = None,
    onnx_precision: str = "auto",
    cleanup_mode: str = "off",
    cleanup_strength: float = 12,
    hsvc_ref_audio: str = None,
    hsvc_ref_encoder: str = None,
):
    params = _options(locals())
    result = offline(
        "infer",
        inputPath=params.pop("input_path"),
        outputPath=params.pop("output_path"),
        params=params,
    )
    return result["info"], result["outputPath"]


def run_batch_infer_script(
    pitch: int,
    index_rate: float,
    volume_envelope: float,
    protect: float,
    f0_method: str,
    input_folder: str,
    output_folder: str,
    pth_path: str,
    index_path: str,
    f0_autotune: bool,
    f0_autotune_strength: float,
    proposed_pitch: bool,
    proposed_pitch_threshold: float,
    export_format: str,
    embedder_model: str,
    embedder_model_custom: str = None,
    formant_shifting: bool = False,
    formant_qfrency: float = 1.0,
    formant_timbre: float = 1.0,
    sid: int = 0,
    inference_engine: str = None,
    onnx_precision: str = "auto",
    cleanup_mode: str = "off",
    cleanup_strength: float = 12,
    hsvc_ref_audio: str = None,
    hsvc_ref_encoder: str = None,
):
    params = _options(locals())
    return offline(
        "infer_batch",
        inputFolder=params.pop("input_folder"),
        outputFolder=params.pop("output_folder"),
        params=params,
    )["info"]


def run_tts_script(
    tts_file: str,
    tts_text: str,
    tts_voice: str,
    tts_rate: int,
    pitch: int,
    index_rate: float,
    volume_envelope: float,
    protect: float,
    f0_method: str,
    output_tts_path: str,
    output_rvc_path: str,
    pth_path: str,
    index_path: str,
    f0_autotune: bool,
    f0_autotune_strength: float,
    proposed_pitch: bool,
    proposed_pitch_threshold: float,
    export_format: str,
    embedder_model: str,
    embedder_model_custom: str = None,
    sid: int = 0,
    formant_shifting: bool = False,
    formant_qfrency: float = 1.0,
    formant_timbre: float = 1.0,
    cleanup_mode: str = "off",
    cleanup_strength: float = 12,
):
    params = _options(locals())
    speech = {
        "ttsFile": params.pop("tts_file", None),
        "ttsText": params.pop("tts_text", ""),
        "ttsVoice": params.pop("tts_voice", "") or "en-US-AnaNeural",
        "ttsRate": int(params.pop("tts_rate", 0)),
        "outputTtsPath": params.pop("output_tts_path"),
        "outputRvcPath": params.pop("output_rvc_path", None) if pth_path else None,
    }
    result = offline("tts", params=params, **speech)
    return result["info"], result["outputPath"]


def run_preprocess_script(
    model_name: str,
    dataset_path: str,
    sample_rate: int,
    cpu_cores: int,
    cut_preprocess: str,
    process_effects: bool,
    chunk_len: float,
    overlap_len: float,
    normalization_mode: str = "none",
):
    return call("preprocess", **locals())["message"]


def run_extract_script(
    model_name: str,
    f0_method: str,
    cpu_cores: int,
    gpu: int,
    sample_rate: int,
    embedder_model: str,
    embedder_model_custom: str = None,
    include_mutes: int = 2,
):
    release_idle()
    return call("extract", **locals())["message"]


def shutdown_after_training():
    os_name = sys.platform
    shutdown_time = None
    if os_name == "win32":
        delay_seconds = 300
        shutdown_time = datetime.now() + timedelta(seconds=delay_seconds)
        subprocess.run(["shutdown", "/s", "/t", str(delay_seconds)])
    elif os_name == "darwin":
        shutdown_time = datetime.now()
        os.system("osascript -e 'tell app \"System Events\" to shut down'")
    elif os_name.startswith("linux"):
        delay_minutes = 5
        shutdown_time = datetime.now() + timedelta(minutes=delay_minutes)
        os.system(f"shutdown -h +{delay_minutes}")
    else:
        print("Unsupported OS")
        return os_name, None
    return os_name, shutdown_time


def append_data_shutdown_log(
    model_name, total_epoch, batch_size, sample_rate, gpu, shutdown_time, os_name
):
    log_file = "training_shutdown_log.txt"
    log_entry = (
        f"[{datetime.now()}] "
        f"Model: {model_name} | "
        f"Epochs: {total_epoch} | "
        f"Batch: {batch_size} | "
        f"SR: {sample_rate} | "
        f"GPU: {gpu} | "
        f"OS: {os_name} | "
        f"Shutdown at: {shutdown_time}\n"
    )
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(log_entry)


def run_train_script(
    model_name: str,
    save_every_epoch: int,
    save_only_latest: bool,
    save_every_weights: bool,
    total_epoch: int,
    sample_rate: int,
    batch_size: int,
    gpu: int,
    pretrained: bool,
    cleanup: bool,
    index_algorithm: str = "Auto",
    cache_data_in_gpu: bool = False,
    custom_pretrained: bool = False,
    g_pretrained_path: str = None,
    d_pretrained_path: str = None,
    vocoder: str = "HiFi-GAN",
    checkpointing: bool = False,
    shutdown_check: bool = False,
    *,
    _training=None,
):
    params = locals().copy()
    params.pop("shutdown_check")
    if not pretrained or not custom_pretrained:
        for key in ("g_pretrained_path", "d_pretrained_path", "custom_pretrained"):
            params.pop(key)
    release_idle()
    response = call("train", **params)
    message = response["message"]
    if (
        shutdown_check
        and not response["result"].get("stopped")
        and not (_training and _training.stopped)
    ):
        os_name, shutdown_time = shutdown_after_training()
        append_data_shutdown_log(
            model_name,
            total_epoch,
            batch_size,
            sample_rate,
            gpu,
            shutdown_time,
            os_name,
        )
        message += f" Shutdown scheduled at {shutdown_time}"
    return message


def run_index_script(model_name: str, index_algorithm: str):
    return call("index", **locals())["message"]


def run_model_information_script(pth_path: str):
    return query("model_information", pthPath=os.fspath(pth_path))["message"]


def run_model_onnx_export_script(
    pth_path: str, output_path: str, is_half: bool = False, device: str = "cpu"
):
    return call("model-onnx-export", **locals())["message"]


def run_model_blender_script(
    model_name: str, pth_path_1: str, pth_path_2: str, ratio: float
):
    try:
        job = call("model-blender", **locals())
        return job["message"], job["result"]["path"]
    except (EngineError, OSError) as exc:
        return f"Model blending error: {exc}", None


def run_download_script(model_link: str):
    try:
        return call("download", model_link=model_link)["message"]
    except EngineError as exc:
        return f"An error occurred downloading the model. {exc}"


def run_prerequisites_script(
    pretraineds_hifigan: bool = True, models: bool = True, exe: bool = True
):
    return call("prerequisites", **locals())["message"]


def run_audio_analyzer_script(input_path: str, save_plot_path: str = None):
    result = offline("analyze_audio", inputPath=input_path, plotPath=save_plot_path)
    return result["info"], result["plot"]


def run_f0_script(audio_path: str, method: str):
    result = offline("f0_curve", inputPath=audio_path, method=method)
    return result["outputImage"], result["outputTxt"]
