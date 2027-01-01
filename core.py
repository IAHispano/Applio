import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
elif sys.platform == "win32":
    # Ensure virtualenv Scripts and torch DLL directories are accessible
    # for dynamic loading of ROCm and runtime libraries
    scripts_dir = os.path.dirname(sys.executable)
    if os.path.isdir(scripts_dir):
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(scripts_dir)
            except Exception:
                pass
        curr_path = os.environ.get("PATH", "")
        if scripts_dir.lower() not in curr_path.lower():
            os.environ["PATH"] = f"{scripts_dir};{curr_path}"

    venv_base = os.path.dirname(scripts_dir)
    torch_lib = os.path.join(venv_base, "Lib", "site-packages", "torch", "lib")
    if os.path.isdir(torch_lib):
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(torch_lib)
            except Exception:
                pass
        curr_path = os.environ.get("PATH", "")
        if torch_lib.lower() not in curr_path.lower():
            os.environ["PATH"] = f"{torch_lib};{curr_path}"

    os.environ.setdefault("MIOPEN_FIND_MODE", "2")
    os.environ.setdefault("MIOPEN_DEBUG_DISABLE_FIND_DB", "1")
    os.environ.setdefault("MIOPEN_LOG_LEVEL", "0")
    os.environ.setdefault("MIOPEN_ENABLE_LOGGING", "0")
    os.environ.setdefault("DISABLE_ADDMM_CUDA_LT", "1")
    os.environ.setdefault("AMD_COMGR_CACHE", "0")
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")
from functools import lru_cache
from datetime import datetime, timedelta

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.append(now_dir)

current_script_directory = os.path.dirname(os.path.realpath(__file__))
if current_script_directory not in sys.path:
    sys.path.append(current_script_directory)

from backend.lib.user_config import get_logs_dir, load_config
from backend.lib.sample_rate import resolve_sample_rate

logs_path = get_logs_dir()
python = sys.executable


def run_quiet(command, **kwargs):
    if os.name == "nt":
        # Keep the parent's console so spawned training/extraction workers can
        # write to it too. CREATE_NO_WINDOW detaches the process from it.
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        kwargs.setdefault("startupinfo", startupinfo)
    return subprocess.run(command, **kwargs)


@lru_cache(maxsize=1)
def load_voices_data():
    tts_path = os.path.join(
        current_script_directory, "backend", "lib", "tools", "tts_voices.json"
    )
    if os.path.exists(tts_path):
        try:
            with open(tts_path, "r", encoding="utf-8") as file:
                return json.load(file)
        except Exception:
            pass
    return []


voices_data = load_voices_data()
locales = list({voice["ShortName"] for voice in voices_data}) or ["en-US-AnaNeural"]


@lru_cache(maxsize=None)
def import_voice_converter():
    try:
        from backend.infer.infer import VoiceConverter

        return VoiceConverter()
    except ImportError as e:
        raise RuntimeError(
            f"Missing dependency: {e}. Please install requirements via 'pip install -r requirements.txt'"
        )


@lru_cache(maxsize=1)
def get_config():
    from backend.configs.config import Config

    return Config()


def pretrained_selector(vocoder: str, sample_rate: int):
    from backend.lib.tools.prerequisites_download import ensure_pretrained

    return ensure_pretrained(vocoder, sample_rate)


def _base_infer_kwargs(
    pitch=0,
    index_rate=0.3,
    volume_envelope=1.0,
    protect=0.33,
    f0_method="rmvpe",
    pth_path="",
    index_path="",
    f0_autotune=False,
    f0_autotune_strength=1.0,
    proposed_pitch=False,
    proposed_pitch_threshold=155.0,
    export_format="WAV",
    embedder_model="contentvec",
    embedder_model_custom=None,
    formant_shifting=False,
    formant_qfrency=1.0,
    formant_timbre=1.0,
    sid=0,
    inference_engine=None,
    onnx_precision="auto",
    cleanup_mode="off",
    cleanup_strength=12,
    cleanup_stage="input",
    noise_gate_db=-100.0,
    hsvc_auto_gain=True,
    hsvc_clarity=True,
    hsvc_ref_audio=None,
    hsvc_ref_encoder=None,
):
    return {
        "model_path": pth_path,
        "index_path": index_path,
        "volume_envelope": volume_envelope,
        "pitch": pitch,
        "index_rate": index_rate,
        "protect": protect,
        "f0_method": f0_method,
        "f0_autotune": f0_autotune,
        "f0_autotune_strength": f0_autotune_strength,
        "proposed_pitch": proposed_pitch,
        "proposed_pitch_threshold": proposed_pitch_threshold,
        "export_format": export_format,
        "embedder_model": embedder_model,
        "embedder_model_custom": embedder_model_custom,
        "formant_shifting": formant_shifting,
        "formant_qfrency": formant_qfrency,
        "formant_timbre": formant_timbre,
        "sid": sid,
        "inference_engine": inference_engine,
        "onnx_precision": onnx_precision,
        "cleanup_mode": cleanup_mode,
        "cleanup_strength": cleanup_strength,
        "cleanup_stage": cleanup_stage,
        "noise_gate_db": noise_gate_db,
        "hsvc_auto_gain": hsvc_auto_gain,
        "hsvc_clarity": hsvc_clarity,
        "hsvc_ref_audio": hsvc_ref_audio,
        "hsvc_ref_encoder": hsvc_ref_encoder,
    }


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
    cleanup_stage: str = "input",
    noise_gate_db: float = -100.0,
    hsvc_auto_gain: bool = True,
    hsvc_clarity: bool = True,
    hsvc_ref_audio: str = None,
    hsvc_ref_encoder: str = None,
):
    kwargs = _base_infer_kwargs(
        pitch=pitch,
        index_rate=index_rate,
        volume_envelope=volume_envelope,
        protect=protect,
        f0_method=f0_method,
        pth_path=pth_path,
        index_path=index_path,
        f0_autotune=f0_autotune,
        f0_autotune_strength=f0_autotune_strength,
        proposed_pitch=proposed_pitch,
        proposed_pitch_threshold=proposed_pitch_threshold,
        export_format=export_format,
        embedder_model=embedder_model,
        embedder_model_custom=embedder_model_custom,
        formant_shifting=formant_shifting,
        formant_qfrency=formant_qfrency,
        formant_timbre=formant_timbre,
        sid=sid,
        inference_engine=inference_engine,
        onnx_precision=onnx_precision,
        cleanup_mode=cleanup_mode,
        cleanup_strength=cleanup_strength,
        cleanup_stage=cleanup_stage,
        noise_gate_db=noise_gate_db,
        hsvc_auto_gain=hsvc_auto_gain,
        hsvc_clarity=hsvc_clarity,
        hsvc_ref_audio=hsvc_ref_audio,
        hsvc_ref_encoder=hsvc_ref_encoder,
    )
    kwargs["audio_input_path"] = input_path
    kwargs["audio_output_path"] = output_path
    infer_pipeline = import_voice_converter()
    infer_pipeline.convert_audio(**kwargs)
    return f"File {input_path} inferred successfully.", output_path.replace(
        ".wav", f".{export_format.lower()}"
    )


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
    cleanup_stage: str = "input",
    noise_gate_db: float = -100.0,
    hsvc_auto_gain: bool = True,
    hsvc_clarity: bool = True,
    hsvc_ref_audio: str = None,
    hsvc_ref_encoder: str = None,
):
    kwargs = _base_infer_kwargs(
        pitch=pitch,
        index_rate=index_rate,
        volume_envelope=volume_envelope,
        protect=protect,
        f0_method=f0_method,
        pth_path=pth_path,
        index_path=index_path,
        f0_autotune=f0_autotune,
        f0_autotune_strength=f0_autotune_strength,
        proposed_pitch=proposed_pitch,
        proposed_pitch_threshold=proposed_pitch_threshold,
        export_format=export_format,
        embedder_model=embedder_model,
        embedder_model_custom=embedder_model_custom,
        formant_shifting=formant_shifting,
        formant_qfrency=formant_qfrency,
        formant_timbre=formant_timbre,
        sid=sid,
        inference_engine=inference_engine,
        onnx_precision=onnx_precision,
        cleanup_mode=cleanup_mode,
        cleanup_strength=cleanup_strength,
        cleanup_stage=cleanup_stage,
        noise_gate_db=noise_gate_db,
        hsvc_auto_gain=hsvc_auto_gain,
        hsvc_clarity=hsvc_clarity,
        hsvc_ref_audio=hsvc_ref_audio,
        hsvc_ref_encoder=hsvc_ref_encoder,
    )
    kwargs["audio_input_paths"] = input_folder
    kwargs["audio_output_path"] = output_folder
    infer_pipeline = import_voice_converter()
    infer_pipeline.convert_audio_batch(**kwargs)
    return f"Files from {input_folder} inferred successfully."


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
    cleanup_stage: str = "output",
    noise_gate_db: float = -100.0,
    tts_mode: str = "auto",
    hstts_model: str = None,
    hstts_language: str = "en",
    hstts_speaker: str = None,
    hstts_decoder: str = None,
    hstts_voice_source: str = "default",
    hstts_ref_audio: str = None,
    hstts_ref_encoder: str = None,
    hstts_steps: int = 12,
    hsvc_auto_gain: bool = True,
    hsvc_clarity: bool = True,
):
    if tts_mode not in ("auto", "hsvc-native", "edge-hsvc", "edge-rvc"):
        raise ValueError(f"Unknown text-to-speech route: {tts_mode}")
    if not output_tts_path:
        raise ValueError("Choose where to save the synthesized audio.")

    if tts_mode == "hsvc-native":
        from backend.architectures.hsvc import require_hsvc
        from backend.architectures.hsvc.tts import (
            resolve_hstts_model,
            resolve_hsvc_ref_encoder,
            resolve_hsvc_v5_base,
        )

        voice_source = str(hstts_voice_source or "default").strip().lower()
        if voice_source not in ("default", "custom", "oneshot"):
            raise ValueError(f"Unknown native HSVC voice source: {hstts_voice_source}")

        ref_audio = str(hstts_ref_audio).strip() if hstts_ref_audio else ""
        if voice_source == "custom":
            if not pth_path or not Path(pth_path).expanduser().is_file():
                raise ValueError(
                    "Choose your fine-tuned HSVC checkpoint under Voice Model."
                )
            hstts_decoder = str(Path(pth_path).expanduser())
        elif voice_source == "oneshot":
            if not ref_audio or not Path(ref_audio).expanduser().is_file():
                raise ValueError(
                    "Upload a 3–10 s reference audio clip for One-Shot TTS."
                )
            ref_audio = str(Path(ref_audio).expanduser().resolve())
            if not hstts_decoder and pth_path and Path(pth_path).expanduser().is_file():
                hstts_decoder = str(Path(pth_path).expanduser())

        if Path(output_tts_path).suffix.lower() != ".wav":
            raise ValueError("Native HSVC text-to-speech exports a .wav file.")
        text = (
            Path(tts_file).expanduser().read_text(encoding="utf-8-sig")
            if tts_file
            else (tts_text or "")
        )
        if not text.strip():
            raise ValueError("Enter text or choose a UTF-8 text file.")
        require_hsvc()
        checkpoint = resolve_hstts_model(hstts_model)
        output = Path(output_tts_path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        steps_val = max(1, int(hstts_steps or 12))
        cmd = [
            python,
            "-m",
            "hsvc.cli",
            "tts",
            "--tts-model",
            str(checkpoint),
            "--lang",
            hstts_language or "en",
            "--steps",
            str(steps_val),
            "--pitch",
            str(pitch),
            "--length-scale",
            str(2 ** (-tts_rate / 100)),
            f"--text={text}",
        ]
        if voice_source == "oneshot":
            ref_enc_path = resolve_hsvc_ref_encoder(hstts_ref_encoder)
            cmd.extend(["--ref-audio", ref_audio, "--ref-encoder", str(ref_enc_path)])
            if not hstts_decoder:
                hstts_decoder = str(resolve_hsvc_v5_base())
            local_rmvpe = os.path.join(
                current_script_directory, "models", "predictors", "rmvpe.pt"
            )
            if os.path.isfile(local_rmvpe):
                cmd.extend(["--rmvpe-path", local_rmvpe])
            local_spin = os.path.join(
                current_script_directory, "models", "embedders", "spin-v2"
            )
            if os.path.isfile(os.path.join(local_spin, "pytorch_model.bin")):
                cmd.extend(["--embedder", local_spin])
        elif hstts_speaker and str(hstts_speaker).strip():
            cmd.extend(["--speaker", str(hstts_speaker).strip()])
        if hstts_decoder and str(hstts_decoder).strip():
            cmd.extend(["--hsvc-model", str(hstts_decoder).strip()])
        with TemporaryDirectory(dir=output.parent) as temp_dir:
            staged = Path(temp_dir) / "speech.wav"
            result = run_quiet(
                [*cmd, "--output", str(staged)], capture_output=True, text=True
            )
            if result.returncode or not staged.is_file():
                raise RuntimeError(
                    result.stderr.strip() or "Native HSVC text-to-speech failed."
                )
            staged.replace(output)
        return "Text synthesized with native HSVC.", str(output)

    expected_architecture = {"edge-hsvc": "HSVC", "edge-rvc": "RVC"}.get(tts_mode)
    if expected_architecture and (
        not pth_path or not os.path.isfile(pth_path) or not output_rvc_path
    ):
        raise ValueError(
            f"Choose a {expected_architecture} voice checkpoint and an output path for the conversion."
        )
    convert = bool(output_rvc_path and pth_path and os.path.isfile(pth_path))
    if convert:
        output_rvc_path = os.path.splitext(output_rvc_path)[0] + ".wav"
        converted_path = (
            os.path.splitext(output_rvc_path)[0] + "." + export_format.lower()
        )
        if Path(output_tts_path).resolve() in (
            Path(output_rvc_path).resolve(),
            Path(converted_path).resolve(),
        ):
            raise ValueError(
                "Use different paths for the source speech and converted audio."
            )

    tts_script_path = os.path.join(
        current_script_directory, "backend", "lib", "tools", "tts.py"
    )

    cmd = [
        python,
        tts_script_path,
        f"--tts-text={tts_text or ''}",
        "--tts-voice",
        tts_voice or "en-US-AnaNeural",
        "--tts-rate",
        str(tts_rate),
        "--output-tts-path",
        output_tts_path,
    ]
    if tts_file and os.path.exists(tts_file):
        cmd.extend(["--tts-file", tts_file])

    result = run_quiet(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        err_msg = result.stderr.strip()
        if "No module named" in err_msg:
            pkg = err_msg.split("No module named")[-1].strip().strip("'\"")
            raise RuntimeError(
                f"Missing Python package '{pkg}'. Please run: pip install -r requirements.txt"
            )
        raise RuntimeError(err_msg or f"TTS failed with code {result.returncode}")

    if convert:
        Path(output_rvc_path).resolve().parent.mkdir(parents=True, exist_ok=True)
        infer_pipeline = import_voice_converter()
        output = infer_pipeline.convert_audio(
            pitch=pitch,
            index_rate=index_rate,
            volume_envelope=volume_envelope,
            protect=protect,
            f0_method=f0_method,
            audio_input_path=output_tts_path,
            audio_output_path=output_rvc_path,
            model_path=pth_path,
            index_path=index_path or "",
            expected_architecture=expected_architecture,
            hsvc_auto_gain=hsvc_auto_gain,
            hsvc_clarity=hsvc_clarity,
            f0_autotune=f0_autotune,
            f0_autotune_strength=f0_autotune_strength,
            proposed_pitch=proposed_pitch,
            proposed_pitch_threshold=proposed_pitch_threshold,
            formant_shifting=formant_shifting,
            formant_qfrency=formant_qfrency,
            formant_timbre=formant_timbre,
            cleanup_mode=cleanup_mode,
            cleanup_strength=cleanup_strength,
            cleanup_stage="output",
            export_format=export_format,
            embedder_model=embedder_model,
            embedder_model_custom=embedder_model_custom,
            sid=sid,
        )
        if not output or not os.path.isfile(output):
            raise RuntimeError(
                f"Voice conversion could not export {export_format} audio."
            )
        return "Text synthesized and converted successfully.", output

    if cleanup_mode != "off":
        from backend.lib.tools.audio_cleanup import cleanup_file

        cleanup_file(output_tts_path, cleanup_mode, cleanup_strength)
    return f"Text synthesized successfully.", output_tts_path


def run_hsvc_prepare_script(
    model_name: str,
    dataset_path: str,
    sample_rate,
    cpu_cores: int,
    gpu: str = "0",
    cut_preprocess: str = "Automatic",
    process_effects: bool = False,
    chunk_len: float = 6.0,
    overlap_len: float = 0.3,
    normalization_mode: str = "active_rms",
    embedder_model: str = "spin-v2",
    embedder_model_custom: str = None,
    f0_method: str = "rmvpe",
    filter_bad_slices: bool = True,
    batch_size: int = 8,
):
    from backend.architectures.hsvc import require_hsvc

    require_hsvc()
    exp_dir = os.path.join(logs_path, model_name)

    embedder_subdirs = {
        "contentvec": "contentvec",
        "spin": "spin",
        "spin-v2": "spin-v2",
        "chinese-hubert-base": "chinese_hubert_base",
        "japanese-hubert-base": "japanese_hubert_base",
        "korean-hubert-base": "korean_hubert_base",
    }
    chosen_label = (
        embedder_model_custom
        if embedder_model == "custom" and embedder_model_custom
        else embedder_model
    )
    resolved_embedder = embedder_model
    if (
        embedder_model == "custom"
        and embedder_model_custom
        and os.path.isdir(embedder_model_custom)
    ):
        resolved_embedder = embedder_model_custom
    else:
        sub = embedder_subdirs.get(str(embedder_model).lower())
        if sub:
            local_emb = os.path.join(
                current_script_directory, "models", "embedders", sub
            )
            if os.path.isfile(os.path.join(local_emb, "pytorch_model.bin")):
                resolved_embedder = local_emb

    local_rmvpe = os.path.join(
        current_script_directory, "models", "predictors", "rmvpe.pt"
    )
    local_swift = os.path.join(
        current_script_directory, "models", "predictors", "swift.onnx"
    )
    norm_arg = str(normalization_mode or "active_rms").strip().lower()
    if norm_arg not in ("active_rms", "pre", "post", "none"):
        norm_arg = "active_rms"

    f0_arg = str(f0_method or "rmvpe").strip().lower().replace("-", "_")
    if f0_arg not in ("rmvpe", "rmvpe_high", "swiftf0", "hybrid", "hspe", "hspe_fast"):
        f0_arg = "rmvpe"
    try:
        from hsvc.vc.prepare import F0_METHODS as _prepare_f0_methods

        if _prepare_f0_methods and f0_arg not in _prepare_f0_methods:
            print(
                f"[HSVC] Installed hsvc does not support f0_method='{f0_arg}'; falling back to 'rmvpe'. "
                'Upgrade with: pip install -U "hsvc[train,faiss,tts]>=5.2.6,<6.0.0"'
            )
            f0_arg = "rmvpe"
    except Exception:
        pass
    local_hspe = os.path.join(
        current_script_directory,
        "models",
        "predictors",
        (
            "hspe_fast_v2.1.0.onnx"
            if f0_arg == "hspe_fast"
            else "hspe_offline_v2.1.0.onnx"
        ),
    )

    sr_arg = (
        "auto" if str(sample_rate).strip().lower() == "auto" else str(int(sample_rate))
    )
    command = [
        python,
        "-m",
        "hsvc.cli",
        "prepare",
        "--dataset-dir",
        str(dataset_path),
        "--exp-dir",
        str(exp_dir),
        "--sample-rate",
        sr_arg,
        "--cut-mode",
        str(cut_preprocess),
        "--normalization",
        norm_arg,
        "--chunk-len",
        str(float(chunk_len)),
        "--overlap-len",
        str(float(overlap_len)),
        "--embedder",
        str(resolved_embedder),
        "--embedder-label",
        str(chosen_label),
        "--f0-method",
        f0_arg,
        "--gpu",
        str(gpu),
        "--workers",
        str(max(1, min(int(cpu_cores), 8))),
        "--batch-size",
        str(max(1, int(batch_size))),
        "--overwrite",
    ]
    if process_effects:
        command.append("--highpass")
    if filter_bad_slices:
        command.append("--filter-bad-slices")
    if os.path.isfile(local_rmvpe):
        command.extend(["--rmvpe-path", local_rmvpe])
    if os.path.isfile(local_swift):
        command.extend(["--swift-path", local_swift])
    if f0_arg in ("hspe", "hspe_fast") and os.path.isfile(local_hspe):
        command.extend(["--hspe-path", local_hspe])

    result = run_quiet(command)
    if result.returncode != 0:
        return f"Preparation failed for HSVC model {model_name}. Please check the console logs for more details."

    qa_path = os.path.join(exp_dir, "hsvc_prepared", "dataset_qa.json")
    if os.path.isfile(qa_path):
        try:
            with open(qa_path, "r", encoding="utf-8") as f:
                qa = json.load(f)
            lines = [
                f"Model {model_name} prepared (HSVC single-pass, sr={qa.get('sample_rate', sr_arg)} Hz, f0={qa.get('f0_method', f0_arg)}): "
                f"{qa.get('num_slices', 0)} slices ({qa.get('total_duration_hms', '00:00:00')}, "
                f"median {qa.get('median_slice_sec', 0):.1f}s, "
                f"BW {qa.get('median_effective_bw_hz', 0)/1000.0:.1f} kHz, "
                f"SNR {qa.get('median_snr_db', 0):.1f} dB, "
                f"Q={qa.get('median_quality_score', 1.0):.2f}). Ready to train!"
            ]
            for warn in qa.get("warnings", []):
                lines.append(f"Warning: {warn}")
            return "\n".join(lines)
        except Exception:
            pass
    return f"Model {model_name} prepared (HSVC single-pass) successfully."


def run_preprocess_script(
    model_name: str,
    dataset_path: str,
    sample_rate,
    cpu_cores: int,
    cut_preprocess: str,
    process_effects: bool,
    chunk_len: float,
    overlap_len: float,
    normalization_mode: str = "none",
):
    sample_rate = resolve_sample_rate(sample_rate, dataset_path)
    preprocess_script_path = os.path.join(
        current_script_directory, "backend", "train", "preprocess", "preprocess.py"
    )
    command = [
        python,
        preprocess_script_path,
        *map(
            str,
            [
                os.path.join(logs_path, model_name),
                dataset_path,
                sample_rate,
                cpu_cores,
                cut_preprocess,
                process_effects,
                chunk_len,
                overlap_len,
                normalization_mode,
            ],
        ),
    ]
    result = run_quiet(command)
    if result.returncode != 0:
        return f"Preprocessing failed for model {model_name}. Please check the console logs for more details."
    return f"Model {model_name} preprocessed successfully."


def run_extract_script(
    model_name: str,
    f0_method: str,
    cpu_cores: int,
    gpu: int,
    sample_rate,
    embedder_model: str,
    embedder_model_custom: str = None,
    include_mutes: int = 2,
):
    model_path = os.path.join(logs_path, model_name)
    sample_rate = resolve_sample_rate(
        sample_rate, os.path.join(model_path, "sliced_audios")
    )
    extract = os.path.join(
        current_script_directory, "backend", "train", "extract", "extract.py"
    )

    command_1 = [
        python,
        extract,
        *map(
            str,
            [
                model_path,
                f0_method,
                cpu_cores,
                gpu,
                sample_rate,
                embedder_model,
                embedder_model_custom,
                include_mutes,
            ],
        ),
    ]

    result = run_quiet(command_1)
    if result.returncode != 0:
        return f"Feature extraction failed for model {model_name}. Please check the console logs for more details."
    return f"Model {model_name} extracted successfully."


def shutdown_after_training():
    os_name = sys.platform
    shutdown_time = None
    if os_name == "win32":
        delay_seconds = 300
        shutdown_time = datetime.now() + timedelta(seconds=delay_seconds)
        run_quiet(["shutdown", "/s", "/t", str(delay_seconds)])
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
    architecture: str = "RVC",
):
    if str(architecture).upper() == "HSVC" or str(vocoder).upper() == "HSVC":
        from backend.architectures.hsvc import require_hsvc

        require_hsvc()
        is_auto_sr = str(sample_rate).strip().lower() == "auto"
        if is_auto_sr:
            sr_cli_arg = "auto"
        else:
            sr_int = int(sample_rate)
            if sr_int < 16000 or sr_int > 48000:
                raise ValueError(
                    f"HSVC supports sample rates in 16000–48000 Hz or 'auto' (got {sample_rate})."
                )
            sr_cli_arg = str(sr_int)
        if pretrained:
            if custom_pretrained:
                pg = (g_pretrained_path or "").strip()
                pd = (d_pretrained_path or "").strip()
                if not pg:
                    print(
                        "[HSVC] Empty pretrained generator path -> training a new HSVC pretrained from scratch.",
                        flush=True,
                    )
                    pg, pd = "", ""
                else:
                    if not (os.path.isfile(pg) and os.path.getsize(pg) > 0):
                        raise ValueError(
                            "Custom pretrained HSVC generator file must exist and be non-empty."
                        )
                    if pd and not (os.path.isfile(pd) and os.path.getsize(pd) > 0):
                        raise ValueError(
                            "Custom pretrained HSVC discriminator file must exist and be non-empty."
                        )
            else:
                pg, pd = pretrained_selector("HSVC", sr_cli_arg)
        else:
            pg, pd = "", ""

        try:
            configured_precision = (
                str(load_config().get("precision", "auto") or "auto").strip().lower()
            )
        except Exception:
            configured_precision = "auto"
        if configured_precision not in ("auto", "fp32", "fp16", "bf16"):
            configured_precision = "auto"

        exp_dir = os.path.join(logs_path, model_name)
        command = [
            python,
            "-m",
            "hsvc.cli",
            "train",
            "--exp-dir",
            exp_dir,
            "--model-name",
            str(model_name),
            "--sample-rate",
            sr_cli_arg,
            "--epochs",
            str(total_epoch),
            "--save-every-epoch",
            str(save_every_epoch),
            "--batch-size",
            str(batch_size),
            "--base-package",
            str(pg),
            "--base-discriminator",
            str(pd),
            "--gpu",
            str(gpu),
        ]
        try:
            import inspect
            from hsvc.vc.train import train_hsvc as _train_hsvc_fn

            if "precision" in inspect.signature(_train_hsvc_fn).parameters:
                command.extend(["--precision", configured_precision])
        except Exception:
            pass
        if save_only_latest:
            command.append("--save-only-latest")
        if save_every_weights:
            command.append("--save-every-weights")
        if cleanup:
            command.append("--cleanup")
        if cache_data_in_gpu:
            command.append("--cache-data-in-gpu")
        if str(index_algorithm or "").strip().lower() == "skip":
            command.append("--no-embed-index")

        train_env = os.environ.copy()
        train_env.setdefault("HSVC_PRECISION", configured_precision)
        result = run_quiet(command, env=train_env)
        if result.returncode != 0:
            return f"HSVC training failed for model {model_name}. Please check the console logs for more details."
        if shutdown_check:
            os_name, shutdown_datetime = shutdown_after_training()
            append_data_shutdown_log(
                model_name=model_name,
                total_epoch=total_epoch,
                batch_size=batch_size,
                sample_rate=sample_rate,
                gpu=gpu,
                shutdown_time=shutdown_datetime,
                os_name=os_name,
            )
            return f"HSVC model {model_name} trained successfully. Shutdown scheduled at {shutdown_datetime}"
        return f"HSVC model {model_name} trained successfully."

    sample_rate = resolve_sample_rate(
        sample_rate, os.path.join(logs_path, model_name, "sliced_audios")
    )

    if int(sample_rate) == 44100:
        raise click.BadParameter(
            "44.1 kHz training is only supported by HSVC.", param_hint="--sample-rate"
        )

    if pretrained:
        if not custom_pretrained:
            pg, pd = pretrained_selector(str(vocoder), int(sample_rate))
        else:
            if g_pretrained_path is None or d_pretrained_path is None:
                raise ValueError(
                    "Please provide the path to the pretrained G and D models."
                )
            pg, pd = g_pretrained_path, d_pretrained_path
            if not all(
                path and os.path.isfile(path) and os.path.getsize(path) > 0
                for path in (pg, pd)
            ):
                raise ValueError(
                    "Custom pretrained G and D files must exist and be non-empty."
                )
    else:
        pg, pd = "", ""

    train_script_path = os.path.join(
        current_script_directory, "backend", "architectures", "rvc", "train.py"
    )
    command = [
        python,
        train_script_path,
        *map(
            str,
            [
                model_name,
                save_every_epoch,
                total_epoch,
                pg,
                pd,
                gpu,
                batch_size,
                sample_rate,
                save_only_latest,
                save_every_weights,
                cache_data_in_gpu,
                cleanup,
                vocoder,
                checkpointing,
            ],
        ),
    ]
    result = run_quiet(command)
    if result.returncode != 0:
        return f"Training failed for model {model_name}. Please check the console logs for more details."

    run_index_script(model_name, index_algorithm)

    if shutdown_check:
        os_name, shutdown_datetime = shutdown_after_training()
        append_data_shutdown_log(
            model_name=model_name,
            total_epoch=total_epoch,
            batch_size=batch_size,
            sample_rate=sample_rate,
            gpu=gpu,
            shutdown_time=shutdown_datetime,
            os_name=os_name,
        )
        print(
            f"Model {model_name} trained successfully. Shutdown scheduled at {shutdown_datetime}"
        )
        return f"Model {model_name} trained successfully. Shutdown scheduled at {shutdown_datetime}"

    return f"Model {model_name} trained successfully."


def run_index_script(model_name: str, index_algorithm: str):
    index_script_path = os.path.join(
        current_script_directory, "backend", "train", "process", "extract_index.py"
    )
    command = [
        python,
        index_script_path,
        os.path.join(logs_path, model_name),
        index_algorithm,
    ]
    result = run_quiet(command)
    if result.returncode != 0:
        return f"Index generation failed for model {model_name}. Make sure you have enough GPU available to generate the Index file."
    return f"Index file for model {model_name} generated successfully."


def run_model_information_script(pth_path: str):
    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"Model file not found: '{pth_path}'")
    try:
        from backend.train.process.model_information import (
            model_information as model_info,
        )

        info = model_info(pth_path)
        print(info)
        return info
    except ImportError as e:
        raise RuntimeError(
            f"Missing dependency: {e}. Please install requirements: pip install -r requirements.txt"
        )


def run_model_onnx_export_script(
    pth_path: str, output_path: str, is_half: bool = False, device: str = "cpu"
):
    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"Model file not found: '{pth_path}'")
    if not output_path:
        output_path = pth_path.replace(".pth", ".onnx")
    try:
        from backend.lib.tools.onnx_export import onnx_exporter

        info = onnx_exporter(pth_path, output_path, is_half=is_half, device=device)
        print(info)
        return info
    except ImportError as e:
        raise RuntimeError(
            f"Missing dependency: {e}. Please install requirements: pip install -r requirements.txt"
        )


def run_model_blender_script(
    model_name: str, pth_path_1: str, pth_path_2: str, ratio: float
):
    from backend.train.process.model_blender import model_blender as blender

    message, model_blended = blender(model_name, pth_path_1, pth_path_2, ratio)
    return message, model_blended


def run_tensorboard_script():
    from backend.lib.tools.launch_tensorboard import launch_tensorboard_pipeline

    launch_tensorboard_pipeline()


def run_download_script(model_link: str):
    try:
        from backend.lib.tools.model_download import model_download_pipeline

        result = model_download_pipeline(model_link)
        if result == "Error" or result is None:
            return "An error occurred downloading the model. Please check the console logs for more details."
        return "Model downloaded successfully."
    except ImportError as e:
        raise RuntimeError(
            f"Missing dependency: {e}. Please install requirements: pip install -r requirements.txt"
        )


def run_prerequisites_script(
    pretraineds_hifigan: bool = True, models: bool = True, exe: bool = True
):
    try:
        from backend.lib.tools.prerequisites_download import (
            prequisites_download_pipeline,
        )

        prequisites_download_pipeline(pretraineds_hifigan, models, exe)
        return "Prerequisites downloaded and installed successfully."
    except ImportError as e:
        raise RuntimeError(
            f"Missing dependency: {e}. Please install requirements: pip install -r requirements.txt"
        )


def run_audio_analyzer_script(
    input_path: str, save_plot_path: str = os.path.join(logs_path, "audio_analysis.png")
):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Audio file not found: '{input_path}'")
    try:
        from backend.lib.tools.analyzer import analyze_audio

        audio_info, plot_path = analyze_audio(input_path, save_plot_path)
        print(
            f"Audio info of {input_path}: {audio_info}\n"
            f"Audio file analyzed successfully. Plot saved at: {plot_path}"
        )
        return audio_info, plot_path
    except ImportError as e:
        raise RuntimeError(
            f"Missing dependency: {e}. Please install requirements: pip install -r requirements.txt"
        )


import click


def _get_version():
    config_path = os.path.join(
        current_script_directory, "assets", "config_template.json"
    )
    try:
        with open(config_path, encoding="utf-8") as f:
            return json.load(f).get("version", "unknown")
    except (FileNotFoundError, json.JSONDecodeError):
        return "unknown"


VERSION = _get_version()


def _infer_opts(func):
    """Core inference options shared by infer, batch_infer and tts."""
    opts = [
        click.option(
            "--cleanup-mode",
            type=click.Choice(["off", "light", "speech"]),
            default="off",
            help="Optional file noise reduction. Speech may remove singing.",
        ),
        click.option(
            "--cleanup-strength",
            type=click.FloatRange(1, 30),
            default=12,
            help="Noise reduction limit in dB.",
        ),
        click.option(
            "--cleanup-stage",
            type=click.Choice(["input", "output", "both"]),
            default="input",
            help="Apply cleanup to input (prevents metallic noise), output (removes dataset noise), or both.",
        ),
        click.option(
            "--noise-gate-db",
            type=click.FloatRange(-100, -20),
            default=-100.0,
            help="Smooth background noise gate threshold in dB (-100 disables). Safe for speech and singing.",
        ),
        click.option(
            "--pitch",
            type=click.IntRange(-24, 24),
            default=0,
            help="Set the pitch of the audio. Higher values result in a higher pitch.",
        ),
        click.option(
            "--index-rate",
            type=click.FloatRange(0, 1),
            default=0.3,
            help="Control the influence of the index file on the output.",
        ),
        click.option(
            "--hsvc-auto-gain/--no-hsvc-auto-gain",
            default=True,
            help="Raise quiet HSVC conversions toward -16 LUFS, by up to 6 dB.",
        ),
        click.option(
            "--hsvc-clarity/--no-hsvc-clarity",
            default=True,
            help="Preserve consonant detail and rapid changes in energy in HSVC.",
        ),
        click.option(
            "--volume-envelope",
            type=click.FloatRange(0, 1),
            default=1.0,
            help="Control the blending of the output's volume envelope.",
        ),
        click.option(
            "--protect",
            type=click.FloatRange(0, 0.5),
            default=0.33,
            help="Protect consonants and breathing sounds from artifacts.",
        ),
        click.option(
            "--f0-method",
            type=click.Choice(
                [
                    "auto",
                    "crepe",
                    "rmvpe",
                    "fcpe",
                    "swift",
                    "hspe",
                    "hspe-fast",
                    "hybrid[crepe+rmvpe]",
                    "hybrid[crepe+fcpe]",
                    "hybrid[rmvpe+fcpe]",
                    "hybrid[crepe+rmvpe+fcpe]",
                ]
            ),
            default="rmvpe",
            help="Pitch extraction algorithm (default: rmvpe; auto uses RMVPE and checks uncertain HSVC notes with SwiftF0).",
        ),
        click.option(
            "--f0-autotune",
            is_flag=True,
            default=False,
            help="Apply a light autotune to the inferred audio.",
        ),
        click.option(
            "--f0-autotune-strength",
            type=click.FloatRange(0, 1),
            default=1.0,
            help="Autotune strength (higher = more chromatic snap).",
        ),
        click.option(
            "--proposed-pitch",
            is_flag=True,
            default=False,
            help="Enable proposed pitch adjustment.",
        ),
        click.option(
            "--proposed-pitch-threshold",
            type=click.FloatRange(50, 1199),
            default=155.0,
            help="Proposed pitch threshold value.",
        ),
        click.option(
            "--export-format",
            type=click.Choice(["WAV", "MP3", "FLAC", "OGG", "M4A"]),
            default="WAV",
            help="Output audio format.",
        ),
        click.option(
            "--embedder-model",
            type=click.Choice(
                [
                    "contentvec",
                    "spin",
                    "spin-v2",
                    "chinese-hubert-base",
                    "japanese-hubert-base",
                    "korean-hubert-base",
                    "custom",
                ]
            ),
            default="contentvec",
            help="Model used for generating speaker embeddings.",
        ),
        click.option(
            "--embedder-model-custom",
            type=str,
            default=None,
            help="Path to a custom embedding model (only when --embedder-model is 'custom').",
        ),
        click.option(
            "--sid", type=int, default=0, help="Speaker ID for multi-speaker models."
        ),
    ]
    for opt in reversed(opts):
        func = opt(func)
    return func


def _formant_opts(func):
    """Formant options shared by infer and batch_infer."""
    opts = [
        click.option(
            "--formant-shifting",
            is_flag=True,
            default=False,
            help="Apply formant shifting to the input audio.",
        ),
        click.option(
            "--formant-qfrency",
            type=float,
            default=1.0,
            help="Formant shift frequency.",
        ),
        click.option(
            "--formant-timbre", type=float, default=1.0, help="Formant shift timbre."
        ),
    ]
    for opt in reversed(opts):
        func = opt(func)
    return func


@click.group(invoke_without_command=True)
@click.version_option(
    version=VERSION, prog_name="Applio", message="%(prog)s v%(version)s"
)
@click.pass_context
def cli(ctx):
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())
        ctx.exit()


@cli.command()
@click.option("--input-path", required=True, help="Full path to the input audio file.")
@click.option(
    "--output-path", required=True, help="Full path to the output audio file."
)
@click.option(
    "--pth-path",
    default="",
    help="Full path to the HSVC or RVC model file (.pth). Optional when --hsvc-ref-audio is set (auto-uses HSVC V5 base).",
)
@click.option("--index-path", default="", help="Full path to the index file (.index).")
@click.option(
    "--hsvc-ref-audio",
    default=None,
    help="Optional 3–10 s reference audio clip for HSVC V5 One-Shot / vocal-color conversion.",
)
@click.option(
    "--hsvc-ref-encoder",
    default=None,
    help="Optional path to HSVCReferenceEncoder .pth (auto-downloads V5 ref encoder by default).",
)
@_infer_opts
@_formant_opts
def infer(**kwargs):
    """Run voice conversion on a single audio file."""
    result = run_infer_script(**kwargs)
    click.echo(result[0])


@cli.command()
@click.option(
    "--input-folder", required=True, help="Folder containing input audio files."
)
@click.option(
    "--output-folder", required=True, help="Folder for saving output audio files."
)
@click.option(
    "--pth-path",
    default="",
    help="Full path to the HSVC or RVC model file (.pth). Optional when --hsvc-ref-audio is set.",
)
@click.option("--index-path", default="", help="Full path to the index file (.index).")
@click.option(
    "--hsvc-ref-audio",
    default=None,
    help="Optional 3–10 s reference audio clip for HSVC V5 One-Shot batch conversion.",
)
@click.option(
    "--hsvc-ref-encoder",
    default=None,
    help="Optional path to HSVCReferenceEncoder .pth (auto-downloads V5 ref encoder by default).",
)
@_infer_opts
@_formant_opts
def batch_infer(**kwargs):
    """Run voice conversion on multiple audio files in a folder."""
    result = run_batch_infer_script(**kwargs)
    click.echo(result)


@cli.command()
@click.option(
    "--tts-mode",
    type=click.Choice(["auto", "hsvc-native", "edge-hsvc", "edge-rvc"]),
    default="auto",
    help="Native HSVC synthesis or Edge TTS followed by voice conversion.",
)
@click.option(
    "--hstts-model",
    help="Native HSTTS .pth checkpoint. Downloads HSTTS-Base-48k_v5_31M by default.",
)
@click.option(
    "--hstts-language", default="en", help="Language for native HSVC synthesis."
)
@click.option("--hstts-speaker", help="Native HSVC speaker name or ID.")
@click.option(
    "--hstts-decoder", help="Optional compatible HSVC voice checkpoint or variant."
)
@click.option(
    "--hstts-voice-source",
    type=click.Choice(["default", "custom", "oneshot"]),
    default="default",
    help="Native HSVC TTS mode: built-in voices, custom fine-tuned HSVC model, or one-shot reference audio.",
)
@click.option(
    "--hstts-ref-audio",
    default=None,
    help="3–10 s reference audio clip for Native HSVC One-Shot TTS.",
)
@click.option(
    "--hstts-ref-encoder",
    default=None,
    help="Optional path to HSVCReferenceEncoder .pth for One-Shot TTS.",
)
@click.option(
    "--hstts-steps",
    type=click.IntRange(1, 64),
    default=12,
    help="OT-CFM sampling steps for Native HSVC TTS (default: 12).",
)
@click.option("--tts-file", default="", help="File with text to be synthesized.")
@click.option("--tts-text", default="", help="Text to be synthesized.")
@click.option(
    "--tts-voice",
    default="en-US-AnaNeural",
    type=click.Choice(locales, case_sensitive=False),
    help="Voice to use for TTS synthesis.",
)
@click.option(
    "--tts-rate",
    type=click.IntRange(-100, 100),
    default=0,
    help="Speaking rate (-100 slower .. 100 faster).",
)
@click.option(
    "--output-tts-path", required=True, help="Path to save the synthesized TTS audio."
)
@click.option("--output-rvc-path", help="Path to save the voice-converted audio.")
@click.option("--pth-path", help="Path to the HSVC or RVC voice checkpoint.")
@click.option("--index-path", default="", help="Full path to the index file (.index).")
@_infer_opts
def tts(**kwargs):
    """Synthesise speech with TTS and apply voice conversion."""
    try:
        message, output = run_tts_script(**kwargs)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{message} {output}")


@cli.command()
@click.option("--model-name", required=True, help="Name of the model to train.")
@click.option("--dataset-path", required=True, help="Path to the dataset directory.")
@click.option(
    "--sample-rate",
    required=True,
    type=click.Choice(["auto", "32000", "40000", "44100", "48000"]),
    help="Target sampling rate, or 'auto' to follow the dataset's source rate.",
)
@click.option(
    "--cpu-cores",
    type=click.IntRange(1, 64),
    default=None,
    help="Number of CPU cores to use.",
)
@click.option(
    "--cut-preprocess",
    type=click.Choice(["Skip", "Simple", "Automatic"]),
    default="Automatic",
    help="Dataset cutting method.",
)
@click.option(
    "--process-effects",
    is_flag=True,
    default=False,
    help="Disable filters during preprocessing.",
)
@click.option(
    "--chunk-len",
    type=click.Choice([str(i * 0.5) for i in range(1, 11)]),
    default="3.0",
    help="Chunk length in seconds.",
)
@click.option(
    "--overlap-len",
    type=click.Choice(["0.0", "0.1", "0.2", "0.3", "0.4"]),
    default="0.3",
    help="Overlap length.",
)
@click.option(
    "--normalization-mode",
    type=click.Choice(["none", "pre", "post"]),
    default="none",
    help="Normalization mode.",
)
def preprocess(**kwargs):
    """Preprocess a dataset for training."""
    kwargs["sample_rate"] = resolve_sample_rate(
        kwargs["sample_rate"], kwargs["dataset_path"]
    )
    kwargs["chunk_len"] = float(kwargs["chunk_len"])
    kwargs["overlap_len"] = float(kwargs["overlap_len"])
    kwargs["cpu_cores"] = kwargs.get("cpu_cores") or 1
    result = run_preprocess_script(
        model_name=kwargs["model_name"],
        dataset_path=kwargs["dataset_path"],
        sample_rate=kwargs["sample_rate"],
        cpu_cores=kwargs["cpu_cores"],
        cut_preprocess=kwargs["cut_preprocess"],
        process_effects=kwargs["process_effects"],
        chunk_len=kwargs["chunk_len"],
        overlap_len=kwargs["overlap_len"],
        normalization_mode=kwargs["normalization_mode"],
    )
    click.echo(result)


@cli.command("hsvc-prepare")
@click.option("--model-name", required=True, help="Name of the HSVC model.")
@click.option("--dataset-path", required=True, help="Path to the dataset folder.")
@click.option(
    "--sample-rate",
    type=str,
    default="auto",
    help="Target sampling rate (16000-48000 Hz, or 'auto' to detect true voice bandwidth).",
)
@click.option(
    "--cpu-cores",
    type=click.IntRange(1, 64),
    default=4,
    help="Number of CPU worker threads.",
)
@click.option(
    "--gpu", type=str, default="0", help="GPU device to use (e.g. '0' or '-')."
)
@click.option(
    "--cut-preprocess",
    type=click.Choice(["Skip", "Simple", "Automatic"]),
    default="Automatic",
    help="HSVC slicing mode (Automatic uses pause-aware phrase slicing).",
)
@click.option(
    "--process-effects",
    type=bool,
    default=False,
    help="Apply 45 Hz zero-phase high-pass filter.",
)
@click.option(
    "--chunk-len",
    type=float,
    default=6.0,
    help="Chunk length in seconds for Simple mode.",
)
@click.option(
    "--overlap-len",
    type=float,
    default=0.3,
    help="Overlap length in seconds for Simple mode.",
)
@click.option(
    "--normalization-mode",
    type=click.Choice(["active_rms", "pre", "post", "none"]),
    default="active_rms",
    help="Loudness calibration mode (active_rms preserves HSVC silence/energy dynamics).",
)
@click.option(
    "--embedder-model",
    type=click.Choice(
        [
            "contentvec",
            "spin",
            "spin-v2",
            "chinese-hubert-base",
            "japanese-hubert-base",
            "korean-hubert-base",
            "custom",
        ]
    ),
    default="spin-v2",
    help="Content embedder model (spin-v2 matches HSVC V5).",
)
@click.option(
    "--embedder-model-custom",
    type=str,
    default=None,
    help="Path to custom embedder folder.",
)
@click.option(
    "--f0-method",
    type=click.Choice(
        ["rmvpe", "rmvpe_high", "swiftf0", "hybrid", "hspe", "hspe_fast"]
    ),
    default="rmvpe",
    help="Pitch/voicing extractor (rmvpe_high extends soprano tracking to 2 kHz; hspe/hspe_fast use native 100 Hz ONNX HSPE; hybrid suppresses reverb/chord false voicing).",
)
@click.option(
    "--filter-bad-slices/--no-filter-bad-slices",
    default=True,
    help="Quarantine heavily clipped or pure-noise slices during preparation.",
)
def hsvc_prepare(**kwargs):
    """Unified HSVC single-pass dataset preparation (slice + calibrate + QA + batched feature extraction)."""
    sr_raw = str(kwargs["sample_rate"]).strip()
    sr_val = "auto" if sr_raw.lower() == "auto" else int(sr_raw)
    result = run_hsvc_prepare_script(
        model_name=kwargs["model_name"],
        dataset_path=kwargs["dataset_path"],
        sample_rate=sr_val,
        cpu_cores=kwargs["cpu_cores"],
        gpu=kwargs["gpu"],
        cut_preprocess=kwargs["cut_preprocess"],
        process_effects=kwargs["process_effects"],
        chunk_len=float(kwargs["chunk_len"]),
        overlap_len=float(kwargs["overlap_len"]),
        normalization_mode=kwargs["normalization_mode"],
        embedder_model=kwargs["embedder_model"],
        embedder_model_custom=kwargs["embedder_model_custom"],
        f0_method=kwargs["f0_method"],
        filter_bad_slices=kwargs["filter_bad_slices"],
    )
    click.echo(result)


@cli.command()
@click.option("--model-name", required=True, help="Name of the model.")
@click.option(
    "--f0-method",
    type=click.Choice(["crepe", "rmvpe", "fcpe", "swift", "hspe", "hspe-fast"]),
    default="rmvpe",
    help="Pitch extraction method.",
)
@click.option(
    "--cpu-cores", type=click.IntRange(1, 64), default=None, help="Number of CPU cores."
)
@click.option("--gpu", type=str, default="-", help="GPU device to use (e.g. '0').")
@click.option(
    "--sample-rate",
    required=True,
    type=click.Choice(["auto", "32000", "40000", "44100", "48000"]),
    help="Target sampling rate, or 'auto' to follow the preprocessed audio.",
)
@click.option(
    "--embedder-model",
    type=click.Choice(
        [
            "contentvec",
            "spin",
            "spin-v2",
            "chinese-hubert-base",
            "japanese-hubert-base",
            "korean-hubert-base",
            "custom",
        ]
    ),
    default="contentvec",
    help="Model used for generating speaker embeddings.",
)
@click.option(
    "--embedder-model-custom",
    type=str,
    default=None,
    help="Path to custom embedding model.",
)
@click.option(
    "--include-mutes",
    type=click.IntRange(0, 10),
    default=2,
    help="Number of silent files to include.",
)
def extract(**kwargs):
    """Extract features from a preprocessed dataset."""
    kwargs["sample_rate"] = resolve_sample_rate(
        kwargs["sample_rate"],
        os.path.join(logs_path, kwargs["model_name"], "sliced_audios"),
    )
    kwargs["cpu_cores"] = kwargs.get("cpu_cores") or 1
    result = run_extract_script(
        model_name=kwargs["model_name"],
        f0_method=kwargs["f0_method"],
        cpu_cores=kwargs["cpu_cores"],
        gpu=kwargs["gpu"],
        sample_rate=kwargs["sample_rate"],
        embedder_model=kwargs["embedder_model"],
        embedder_model_custom=kwargs["embedder_model_custom"],
        include_mutes=kwargs["include_mutes"],
    )
    click.echo(result)


@cli.command()
@click.option("--model-name", required=True, help="Name of the model to train.")
@click.option(
    "--architecture",
    type=click.Choice(["RVC", "HSVC"], case_sensitive=False),
    default="RVC",
    help="Model architecture to train (RVC or HSVC).",
)
@click.option(
    "--vocoder",
    type=click.Choice(["HiFi-GAN", "MRF HiFi-GAN", "RefineGAN", "HSVC"]),
    default="HiFi-GAN",
    help="Vocoder to use (automatically set to HSVC when --architecture HSVC).",
)
@click.option(
    "--checkpointing",
    is_flag=True,
    default=False,
    help="Enable memory-efficient checkpointing.",
)
@click.option(
    "--save-every-epoch",
    required=True,
    type=click.IntRange(1, 100),
    help="Save checkpoint every N epochs.",
)
@click.option(
    "--save-only-latest",
    is_flag=True,
    default=False,
    help="Keep only the latest checkpoint.",
)
@click.option(
    "--save-every-weights",
    is_flag=True,
    default=True,
    help="Save model weights every epoch.",
)
@click.option(
    "--total-epoch",
    type=click.IntRange(1, 10000),
    default=1000,
    help="Total number of training epochs.",
)
@click.option(
    "--sample-rate",
    required=True,
    type=str,
    help="Training sampling rate (32000/40000/48000 for RVC; 16000-48000 or 'auto' for HSVC).",
)
@click.option(
    "--batch-size", type=click.IntRange(1, 50), default=8, help="Training batch size."
)
@click.option("--gpu", type=str, default="0", help="GPU device to use.")
@click.option(
    "--pretrained/--no-pretrained",
    default=True,
    help="Use pretrained model for initialisation.",
)
@click.option(
    "--custom-pretrained",
    is_flag=True,
    default=False,
    help="Use custom pretrained model paths.",
)
@click.option(
    "--g-pretrained-path", type=str, default=None, help="Path to pretrained generator."
)
@click.option(
    "--d-pretrained-path",
    type=str,
    default=None,
    help="Path to pretrained discriminator.",
)
@click.option(
    "--cleanup", is_flag=True, default=False, help="Clean up previous training attempt."
)
@click.option(
    "--cache-data-in-gpu",
    is_flag=True,
    default=False,
    help="Cache training data in GPU memory.",
)
@click.option(
    "--index-algorithm",
    type=click.Choice(["Auto", "Faiss", "KMeans"]),
    default="Auto",
    help="Index file generation algorithm.",
)
def train(**kwargs):
    """Train an RVC or HSVC model."""
    arch = kwargs["architecture"].upper()
    voc = "HSVC" if arch == "HSVC" else kwargs["vocoder"]
    sr_raw = str(kwargs["sample_rate"]).strip()
    if sr_raw.lower() == "auto":
        if arch != "HSVC" and voc.upper() != "HSVC":
            raise click.BadParameter(
                "'auto' sample rate is only supported by HSVC.",
                param_hint="--sample-rate",
            )
        sr_val = "auto"
    else:
        sr_val = int(sr_raw)
    result = run_train_script(
        model_name=kwargs["model_name"],
        save_every_epoch=kwargs["save_every_epoch"],
        save_only_latest=kwargs["save_only_latest"],
        save_every_weights=kwargs["save_every_weights"],
        total_epoch=kwargs["total_epoch"],
        sample_rate=sr_val,
        batch_size=kwargs["batch_size"],
        gpu=kwargs["gpu"],
        pretrained=kwargs["pretrained"],
        cleanup=kwargs["cleanup"],
        index_algorithm=kwargs["index_algorithm"],
        cache_data_in_gpu=kwargs["cache_data_in_gpu"],
        custom_pretrained=kwargs["custom_pretrained"],
        g_pretrained_path=kwargs.get("g_pretrained_path"),
        d_pretrained_path=kwargs.get("d_pretrained_path"),
        vocoder=voc,
        checkpointing=kwargs["checkpointing"],
        architecture=arch,
    )
    click.echo(result)


@cli.command()
@click.option("--model-name", required=True, help="Name of the model.")
@click.option(
    "--index-algorithm",
    type=click.Choice(["Auto", "Faiss", "KMeans"]),
    default="Auto",
    help="Index file generation algorithm.",
)
def index(**kwargs):
    """Generate an index file for an RVC model."""
    result = run_index_script(kwargs["model_name"], kwargs["index_algorithm"])
    click.echo(result)


@cli.command()
@click.option("--pth-path", required=True, help="Path to the .pth model file.")
def model_information(**kwargs):
    """Display information about a trained model."""
    run_model_information_script(kwargs["pth_path"])


@cli.command()
@click.option("--pth-path", required=True, help="Path to the .pth model file.")
@click.option("--output-path", help="Path to the .onnx model output file.")
@click.option("--is-half", default=False, help="Save the model at half the size.")
@click.option("--device", default="cpu", help="path to the .onnx model output file.")
def model_onnx_export(**kwargs):
    """Converting a .pth model to .onnx format"""
    run_model_onnx_export_script(
        kwargs["pth_path"], kwargs["output_path"], kwargs["is_half"], kwargs["device"]
    )


@cli.command()
@click.option("--model-name", required=True, help="Name of the new fused model.")
@click.option("--pth-path-1", required=True, help="Path to the first .pth model.")
@click.option("--pth-path-2", required=True, help="Path to the second .pth model.")
@click.option(
    "--ratio",
    type=click.Choice([str(i / 10) for i in range(11)]),
    default="0.5",
    help="Blending ratio (0.0 - 1.0).",
)
def model_blender(**kwargs):
    """Fuse two RVC models together."""
    kwargs["ratio"] = float(kwargs["ratio"])
    msg, path = run_model_blender_script(
        kwargs["model_name"],
        kwargs["pth_path_1"],
        kwargs["pth_path_2"],
        kwargs["ratio"],
    )
    click.echo(msg if path is None else f"{msg} {path}")


@cli.command()
def tensorboard():
    """Launch TensorBoard for monitoring training progress."""
    run_tensorboard_script()


@cli.command()
@click.option("--model-link", required=True, help="Direct link to the model file.")
def download(**kwargs):
    """Download a model from a provided link."""
    result = run_download_script(kwargs["model_link"])
    click.echo(result)


@cli.command()
@click.option(
    "--pretraineds-hifigan/--no-pretraineds-hifigan",
    default=True,
    help="Download pretrained HiFi-GAN models.",
)
@click.option("--models/--no-models", default=True, help="Download additional models.")
@click.option("--exe/--no-exe", default=True, help="Download required executables.")
def prerequisites(**kwargs):
    """Install prerequisites for RVC."""
    result = run_prerequisites_script(
        kwargs["pretraineds_hifigan"], kwargs["models"], kwargs["exe"]
    )
    click.echo(result)


@cli.command()
@click.option("--input-path", required=True, help="Path to the input audio file.")
def audio_analyzer(**kwargs):
    """Analyze an audio file and display information."""
    run_audio_analyzer_script(kwargs["input_path"])


def main():
    cli()


if __name__ == "__main__":
    main()
