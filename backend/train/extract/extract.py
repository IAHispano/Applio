import concurrent.futures
import glob
import json
import multiprocessing as mp
import os
import sys

sys.path.append(os.getcwd())
from backend.lib.terminal import capture_worker_output

capture_worker_output()

if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import time

import numpy as np
import torch
import tqdm

now_dir = os.getcwd()
sys.path.append(os.path.join(now_dir))

# Zluda hijack
import backend.lib.zluda
from backend.configs.config import Config
from backend.lib.predictors.f0 import (
    CREPE,
    FCPE,
    HSPE,
    RMVPE,
    SWIFT,
    load_high_register_settings,
)
from backend.lib.sample_rate import resolve_sample_rate
from backend.lib.utils import load_audio, load_embedding
from backend.train.extract.preparing_files import generate_config, generate_filelist

# Load config
config = Config()
mp.set_start_method("spawn", force=True)

SAMPLE_RATE_16K = 16000


class FeatureInput:
    def __init__(self, f0_method="rmvpe", device="cpu"):
        self.hop_size = 160  # default
        self.sample_rate = 16000  # default
        self.f0_bin = 256
        self.f0_max = 1100.0
        self.f0_min = 50.0
        self.f0_mel_min = 1127 * np.log(1 + self.f0_min / 700)
        self.f0_mel_max = 1127 * np.log(1 + self.f0_max / 700)
        self.device = device
        if (
            torch.cuda.is_available()
            and str(self.device).startswith("cuda")
            and (
                getattr(torch.version, "hip", None) is not None
                or "AMD" in torch.cuda.get_device_name(self.device).upper()
                or "RADEON" in torch.cuda.get_device_name(self.device).upper()
                or torch.cuda.get_device_name(self.device).endswith("[ZLUDA]")
            )
        ):
            if getattr(torch.version, "hip", None) is None:
                torch.backends.cudnn.enabled = False
                torch.backends.cudnn.benchmark = False
        if f0_method == "crepe":
            self.model = CREPE(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.hop_size
            )
        elif f0_method == "rmvpe":
            # Training labels must be the TRUE pitch, never fold-mode values
            # (fold is an inference-side trick for models trained on stock
            # octave-folded labels). Only relevant when the corrector is
            # enabled in the per-user config.json.
            high_register = load_high_register_settings()
            high_register["mode"] = "true_pitch"
            self.model = RMVPE(
                device=self.device,
                sample_rate=self.sample_rate,
                hop_size=self.hop_size,
                high_register=high_register,
            )
        elif f0_method == "fcpe":
            self.model = FCPE(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.hop_size
            )
        elif f0_method in ("swift", "swiftf0", "swift-f0"):
            self.model = SWIFT(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.hop_size
            )
        elif f0_method in ("hspe", "hspe-fast", "hspe_fast"):
            variant = "fast" if f0_method in ("hspe-fast", "hspe_fast") else "offline"
            self.model = HSPE(
                device=self.device,
                variant=variant,
                sample_rate=self.sample_rate,
                hop_size=self.hop_size,
            )
        self.f0_method = f0_method

    def compute_f0(self, x, p_len=None):
        if self.f0_method == "crepe":
            f0 = self.model.get_f0(x, self.f0_min, self.f0_max, p_len, "full")
        elif self.f0_method == "rmvpe":
            f0 = self.model.get_f0(x, filter_radius=0.03)
        elif self.f0_method == "fcpe":
            f0 = self.model.get_f0(x, p_len, filter_radius=0.006)
        elif self.f0_method in (
            "swift",
            "swiftf0",
            "swift-f0",
            "hspe",
            "hspe-fast",
            "hspe_fast",
        ):
            f0 = self.model.get_f0(
                x,
                p_len=p_len,
                f0_min=self.f0_min,
                f0_max=self.f0_max,
                filter_radius=0.5,
            )
        return f0

    def coarse_f0(self, f0):
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        f0_mel = np.clip(
            (f0_mel - self.f0_mel_min)
            * (self.f0_bin - 2)
            / (self.f0_mel_max - self.f0_mel_min)
            + 1,
            1,
            self.f0_bin - 1,
        )
        return np.rint(f0_mel).astype(int)

    def process_file(self, file_info):
        inp_path, opt_path_coarse, opt_path_full, _ = file_info
        if os.path.exists(opt_path_coarse) and os.path.exists(opt_path_full):
            return

        try:
            np_arr = load_audio(inp_path, SAMPLE_RATE_16K)
            try:
                feature_pit = self.compute_f0(np_arr)
            except Exception as gpu_err:
                if str(self.device).startswith("cuda") or str(self.device) == "mps":
                    print(
                        f"[!] GPU pitch extraction failed for {inp_path} on {self.device} ({gpu_err}). Falling back to CPU..."
                    )
                    cpu_fe = FeatureInput(f0_method=self.f0_method, device="cpu")
                    feature_pit = cpu_fe.compute_f0(np_arr)
                else:
                    raise gpu_err
            np.save(opt_path_full, feature_pit, allow_pickle=False)
            coarse_pit = self.coarse_f0(feature_pit)
            np.save(opt_path_coarse, coarse_pit, allow_pickle=False)
        except Exception as error:
            print(
                f"An error occurred extracting file {inp_path} on {self.device}: {error}"
            )


def process_files(files, f0_method, device, threads):
    if (
        torch.cuda.is_available()
        and str(device).startswith("cuda")
        and (
            getattr(torch.version, "hip", None) is not None
            or "AMD" in torch.cuda.get_device_name(device).upper()
            or "RADEON" in torch.cuda.get_device_name(device).upper()
            or torch.cuda.get_device_name(device).endswith("[ZLUDA]")
        )
    ):
        if getattr(torch.version, "hip", None) is None:
            torch.backends.cudnn.enabled = False
            torch.backends.cudnn.benchmark = False
    try:
        fe = FeatureInput(f0_method=f0_method, device=device)
    except (RuntimeError, NotImplementedError, TypeError) as error:
        from backend.lib.tools.device import is_mps_error

        if str(device) != "mps" or not is_mps_error(error):
            raise
        print(f"[!] MPS pitch setup failed ({error}); continuing on CPU.")
        fe = FeatureInput(f0_method=f0_method, device="cpu")
    with tqdm.tqdm(total=len(files), leave=True) as pbar:
        for file_info in files:
            fe.process_file(file_info)
            pbar.update(1)


def run_pitch_extraction(files, devices, f0_method, threads):
    devices_str = ", ".join(devices)
    print(f"Starting pitch extraction on {devices_str} using {f0_method}...")
    start_time = time.time()

    with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices)) as executor:
        tasks = [
            executor.submit(
                process_files,
                files[i :: len(devices)],
                f0_method,
                devices[i],
                threads // len(devices),
            )
            for i in range(len(devices))
        ]
        for task in concurrent.futures.as_completed(tasks):
            try:
                task.result()
            except Exception as task_err:
                print(
                    f"[!] Warning: Pitch extraction task encountered error: {task_err}"
                )

    successful_count = sum(
        1 for f in files if os.path.exists(f[1]) and os.path.exists(f[2])
    )
    if successful_count == 0:
        raise RuntimeError(
            f"Pitch extraction failed for all {len(files)} files. No valid pitch data generated."
        )
    elif successful_count < len(files):
        print(
            f"Warning: {len(files) - successful_count}/{len(files)} files failed pitch extraction."
        )

    print(
        f"Pitch extraction completed in {time.time() - start_time:.2f} seconds ({successful_count}/{len(files)} files successful)."
    )


def process_file_embedding(
    files, embedder_model, embedder_model_custom, device_num, device, n_threads
):
    if (
        torch.cuda.is_available()
        and str(device).startswith("cuda")
        and (
            getattr(torch.version, "hip", None) is not None
            or "AMD" in torch.cuda.get_device_name(device).upper()
            or "RADEON" in torch.cuda.get_device_name(device).upper()
            or torch.cuda.get_device_name(device).endswith("[ZLUDA]")
        )
    ):
        if getattr(torch.version, "hip", None) is None:
            torch.backends.cudnn.enabled = False
            torch.backends.cudnn.benchmark = False
    model = load_embedding(embedder_model, embedder_model_custom).float()
    try:
        model = model.to(device)
    except (RuntimeError, NotImplementedError, TypeError) as error:
        from backend.lib.tools.device import is_mps_error

        if str(device) != "mps" or not is_mps_error(error):
            raise
        print(f"[!] MPS embedding setup failed ({error}); continuing on CPU.")
        device = "cpu"
        model = model.to(device)
    model.eval()
    n_threads = 1 if str(device) == "mps" else max(1, n_threads)

    def worker(file_info):
        nonlocal device
        wav_file_path, _, _, out_file_path = file_info
        if os.path.exists(out_file_path):
            return
        feats = (
            torch.from_numpy(load_audio(wav_file_path, SAMPLE_RATE_16K))
            # SoundFile returns float64; MPS cannot receive it before this cast.
            .float().to(device)
        )
        feats = feats.view(1, -1)
        with torch.no_grad():
            try:
                result = model(feats)["last_hidden_state"]
            except (RuntimeError, NotImplementedError, TypeError) as error:
                from backend.lib.tools.device import is_mps_error

                if str(device) != "mps" or not is_mps_error(error):
                    raise
                print(
                    f"[!] MPS embedding extraction failed ({error}); continuing on CPU."
                )
                device = "cpu"
                model.to(device)
                result = model(feats.to(device))["last_hidden_state"]
        feats_out = result.squeeze(0).float().cpu().numpy()
        if not np.isnan(feats_out).any():
            np.save(out_file_path, feats_out, allow_pickle=False)
        else:
            print(f"{wav_file_path} produced NaN values; skipping.")

    with tqdm.tqdm(total=len(files), leave=True, position=device_num) as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as executor:
            futures = [executor.submit(worker, f) for f in files]
            for result in concurrent.futures.as_completed(futures):
                result.result()
                pbar.update(1)


def run_embedding_extraction(
    files, devices, embedder_model, embedder_model_custom, threads
):
    devices_str = ", ".join(devices)
    print(
        f"Starting embedding extraction with {num_processes} cores on {devices_str}..."
    )
    start_time = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices)) as executor:
        tasks = [
            executor.submit(
                process_file_embedding,
                files[i :: len(devices)],
                embedder_model,
                embedder_model_custom,
                i,
                devices[i],
                threads // len(devices),
            )
            for i in range(len(devices))
        ]
        for task in concurrent.futures.as_completed(tasks):
            try:
                task.result()
            except Exception as task_err:
                print(
                    f"[!] Warning: Embedding extraction task encountered error: {task_err}"
                )
                raise

    print(f"Embedding extraction completed in {time.time() - start_time:.2f} seconds.")


if __name__ == "__main__":
    exp_dir = sys.argv[1]
    f0_method = sys.argv[2]
    num_processes = int(sys.argv[3])
    gpus = sys.argv[4]
    sample_rate = sys.argv[5]
    embedder_model = sys.argv[6]
    embedder_model_custom = sys.argv[7] if len(sys.argv) > 7 else None
    include_mutes = int(sys.argv[8]) if len(sys.argv) > 8 else 2

    wav_path = os.path.join(exp_dir, "sliced_audios")

    if not os.path.exists(wav_path):
        print(
            f"Folder for feature extraction not found at {wav_path}. Did you run the preprocessing step?"
        )
        sys.exit(1)

    try:
        sample_rate = resolve_sample_rate(sample_rate, wav_path)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.join(exp_dir, "f0"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "f0_voiced"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "extracted"), exist_ok=True)

    chosen_embedder_model = (
        embedder_model_custom if embedder_model == "custom" else embedder_model
    )
    file_path = os.path.join(exp_dir, "model_info.json")
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}
    data["embedder_model"] = chosen_embedder_model
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)

    files = []
    for file in glob.glob(os.path.join(wav_path, "*.wav")):
        file_name = os.path.basename(file)
        file_info = [
            file,
            os.path.join(exp_dir, "f0", file_name + ".npy"),
            os.path.join(exp_dir, "f0_voiced", file_name + ".npy"),
            os.path.join(exp_dir, "extracted", file_name.replace("wav", "npy")),
        ]
        files.append(file_info)

    if not files:
        print(
            f"Sliced audios not found at {wav_path}. Did you run the preprocessing step?"
        )
        sys.exit(1)

    if gpus == "-":
        devices = ["cpu"]
    elif torch.cuda.is_available():
        devices = [f"cuda:{idx}" for idx in gpus.split("-")]
    elif torch.backends.mps.is_available():
        devices = ["mps"]
    else:
        devices = ["cpu"]

    try:
        run_pitch_extraction(files, devices, f0_method, num_processes)

        run_embedding_extraction(
            files, devices, embedder_model, embedder_model_custom, num_processes
        )

        generate_config(sample_rate, exp_dir)
        generate_filelist(exp_dir, sample_rate, include_mutes)
        print(f"Model {os.path.basename(exp_dir)} extracted successfully.")
    except Exception as e:
        print(f"ERROR: Feature extraction failed: {e}", file=sys.stderr)
        sys.exit(1)
