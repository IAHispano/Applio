import os
import shutil
import sys
import zipfile
from multiprocessing import cpu_count

import gradio as gr

from frontend.i18n.i18n import I18nAuto
from frontend.ui.app_shell import step_card
from core import (
    run_extract_script,
    run_hsvc_prepare_script,
    run_index_script,
    run_preprocess_script,
    run_prerequisites_script,
    run_train_script,
)
from backend.configs.config import get_gpu_info, get_number_of_gpus, max_vram_gpu
from backend.lib.utils import format_title, is_trained_index
from frontend.tabs.settings.sections.restart import stop_train

i18n = I18nAuto()
now_dir = os.getcwd()
sys.path.append(now_dir)


sup_audioext = {
    "wav",
    "mp3",
    "flac",
    "ogg",
    "opus",
    "m4a",
    "mp4",
    "aac",
    "alac",
    "wma",
    "aiff",
    "webm",
    "ac3",
}

# Custom Pretraineds
pretraineds_custom_path = os.path.join(now_dir, "models", "pretraineds", "custom")

pretraineds_custom_path_relative = os.path.relpath(pretraineds_custom_path, now_dir)

custom_embedder_root = os.path.join(now_dir, "models", "embedders", "embedders_custom")
custom_embedder_root_relative = os.path.relpath(custom_embedder_root, now_dir)

os.makedirs(custom_embedder_root, exist_ok=True)
os.makedirs(pretraineds_custom_path_relative, exist_ok=True)


def get_pretrained_list(suffix):
    results = []
    for dirpath, _, filenames in os.walk(pretraineds_custom_path_relative):
        fname_set = {f.lower() for f in filenames}
        for filename in filenames:
            if not filename.endswith(".pth"):
                continue
            low = filename.lower()
            stem = low[:-4]
            is_hsvc_disc = low.endswith("_d.pth")
            is_hsvc_gen = (
                ("hsvc" in low) or (f"{stem}_d.pth" in fname_set)
            ) and not is_hsvc_disc
            if (suffix == "G" and ("G" in filename or is_hsvc_gen)) or (
                suffix == "D" and ("D" in filename or is_hsvc_disc)
            ):
                results.append(os.path.join(dirpath, filename))
    return results


pretraineds_list_d = get_pretrained_list("D")
pretraineds_list_g = get_pretrained_list("G")


def refresh_custom_pretraineds():
    return (
        {
            "choices": path_choices(sorted(get_pretrained_list("G"))),
            "__type__": "update",
        },
        {
            "choices": path_choices(sorted(get_pretrained_list("D"))),
            "__type__": "update",
        },
    )


# Dataset Creator
datasets_path = os.path.join(now_dir, "assets", "datasets")

if not os.path.exists(datasets_path):
    os.makedirs(datasets_path)

datasets_path_relative = os.path.relpath(datasets_path, now_dir)


def get_datasets_list():
    return [
        dirpath
        for dirpath, _, filenames in os.walk(datasets_path_relative)
        if any(filename.endswith(tuple(sup_audioext)) for filename in filenames)
    ]


def refresh_datasets():
    return {"choices": path_choices(sorted(get_datasets_list())), "__type__": "update"}


# Model Names
models_path = os.path.join(now_dir, "logs")


def get_models_list():
    os.makedirs(models_path, exist_ok=True)
    return [
        os.path.basename(dirpath)
        for dirpath in os.listdir(models_path)
        if os.path.isdir(os.path.join(models_path, dirpath))
        and all(excluded not in dirpath for excluded in ["zips", "mute", "reference"])
    ]


def refresh_models():
    return {"choices": sorted(get_models_list()), "__type__": "update"}


# Refresh Models and Datasets
def refresh_models_and_datasets():
    return (
        {"choices": sorted(get_models_list()), "__type__": "update"},
        {"choices": path_choices(sorted(get_datasets_list())), "__type__": "update"},
    )


def display_name(path):
    """Dropdown label for a path: the file or folder name, without extension."""
    return os.path.splitext(os.path.basename(path))[0]


def path_choices(paths):
    """
    Convert a list of paths into (label, value) dropdown choices so only the
    file name is displayed and announced instead of the full relative path.
    The order of `paths` is preserved, and duplicate names are disambiguated
    by appending the parent folder name.
    """
    names = [display_name(path) for path in paths]
    counts = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    choices = []
    for name, path in zip(names, paths):
        if counts[name] > 1:
            name = f"{name} ({os.path.basename(os.path.dirname(path))})"
        choices.append((name, path))
    return choices


# Refresh Custom Embedders
def get_embedder_custom_list():
    return [
        os.path.join(dirpath, dirname)
        for dirpath, dirnames, _ in os.walk(custom_embedder_root_relative)
        for dirname in dirnames
    ]


def refresh_custom_embedder_list():
    return {"choices": sorted(get_embedder_custom_list()), "__type__": "update"}


# Drop Model
def save_drop_model(dropbox):
    if ".pth" not in dropbox:
        gr.Info(
            i18n(
                "The file you dropped is not a valid pretrained file. Please try again."
            )
        )
    else:
        file_name = os.path.basename(dropbox)
        pretrained_path = os.path.join(pretraineds_custom_path_relative, file_name)
        if os.path.exists(pretrained_path):
            os.remove(pretrained_path)
        shutil.copy(dropbox, pretrained_path)
        gr.Info(
            i18n(
                "Click the refresh button to see the pretrained file in the dropdown menu."
            )
        )
    return None


# Drop Dataset
def save_drop_dataset_audio(dropbox, dataset_name):
    if not dataset_name:
        gr.Info(i18n("Please enter a valid dataset name. Please try again."))
        return None, None
    else:
        file_extension = os.path.splitext(dropbox)[1][1:].lower()
        if file_extension not in sup_audioext:
            gr.Info(
                i18n(
                    "The file you dropped is not a valid audio file. Please try again."
                )
            )
        else:
            dataset_name = format_title(dataset_name)
            audio_file = format_title(os.path.basename(dropbox))
            dataset_path = os.path.join(now_dir, "assets", "datasets", dataset_name)
            if not os.path.exists(dataset_path):
                os.makedirs(dataset_path)
            destination_path = os.path.join(dataset_path, audio_file)
            if os.path.exists(destination_path):
                os.remove(destination_path)
            shutil.copy(dropbox, destination_path)
            gr.Info(
                i18n(
                    "The audio file has been successfully added to the dataset. Please click the preprocess button."
                )
            )
            dataset_path = os.path.dirname(destination_path)
            relative_dataset_path = os.path.relpath(dataset_path, now_dir)

            return None, relative_dataset_path


# Drop Custom Embedder
def create_folder_and_move_files(folder_name, bin_file, config_file):
    if not folder_name:
        return "Folder name must not be empty."

    folder_name = os.path.basename(folder_name)
    target_folder = os.path.join(custom_embedder_root, folder_name)

    normalized_target_folder = os.path.abspath(target_folder)
    normalized_custom_embedder_root = os.path.abspath(custom_embedder_root)

    if not normalized_target_folder.startswith(normalized_custom_embedder_root):
        return "Invalid folder name. Folder must be within the custom embedder root directory."

    os.makedirs(target_folder, exist_ok=True)

    if bin_file:
        shutil.copy(bin_file, os.path.join(target_folder, os.path.basename(bin_file)))
    if config_file:
        shutil.copy(
            config_file, os.path.join(target_folder, os.path.basename(config_file))
        )

    return f"Files moved to folder {target_folder}"


def refresh_embedders_folders():
    custom_embedders = [
        os.path.join(dirpath, dirname)
        for dirpath, dirnames, _ in os.walk(custom_embedder_root_relative)
        for dirname in dirnames
    ]
    return custom_embedders


# Export
def get_pth_list():
    return [
        os.path.relpath(os.path.join(dirpath, filename), now_dir)
        for dirpath, _, filenames in os.walk(models_path)
        for filename in filenames
        if filename.endswith(".pth")
        and not filename.lower().endswith(
            ("_d.pth", "_ref_encoder.pth", "_ref_encoder_fp16.pth")
        )
    ]


def get_index_list():
    return [
        os.path.relpath(os.path.join(dirpath, filename), now_dir)
        for dirpath, _, filenames in os.walk(models_path)
        for filename in filenames
        if filename.endswith(".index")
        and not is_trained_index(os.path.join(dirpath, filename))
    ]


def refresh_pth_and_index_list():
    return (
        {"choices": path_choices(sorted(get_pth_list())), "__type__": "update"},
        {"choices": path_choices(sorted(get_index_list())), "__type__": "update"},
    )


# Export Pth and Index Files
def export_pth(pth_path):
    allowed_paths = get_pth_list()
    normalized_allowed_paths = [
        os.path.abspath(os.path.join(now_dir, p)) for p in allowed_paths
    ]
    normalized_pth_path = os.path.abspath(os.path.join(now_dir, pth_path))

    if normalized_pth_path in normalized_allowed_paths:
        return pth_path
    else:
        print(f"Attempted to export invalid pth path: {pth_path}")
        return None


def export_index(index_path):
    allowed_paths = get_index_list()
    normalized_allowed_paths = [
        os.path.abspath(os.path.join(now_dir, p)) for p in allowed_paths
    ]
    normalized_index_path = os.path.abspath(os.path.join(now_dir, index_path))

    if normalized_index_path in normalized_allowed_paths:
        return index_path
    else:
        print(f"Attempted to export invalid index path: {index_path}")
        return None


# Upload to Google Drive
def upload_to_google_drive(pth_path, index_path, model_name):
    if not os.path.exists(os.path.join(models_path, model_name)):
        return gr.Info(i18n("Model folder not found."))
    if not pth_path or not os.path.exists(pth_path):
        return gr.Info(i18n(".pth not found."))
    try:
        zip_path = f"{model_name}.zip"
        gr.Info(i18n("Uploading..."))
        with zipfile.ZipFile(zip_path, "w") as zipf:
            zipf.write(pth_path, os.path.basename(pth_path))
            if index_path and os.path.exists(index_path):
                zipf.write(index_path, os.path.basename(index_path))
        drive_folder = "/content/drive/MyDrive/ApplioExported"
        os.makedirs(drive_folder, exist_ok=True)
        dest = os.path.join(drive_folder, zip_path)
        if os.path.exists(dest):
            os.remove(dest)
        shutil.move(zip_path, dest)
        gr.Info(i18n("Uploaded."))
    except Exception as error:
        print(f"An error occurred uploading to Google Drive: {error}")
        gr.Info(i18n("Upload failed."))


def auto_enable_checkpointing():
    try:
        return max_vram_gpu(0) < 6
    except:
        return False


def _run_training_step(queue_state, stage, operation, args):
    """Block dependent work after a failed step; retrying that step unblocks it."""
    model = str(args[0] or "")
    failed_stage = queue_state.get(model)
    if failed_stage is not None and failed_stage < stage:
        message = i18n("Skipped because a previous step failed.")
        gr.Warning(message)
        return message
    queue_state.pop(model, None)
    try:
        result = operation(*args)
    except Exception:
        queue_state[model] = stage
        raise
    if isinstance(result, str):
        if result.startswith(
            (
                "Preprocessing failed",
                "Preparation failed",
                "Feature extraction failed",
                "Training failed",
                "Index generation failed",
            )
        ):
            queue_state[model] = stage
            gr.Warning(result)
        else:
            gr.Info(result)
    return result


# Train Tab
def train_tab():
    # Each session keeps its failure state; all sessions share one FIFO resource
    # queue so preprocessing, extraction and training never overlap.
    queue_state = gr.State({})
    queue_options = {"concurrency_id": "training-workflow", "concurrency_limit": 1}

    def _preprocess_with_toast(state, *args):
        def preprocess(
            m_name,
            d_path,
            sr_val,
            cores_val,
            cut_val,
            effects_val,
            chunk_val,
            overlap_val,
            norm_val,
            arch_val,
            prep_mode_val,
            gpu_val,
            hsvc_f0_val,
            hsvc_emb_val,
            hsvc_filter_val,
            emb_custom_val,
        ):
            if str(arch_val).upper() == "HSVC" and str(prep_mode_val) == "native":
                gr.Info(
                    i18n(
                        "Preparing dataset for HSVC (pause-aware slicing, active-RMS calibration, QA & feature extraction)..."
                    )
                )
                return run_hsvc_prepare_script(
                    model_name=m_name,
                    dataset_path=d_path,
                    sample_rate=(
                        "auto" if str(sr_val).strip().lower() == "auto" else int(sr_val)
                    ),
                    cpu_cores=int(cores_val),
                    gpu=str(gpu_val),
                    cut_preprocess=cut_val,
                    process_effects=bool(effects_val),
                    chunk_len=float(chunk_val),
                    overlap_len=float(overlap_val),
                    normalization_mode=norm_val,
                    embedder_model=hsvc_emb_val,
                    embedder_model_custom=emb_custom_val,
                    f0_method=hsvc_f0_val,
                    filter_bad_slices=bool(hsvc_filter_val),
                )
            gr.Info(i18n("Preprocessing dataset..."))
            return run_preprocess_script(
                m_name,
                d_path,
                sr_val,
                cores_val,
                cut_val,
                effects_val,
                chunk_val,
                overlap_val,
                norm_val,
            )

        return _run_training_step(state, 1, preprocess, args)

    def _extract_with_toast(state, *args):
        def extract(*params):
            gr.Info(i18n("Extracting features..."))
            return run_extract_script(*params)

        return _run_training_step(state, 2, extract, args)

    def _index_in_queue(state, *args):
        return _run_training_step(state, 4, run_index_script, args)

    # Model settings section
    with step_card(
        1,
        "Model Settings",
        i18n,
        description="Name your model and choose sample rate, architecture and hardware.",
    ):
        with gr.Row():
            with gr.Column():
                model_name = gr.Dropdown(
                    label=i18n("Model Name"),
                    info=i18n("Name of the new model."),
                    choices=get_models_list(),
                    value="my-project",
                    interactive=True,
                    allow_custom_value=True,
                )
                architecture = gr.Dropdown(
                    filterable=False,
                    label=i18n("Architecture"),
                    info=i18n(
                        "Choose the model architecture:\n- **RVC**: Classic RVC v2 (HiFi-GAN / RefineGAN), compatible with legacy clients.\n- **HSVC**: Next-gen 48 kHz Harmonic-Spectral Voice Conversion (higher fidelity, zero silence noise, faster & real-time)."
                    ),
                    choices=["RVC", "HSVC"],
                    value="RVC",
                    interactive=True,
                    visible=True,
                )
            with gr.Column():
                sampling_rate = gr.Dropdown(
                    filterable=False,
                    label=i18n("Sampling Rate"),
                    info=i18n(
                        "Target audio sampling rate ('auto' on HSVC detects true voice bandwidth and adapts natively in 16-48 kHz)."
                    ),
                    choices=["32000", "40000", "48000"],
                    value="40000",
                    allow_custom_value=True,
                    interactive=True,
                )
                vocoder = gr.Dropdown(
                    filterable=False,
                    label=i18n("Vocoder"),
                    info=i18n(
                        "Choose the vocoder for audio synthesis:\n- **HiFi-GAN**: Default RVC option, compatible with all clients.\n- **RefineGAN**: Higher fidelity RVC vocoder, Applio-only."
                    ),
                    choices=["HiFi-GAN", "RefineGAN"],
                    value="HiFi-GAN",
                    interactive=True,
                    visible=True,
                    allow_custom_value=True,
                )
        with gr.Accordion(
            i18n("Advanced Settings"),
            open=False,
        ):
            with gr.Row():
                with gr.Column():
                    cpu_cores = gr.Slider(
                        1,
                        min(cpu_count(), 32),  # max 32 parallel processes
                        min(cpu_count(), 32),
                        step=1,
                        label=i18n("CPU Cores"),
                        info=i18n(
                            "The number of CPU cores to use in the extraction process. The default setting are your cpu cores, which is recommended for most cases."
                        ),
                        interactive=True,
                    )

                with gr.Column():
                    gpu = gr.Textbox(
                        label=i18n("GPU Number"),
                        info=i18n(
                            "Specify the number of GPUs you wish to utilize for extracting by entering them separated by hyphens (-)."
                        ),
                        placeholder=i18n("0 to ∞ separated by -"),
                        value=str(get_number_of_gpus()),
                        interactive=True,
                    )
                    gr.Textbox(
                        label=i18n("GPU Information"),
                        info=i18n("The GPU information will be displayed here."),
                        value=get_gpu_info(),
                        interactive=False,
                    )
    # Preprocess section
    with step_card(
        2,
        "Prepare Dataset",
        i18n,
        description="Point to your dataset, clean it and preprocess audio slices.",
    ):
        dataset_path = gr.Dropdown(
            label=i18n("Dataset Path"),
            info=i18n("Path to the dataset folder."),
            # placeholder=i18n("Enter dataset path"),
            choices=path_choices(get_datasets_list()),
            allow_custom_value=True,
            interactive=True,
        )
        dataset_creator = gr.Checkbox(
            label=i18n("Dataset Creator"),
            value=False,
            interactive=True,
            visible=True,
        )
        with gr.Column(visible=False) as dataset_creator_settings:
            with gr.Accordion(i18n("Dataset Creator")):
                dataset_name = gr.Textbox(
                    label=i18n("Dataset Name"),
                    info=i18n("Name of the new dataset."),
                    placeholder=i18n("Enter dataset name"),
                    interactive=True,
                )
                upload_audio_dataset = gr.File(
                    label=i18n("Upload Audio Dataset"),
                    type="filepath",
                    interactive=True,
                )
        refresh = gr.Button(i18n("Refresh models and datasets"))

        with gr.Accordion(i18n("Advanced Settings"), open=False):
            cut_preprocess = gr.Dropdown(
                filterable=False,
                label=i18n("Audio cutting"),
                info=i18n(
                    "Audio file slicing method: Select 'Skip' if the files are already pre-sliced, 'Simple' if excessive silence has already been removed from the files, or 'Automatic' for automatic silence detection and slicing around it."
                ),
                choices=["Skip", "Simple", "Automatic"],
                value="Automatic",
                interactive=True,
            )
            with gr.Row():
                chunk_len = gr.Slider(
                    0.5,
                    12.0,
                    3.0,
                    step=0.1,
                    label=i18n("Chunk length (sec)"),
                    info=i18n("Length of the audio slice for 'Simple' method."),
                    interactive=True,
                )
                overlap_len = gr.Slider(
                    0.0,
                    0.4,
                    0.3,
                    step=0.1,
                    label=i18n("Overlap length (sec)"),
                    info=i18n(
                        "Length of the overlap between slices for 'Simple' method."
                    ),
                    interactive=True,
                )

            with gr.Row():
                process_effects = gr.Checkbox(
                    label=i18n("Noise filter"),
                    info=i18n(
                        "It's recommended to deactivate this option if your dataset has already been processed."
                    ),
                    value=False,
                    interactive=True,
                    visible=True,
                )

                normalization_mode = gr.Dropdown(
                    filterable=False,
                    label=i18n("Normalization mode"),
                    info=i18n(
                        "Audio normalization: For RVC select 'none', 'pre', or 'post'. For HSVC, 'active_rms' calibrates loudness while preserving silence/energy dynamics."
                    ),
                    choices=["none", "pre", "post"],
                    value="post",
                    interactive=True,
                    visible=True,
                )

        hsvc_prepare_mode = gr.Radio(
            label=i18n("HSVC Dataset Preparation Method"),
            info=i18n(
                "Choose the new HSVC Native single-pass pipeline (pause-aware slicing, active-RMS calibration, continuous voicing, acoustic QA) or keep the classic 2-step Preprocess + Extract method."
            ),
            choices=[
                (i18n("HSVC Native (Single-Pass, Recommended)"), "native"),
                (i18n("Legacy (2-Step Preprocess + Extract)"), "legacy"),
            ],
            value="native",
            visible=False,
            interactive=True,
        )

        with gr.Column(visible=False) as hsvc_prepare_controls:
            gr.Markdown(
                i18n(
                    "**HSVC Single-Pass Prepare:** Pause-aware phrase slicing, active-RMS loudness calibration, "
                    "acoustic QA audit, and batched feature extraction run in one step."
                )
            )
            with gr.Row():
                hsvc_f0_method = gr.Dropdown(
                    filterable=False,
                    label=i18n("HSVC Pitch & Voicing Frontend"),
                    info=i18n(
                        "rmvpe: default v2 parity · rmvpe_high: extends soprano/whistle tracking to 2 kHz · "
                        "hspe / hspe_fast: native 100 Hz ONNX pitch & confidence · "
                        "swiftf0: ultra-fast ONNX · hybrid: RMVPE pitch + SwiftF0 voicing consensus."
                    ),
                    choices=[
                        "rmvpe",
                        "rmvpe_high",
                        "hspe",
                        "hspe_fast",
                        "swiftf0",
                        "hybrid",
                    ],
                    value="rmvpe",
                    interactive=True,
                )
                hsvc_embedder_model = gr.Dropdown(
                    filterable=False,
                    label=i18n("HSVC Embedder"),
                    info=i18n(
                        "Content encoder (spin-v2 matches HSVC-Base-48k V5 pretrained weights; recommended inference index_rate=0.30)."
                    ),
                    choices=["spin-v2", "contentvec", "custom"],
                    value="spin-v2",
                    interactive=True,
                )
            hsvc_filter_bad = gr.Checkbox(
                label=i18n("Filter corrupted / heavily clipped slices"),
                info=i18n(
                    "Automatically quarantine slices with heavy clipping (>5%) or severe pure-noise SNR (<6 dB) and down-weight noisy outliers during training."
                ),
                value=True,
                interactive=True,
            )

        preprocess_output_info = gr.Textbox(
            label=i18n("Preprocess output"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )

        with gr.Row():
            preprocess_button = gr.Button(i18n("Preprocess Dataset"), variant="primary")

    # Extract section (RVC only; HSVC extracts features in Step 2 single-pass)
    with gr.Column(visible=True) as extract_section:
        with step_card(
            3,
            "Extract Features",
            i18n,
            description="Extract pitch and embeddings used for training.",
        ):
            with gr.Row():
                f0_method = gr.Dropdown(
                    filterable=False,
                    label=i18n("Pitch extraction algorithm"),
                    info=i18n(
                        "Pitch extraction algorithm to use for the audio conversion. The default algorithm is rmvpe, which is recommended for most cases."
                    ),
                    choices=[
                        "crepe",
                        "rmvpe",
                        "hspe",
                        "hspe-fast",
                        # "fcpe"
                    ],
                    value="rmvpe",
                    interactive=True,
                )

                embedder_model = gr.Dropdown(
                    filterable=False,
                    label=i18n("Embedder Model"),
                    info=i18n("Model used for learning speaker embedding."),
                    choices=[
                        "contentvec",
                        # "spin",
                        "spin-v2",
                        # "chinese-hubert-base",
                        # "japanese-hubert-base",
                        # "korean-hubert-base",
                        "custom",
                    ],
                    value="contentvec",
                    interactive=True,
                )
            include_mutes = gr.Slider(
                0,
                10,
                2,
                step=1,
                label=i18n("Silent training files"),
                info=i18n(
                    "Adding several silent files to the training set enables the model to handle pure silence in inferred audio files. Select 0 if your dataset is clean and already contains segments of pure silence."
                ),
                value=True,
                interactive=True,
            )
            with gr.Row(visible=False) as embedder_custom:
                with gr.Accordion(i18n("Custom Embedder"), open=True):
                    with gr.Row():
                        embedder_model_custom = gr.Dropdown(
                            label=i18n("Select Custom Embedder"),
                            choices=path_choices(refresh_embedders_folders()),
                            interactive=True,
                            allow_custom_value=True,
                        )
                        refresh_embedders_button = gr.Button(i18n("Refresh embedders"))
                    folder_name_input = gr.Textbox(
                        label=i18n("Folder Name"), interactive=True
                    )
                    with gr.Row():
                        bin_file_upload = gr.File(
                            label=i18n("Upload .bin"), type="filepath", interactive=True
                        )
                        config_file_upload = gr.File(
                            label=i18n("Upload .json"),
                            type="filepath",
                            interactive=True,
                        )
                    move_files_button = gr.Button(
                        i18n("Move files to custom embedder folder")
                    )

            extract_output_info = gr.Textbox(
                label=i18n("Feature extraction output"),
                info=i18n("The output information will be displayed here."),
                value="",
                max_lines=8,
                interactive=False,
            )
            extract_button = gr.Button(i18n("Extract Features"), variant="primary")
            extract_button.click(
                fn=_extract_with_toast,
                inputs=[
                    queue_state,
                    model_name,
                    f0_method,
                    cpu_cores,
                    gpu,
                    sampling_rate,
                    embedder_model,
                    embedder_model_custom,
                    include_mutes,
                ],
                outputs=[extract_output_info],
                **queue_options,
            )

    # Training section
    with step_card(
        4,
        "Train Model",
        i18n,
        description="Configure epochs and batch size, then start training.",
    ):
        with gr.Row():
            batch_size = gr.Slider(
                1,
                64,
                4,
                step=1,
                label=i18n("Batch Size"),
                info=i18n(
                    "It's advisable to align it with the available VRAM of your GPU. A setting of 4 offers improved accuracy but slower processing, while 8 provides faster and standard results."
                ),
                interactive=True,
            )
            save_every_epoch = gr.Slider(
                1,
                100,
                10,
                step=1,
                label=i18n("Save Every Epoch"),
                info=i18n("Determine at how many epochs the model will saved at."),
                interactive=True,
            )
            total_epoch = gr.Slider(
                1,
                10000,
                200,
                step=1,
                label=i18n("Total Epoch"),
                info=i18n(
                    "Specifies the overall quantity of epochs for the model training process."
                ),
                interactive=True,
            )
        with gr.Accordion(i18n("Advanced Settings"), open=False):
            with gr.Row():
                with gr.Column():
                    save_only_latest = gr.Checkbox(
                        label=i18n("Save Only Latest"),
                        info=i18n(
                            "Enabling this setting will result in the G and D files saving only their most recent versions, effectively conserving storage space."
                        ),
                        value=True,
                        interactive=True,
                    )
                    save_every_weights = gr.Checkbox(
                        label=i18n("Save Every Weights"),
                        info=i18n(
                            "This setting enables you to save the weights of the model at the conclusion of each epoch."
                        ),
                        value=True,
                        interactive=True,
                    )
                    pretrained = gr.Checkbox(
                        label=i18n("Pretrained"),
                        info=i18n(
                            "Utilize pretrained models when training your own. This approach reduces training duration and enhances overall quality."
                        ),
                        value=True,
                        interactive=True,
                    )
                with gr.Column():
                    cleanup = gr.Checkbox(
                        label=i18n("Fresh Training"),
                        info=i18n(
                            "Enable this setting only if you are training a new model from scratch or restarting the training. Deletes all previously generated weights and tensorboard logs."
                        ),
                        value=False,
                        interactive=True,
                    )
                    cache_dataset_in_gpu = gr.Checkbox(
                        label=i18n("Cache Dataset in GPU"),
                        info=i18n(
                            "Cache the dataset in GPU memory to speed up the training process."
                        ),
                        value=False,
                        interactive=True,
                    )
                    checkpointing = gr.Checkbox(
                        label=i18n("Checkpointing"),
                        info=i18n(
                            "Enables memory-efficient training. This reduces VRAM usage at the cost of slower training speed. It is useful for GPUs with limited memory (e.g., <6GB VRAM) or when training with a batch size larger than what your GPU can normally accommodate."
                        ),
                        value=auto_enable_checkpointing(),
                        interactive=True,
                    )
                    shutdown_check = gr.Checkbox(
                        label=i18n("Shutdown after finishing"),
                        info=i18n(
                            "Automatically shut down computer when training is finished."
                        ),
                        value=False,
                        interactive=True,
                    )
            with gr.Row():
                custom_pretrained = gr.Checkbox(
                    label=i18n("Custom Pretrained"),
                    info=i18n(
                        "Utilizing custom pretrained models can lead to superior results, as selecting the most suitable pretrained models tailored to the specific use case can significantly enhance performance."
                    ),
                    value=False,
                    interactive=True,
                )
            with gr.Row():
                with gr.Column(visible=False) as pretrained_custom_settings:
                    with gr.Accordion(i18n("Pretrained Custom Settings")):
                        upload_pretrained = gr.File(
                            label=i18n("Upload Pretrained Model"),
                            type="filepath",
                            interactive=True,
                        )
                        refresh_custom_pretaineds_button = gr.Button(
                            i18n("Refresh Custom Pretraineds")
                        )
                        g_pretrained_path = gr.Dropdown(
                            label=i18n("Custom Pretrained G"),
                            info=i18n(
                                "Select the custom pretrained model for the generator."
                            ),
                            choices=path_choices(sorted(pretraineds_list_g)),
                            interactive=True,
                            allow_custom_value=True,
                        )
                        d_pretrained_path = gr.Dropdown(
                            label=i18n("Custom Pretrained D"),
                            info=i18n(
                                "Select the custom pretrained model for the discriminator."
                            ),
                            choices=path_choices(sorted(pretraineds_list_d)),
                            interactive=True,
                            allow_custom_value=True,
                        )

            index_algorithm = gr.Dropdown(
                filterable=False,
                label=i18n("Index Algorithm"),
                info=i18n(
                    "KMeans is a clustering algorithm that divides the dataset into K clusters. This setting is particularly useful for large datasets."
                ),
                choices=["Auto", "Faiss", "KMeans"],
                value="Auto",
                interactive=True,
            )

        def enforce_terms(state, terms_accepted, *args):
            reset_buttons = (gr.update(visible=True), gr.update(visible=False))
            if not terms_accepted:
                message = i18n("You must agree to the Terms of Use to proceed.")
                gr.Info(message)
                yield message, *reset_buttons
                return

            def train(*params):
                gr.Info(i18n("Training started..."))
                return run_train_script(*params)

            # This runs only when the queued training request actually starts.
            # A single callback also snapshots all settings at the original click.
            yield gr.skip(), gr.update(visible=False), gr.update(visible=True)
            try:
                result = _run_training_step(state, 3, train, args)
            except Exception:
                yield gr.skip(), *reset_buttons
                raise
            yield result, *reset_buttons

        terms_checkbox = gr.Checkbox(
            label=i18n("I agree to the terms of use"),
            info=i18n(
                "Please ensure compliance with the terms and conditions detailed in [this document](https://github.com/IAHispano/Applio/blob/main/TERMS_OF_USE.md) before proceeding with your training."
            ),
            value=False,
            interactive=True,
        )
        train_output_info = gr.Textbox(
            label=i18n("Training output"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )

        with gr.Row():
            train_button = gr.Button(i18n("Start Training"), variant="primary")

            stop_train_button = gr.Button(i18n("Stop Training"), visible=False)
            stop_train_button.click(
                fn=stop_train,
                inputs=[model_name],
                outputs=[],
                queue=False,
            )

            index_button = gr.Button(i18n("Generate Index"))
            index_button.click(
                fn=_index_in_queue,
                inputs=[queue_state, model_name, index_algorithm],
                outputs=[train_output_info],
                **queue_options,
            )

    # Export Model section
    with step_card(
        5, "Export Model", i18n, description="Select trained files to export or upload."
    ):
        if os.getenv("COLAB_RELEASE_TAG"):
            gr.Markdown(
                i18n(
                    "The 'Upload' button packages the model into a .zip file and saves it to the ApplioExported folder in your Google Drive."
                )
            )
        with gr.Row():
            with gr.Column():
                pth_file_export = gr.File(
                    label=i18n("Exported Pth file"),
                    type="filepath",
                    value=None,
                    interactive=False,
                )
                pth_dropdown_export = gr.Dropdown(
                    label=i18n("Pth file"),
                    info=i18n("Select the pth file to be exported"),
                    choices=path_choices(get_pth_list()),
                    value=None,
                    interactive=True,
                    allow_custom_value=True,
                )
            with gr.Column():
                index_file_export = gr.File(
                    label=i18n("Exported Index File"),
                    type="filepath",
                    value=None,
                    interactive=False,
                )
                index_dropdown_export = gr.Dropdown(
                    label=i18n("Index File"),
                    info=i18n("Select the index file to be exported"),
                    choices=path_choices(get_index_list()),
                    value=None,
                    interactive=True,
                    allow_custom_value=True,
                )
        with gr.Row():
            with gr.Column():
                refresh_export = gr.Button(i18n("Refresh trained models and indexes"))
                if os.getenv("COLAB_RELEASE_TAG"):
                    upload_exported = gr.Button(i18n("Upload"))
                    upload_exported.click(
                        fn=upload_to_google_drive,
                        inputs=[pth_dropdown_export, index_dropdown_export, model_name],
                        outputs=[],
                    )

            def toggle_visible(checkbox):
                return gr.update(visible=checkbox)

            def toggle_pretrained(pretrained, custom_pretrained):
                if not custom_pretrained:
                    return gr.update(visible=pretrained), gr.update(visible=False)
                else:
                    return gr.update(visible=pretrained), gr.update(visible=pretrained)

            def download_prerequisites():
                gr.Info(
                    i18n(
                        "Checking for prerequisites with pitch guidance... Missing files will be downloaded. If you already have them, this step will be skipped."
                    )
                )
                run_prerequisites_script(
                    pretraineds_hifigan=True,
                    models=False,
                    exe=False,
                )
                gr.Info(
                    i18n(
                        "Prerequisites check complete. Missing files were downloaded, and you may now start preprocessing."
                    )
                )

            def toggle_visible_embedder_custom(embedder_model):
                if embedder_model == "custom":
                    return {"visible": True, "__type__": "update"}
                return {"visible": False, "__type__": "update"}

            def _hsvc_prepare_ui_updates(arch_val, prep_mode_val):
                is_hsvc = str(arch_val).upper() == "HSVC"
                is_native = is_hsvc and str(prep_mode_val) == "native"
                return (
                    gr.update(visible=is_hsvc),
                    gr.update(visible=not is_native),
                    gr.update(visible=is_native),
                    gr.update(
                        value=(
                            i18n("Prepare Dataset (HSVC Single-Pass)")
                            if is_native
                            else i18n("Preprocess Dataset")
                        )
                    ),
                    gr.update(
                        choices=(
                            ["active_rms", "none", "post"]
                            if is_native
                            else ["none", "pre", "post"]
                        ),
                        value="active_rms" if is_native else "post",
                    ),
                    gr.update(value=6.0 if is_native else 3.0),
                )

            def toggle_architecture(architecture, prep_mode):
                ui_updates = _hsvc_prepare_ui_updates(architecture, prep_mode)
                if architecture == "HSVC":
                    return (
                        {
                            "choices": ["auto", "32000", "40000", "44100", "48000"],
                            "value": "auto",
                            "__type__": "update",
                        },
                        {
                            "value": "HSVC",
                            "visible": False,
                            "interactive": False,
                            "__type__": "update",
                        },
                        *ui_updates,
                    )
                else:
                    return (
                        {
                            "choices": ["32000", "40000", "48000"],
                            "value": "40000",
                            "__type__": "update",
                        },
                        {
                            "choices": ["HiFi-GAN", "RefineGAN"],
                            "value": "HiFi-GAN",
                            "visible": True,
                            "interactive": True,
                            "__type__": "update",
                        },
                        *ui_updates,
                    )

            def toggle_hsvc_prepare_mode(architecture, prep_mode):
                return _hsvc_prepare_ui_updates(architecture, prep_mode)

            def toggle_vocoder(vocoder):
                if vocoder == "HSVC":
                    return {
                        "choices": ["auto", "32000", "40000", "44100", "48000"],
                        "__type__": "update",
                        "value": "auto",
                    }
                elif vocoder == "HiFi-GAN":
                    return {
                        "choices": ["32000", "40000", "48000"],
                        "__type__": "update",
                        "value": "40000",
                    }
                else:
                    return {
                        "choices": ["24000", "32000"],
                        "__type__": "update",
                        "value": "32000",
                    }

            preprocess_button.click(
                fn=_preprocess_with_toast,
                inputs=[
                    queue_state,
                    model_name,
                    dataset_path,
                    sampling_rate,
                    cpu_cores,
                    cut_preprocess,
                    process_effects,
                    chunk_len,
                    overlap_len,
                    normalization_mode,
                    architecture,
                    hsvc_prepare_mode,
                    gpu,
                    hsvc_f0_method,
                    hsvc_embedder_model,
                    hsvc_filter_bad,
                    embedder_model_custom,
                ],
                outputs=[preprocess_output_info],
                **queue_options,
            )

            architecture.change(
                fn=toggle_architecture,
                inputs=[architecture, hsvc_prepare_mode],
                outputs=[
                    sampling_rate,
                    vocoder,
                    hsvc_prepare_mode,
                    extract_section,
                    hsvc_prepare_controls,
                    preprocess_button,
                    normalization_mode,
                    chunk_len,
                ],
            )
            hsvc_prepare_mode.change(
                fn=toggle_hsvc_prepare_mode,
                inputs=[architecture, hsvc_prepare_mode],
                outputs=[
                    hsvc_prepare_mode,
                    extract_section,
                    hsvc_prepare_controls,
                    preprocess_button,
                    normalization_mode,
                    chunk_len,
                ],
            )
            vocoder.change(
                fn=toggle_vocoder,
                inputs=[vocoder],
                outputs=[sampling_rate],
            )
            refresh.click(
                fn=refresh_models_and_datasets,
                inputs=[],
                outputs=[model_name, dataset_path],
            )
            dataset_creator.change(
                fn=toggle_visible,
                inputs=[dataset_creator],
                outputs=[dataset_creator_settings],
            )
            upload_audio_dataset.upload(
                fn=save_drop_dataset_audio,
                inputs=[upload_audio_dataset, dataset_name],
                outputs=[upload_audio_dataset, dataset_path],
            )
            embedder_model.change(
                fn=toggle_visible_embedder_custom,
                inputs=[embedder_model],
                outputs=[embedder_custom],
            )
            embedder_model.change(
                fn=toggle_visible_embedder_custom,
                inputs=[embedder_model],
                outputs=[embedder_custom],
            )
            move_files_button.click(
                fn=create_folder_and_move_files,
                inputs=[folder_name_input, bin_file_upload, config_file_upload],
                outputs=[],
            )
            refresh_embedders_button.click(
                fn=lambda: gr.update(choices=path_choices(refresh_embedders_folders())),
                inputs=[],
                outputs=[embedder_model_custom],
            )
            pretrained.change(
                fn=toggle_pretrained,
                inputs=[pretrained, custom_pretrained],
                outputs=[custom_pretrained, pretrained_custom_settings],
            )
            custom_pretrained.change(
                fn=toggle_visible,
                inputs=[custom_pretrained],
                outputs=[pretrained_custom_settings],
            )
            refresh_custom_pretaineds_button.click(
                fn=refresh_custom_pretraineds,
                inputs=[],
                outputs=[g_pretrained_path, d_pretrained_path],
            )
            upload_pretrained.upload(
                fn=save_drop_model,
                inputs=[upload_pretrained],
                outputs=[upload_pretrained],
            )
            train_button.click(
                fn=enforce_terms,
                inputs=[
                    queue_state,
                    terms_checkbox,
                    model_name,
                    save_every_epoch,
                    save_only_latest,
                    save_every_weights,
                    total_epoch,
                    sampling_rate,
                    batch_size,
                    gpu,
                    pretrained,
                    cleanup,
                    index_algorithm,
                    cache_dataset_in_gpu,
                    custom_pretrained,
                    g_pretrained_path,
                    d_pretrained_path,
                    vocoder,
                    checkpointing,
                    shutdown_check,
                    architecture,
                ],
                outputs=[train_output_info, train_button, stop_train_button],
                **queue_options,
            )

            pth_dropdown_export.change(
                fn=export_pth,
                inputs=[pth_dropdown_export],
                outputs=[pth_file_export],
            )
            index_dropdown_export.change(
                fn=export_index,
                inputs=[index_dropdown_export],
                outputs=[index_file_export],
            )
            refresh_export.click(
                fn=refresh_pth_and_index_list,
                inputs=[],
                outputs=[pth_dropdown_export, index_dropdown_export],
            )
