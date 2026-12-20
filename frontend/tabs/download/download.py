import os
import sys
import json
from pathlib import Path
import requests
import gradio as gr

from frontend.library import CUSTOM_PRETRAINEDS, import_file

now_dir = os.getcwd()
sys.path.append(now_dir)

from frontend.callbacks import run_download_script
from frontend.applio_engine import call, format_title, get_logs_dir

from frontend.i18n.i18n import I18nAuto
from frontend.app_shell import step_card

i18n = I18nAuto()


def save_drop_model(dropbox):
    if not dropbox or not dropbox.lower().endswith((".pth", ".index")):
        raise gr.Error(
            message=i18n(
                "The file you dropped is not a valid model file. Please try again."
            )
        )

    path = Path(dropbox)
    model_name = format_title(path.stem)
    suffix = path.suffix.lower()
    file_name = model_name + suffix
    if suffix == ".index":
        for rep in ["nprobe_1_", "_v1", "_v2", "added_"]:
            model_name = model_name.replace(rep, "")
    model_path = Path(get_logs_dir()) / model_name
    if not model_name.strip(". ") or model_path.is_symlink():
        raise gr.Error("Invalid model folder.")
    import_file(path, model_path / file_name)
    print(f"{file_name} saved in {model_path}")
    gr.Info(i18n("{} saved in {}").format(file_name, model_path))

    return None


json_url = "https://huggingface.co/IAHispano/Applio/raw/main/pretrains.json"


def fetch_pretrained_data():
    cache = CUSTOM_PRETRAINEDS / "pretrains.json"
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        if "APPLIO_OFFLINE" in os.environ:
            return {}
        try:
            response = requests.get(json_url, timeout=(3, 5))
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as error:
            print(f"Pretrained catalog unavailable: {error}")
            return {}
        if isinstance(data, dict) and data:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(data), encoding="utf-8")
            except OSError as error:
                print(f"Could not cache pretrained catalog: {error}")
    if not isinstance(data, dict):
        return {}
    return {
        name: rates for name, rates in data.items() if isinstance(rates, dict) and rates
    }


def download_tab():
    def _download_with_toast(*args):
        gr.Info(i18n("Downloading model..."))
        result = run_download_script(*args)
        if isinstance(result, str):
            if "error" in result.lower() or "failed" in result.lower():
                gr.Warning(result)
            else:
                gr.Info(result)
        return result

    catalog = fetch_pretrained_data()
    default_model = "Titan" if "Titan" in catalog else next(iter(catalog), None)
    rates = list(catalog.get(default_model, {}))

    def update_sample_rate_dropdown(model):
        choices = list(catalog.get(model, {}))
        return gr.update(choices=choices, value=choices[0] if choices else None)

    def download_handler(is_custom, model, sample_rate, url_g, url_d):
        if not is_custom:
            paths = catalog.get(model, {}).get(sample_rate)
            if not isinstance(paths, dict) or not all(paths.get(k) for k in ("G", "D")):
                raise gr.Error("Select a valid pretrained pair or provide custom URLs.")
            url_g, url_d = [
                f"https://huggingface.co/{paths[key]}" for key in ("G", "D")
            ]
        if not (url_g or url_d):
            raise gr.Error(i18n("Please provide at least one URL."))
        gr.Info(i18n("Downloading pretrained model..."))
        call("download-pretrained", generator=url_g, discriminator=url_d)
        gr.Info(i18n("Pretrained model downloaded successfully!"))

    with step_card(
        1,
        "Download Model",
        i18n,
        description="Paste a model link to download it into your library.",
    ):
        model_link = gr.Textbox(
            label=i18n("Model Link"),
            placeholder=i18n("Introduce the model link"),
            interactive=True,
        )
        model_download_output_info = gr.Textbox(
            label=i18n("Download output"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )
        model_download_button = gr.Button(i18n("Download Model"), variant="primary")
        model_download_button.click(
            fn=_download_with_toast,
            inputs=[model_link],
            outputs=[model_download_output_info],
        )
    with step_card(
        2,
        "Drop Files",
        i18n,
        description="Drop .pth and .index files to import them manually.",
    ):
        dropbox = gr.File(
            label=i18n(
                "Drop your .pth and .index files here or use the browse button. Drop one and then the other."
            ),
            type="filepath",
        )

        dropbox.upload(
            fn=save_drop_model,
            inputs=[dropbox],
            outputs=[dropbox],
        )
    with step_card(
        3,
        "Download Pretrained Models",
        i18n,
        description="Download base pretrained models or use custom URLs.",
    ):
        with gr.Column():
            with gr.Column(visible=bool(catalog)) as default:
                pretrained_model = gr.Dropdown(
                    label=i18n("Pretrained"),
                    info=i18n("Select the pretrained model you want to download."),
                    choices=list(catalog),
                    value=default_model,
                    interactive=True,
                )
                pretrained_sample_rate = gr.Dropdown(
                    label=i18n("Sampling Rate"),
                    info=i18n("And select the sampling rate."),
                    choices=rates,
                    value="40k" if "40k" in rates else next(iter(rates), None),
                    interactive=True,
                    allow_custom_value=True,
                )

            with gr.Column(visible=not catalog) as custom:
                url_g = gr.Textbox(label=i18n("Pretrained G"), interactive=True)
                url_d = gr.Textbox(label=i18n("Pretrained D"), interactive=True)

            use_custom = gr.Checkbox(
                label=i18n("Custom Pretrained"),
                value=not catalog,
                interactive=True,
            )

        download_pretrained = gr.Button(i18n("Download"), variant="primary")

        pretrained_model.change(
            update_sample_rate_dropdown,
            inputs=[pretrained_model],
            outputs=[pretrained_sample_rate],
        )

        use_custom.change(
            fn=lambda x: (
                {"visible": not x, "__type__": "update"},
                {"visible": x, "__type__": "update"},
            ),
            inputs=[use_custom],
            outputs=[default, custom],
        )

        download_pretrained.click(
            fn=download_handler,
            inputs=[use_custom, pretrained_model, pretrained_sample_rate, url_g, url_d],
            outputs=[],
        )
