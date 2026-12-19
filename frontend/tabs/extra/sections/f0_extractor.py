import gradio as gr

from frontend.callbacks import run_f0_script
from frontend.i18n.i18n import I18nAuto
from frontend.app_shell import step_card

i18n = I18nAuto()


def f0_extractor_tab():
    with step_card(
        1,
        "Audio Source",
        i18n,
        description="Upload audio and pick the pitch algorithm.",
    ):
        audio = gr.Audio(label=i18n("Upload Audio"), type="filepath")
        f0_method = gr.Dropdown(
            filterable=False,
            label=i18n("Pitch extraction algorithm"),
            info=i18n(
                "Pitch extraction algorithm to use for the audio conversion. The default algorithm is rmvpe, which is recommended for most cases."
            ),
            choices=["crepe", "fcpe", "rmvpe"],
            value="rmvpe",
        )
    with step_card(
        2,
        "Extract & Results",
        i18n,
        description="Run the extraction and inspect the curve.",
    ):
        button = gr.Button(i18n("Extract F0 Curve"))

        with gr.Row(equal_height=True, elem_classes="applio-f0-results"):
            txt_output = gr.File(label=i18n("F0 Curve"), type="filepath", height=280)
            image_output = gr.Image(
                label=i18n("F0 Plot"), type="filepath", interactive=False, height=280
            )

    button.click(
        fn=run_f0_script,
        inputs=[
            audio,
            f0_method,
        ],
        outputs=[image_output, txt_output],
    )
