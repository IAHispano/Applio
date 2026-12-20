from frontend.preferences import read_preferences, save_preferences


import gradio as gr
from frontend.i18n.i18n import I18nAuto

i18n = I18nAuto()


def set_precision(precision: str):
    save_preferences(precision=precision)
    print(f"Precision set to {precision}.")
    return i18n("Precision set to {}.").format(precision)


def get_precision():
    return read_preferences().get("precision")


def precision_tab():
    precision = gr.Dropdown(
        filterable=False,
        label=i18n("Precision"),
        info=i18n("Select the precision you want to use for training and inference."),
        value=get_precision(),
        choices=["fp32", "fp16", "bf16"],
        interactive=True,
    )
    precision_info = gr.Textbox(
        label=i18n("Precision output"),
        info=i18n("The output information will be displayed here."),
        value="",
        max_lines=1,
    )
    button = gr.Button(i18n("Update precision"))

    button.click(
        fn=set_precision,
        inputs=[precision],
        outputs=[precision_info],
    )
