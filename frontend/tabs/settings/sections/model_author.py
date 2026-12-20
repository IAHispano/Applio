from frontend.preferences import read_preferences, save_preferences


import gradio as gr
from frontend.i18n.i18n import I18nAuto

i18n = I18nAuto()


def set_model_author(model_author: str):
    save_preferences(model_author=model_author)
    print(f"Model author set to {model_author}.")
    return i18n("Model author set to {}.").format(model_author)


def get_model_author():
    return read_preferences().get("model_author")


def model_author_tab():
    model_author_name = gr.Textbox(
        label=i18n("Model Author Name"),
        info=i18n("The name that will appear in the model information."),
        value=get_model_author(),
        placeholder=i18n("Enter your nickname"),
        interactive=True,
    )
    model_author_output_info = gr.Textbox(
        label=i18n("Model author output"),
        info=i18n("The output information will be displayed here."),
        value="",
        max_lines=1,
    )
    button = gr.Button(i18n("Set name"))

    button.click(
        fn=set_model_author,
        inputs=[model_author_name],
        outputs=[model_author_output_info],
    )
