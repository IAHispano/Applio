from frontend.preferences import read_preferences, save_preferences
import gradio as gr
from frontend.i18n.i18n import I18nAuto
from frontend.discord_presence import RPCManager


i18n = I18nAuto()


def load_config_presence():
    return read_preferences()["discord_presence"]


def save_config(value):
    save_preferences(discord_presence=value)


def presence_tab():
    with gr.Row():
        with gr.Column():
            presence = gr.Checkbox(
                label=i18n("Enable Applio integration with Discord presence"),
                info=i18n(
                    "It will activate the possibility of displaying the current Applio activity in Discord."
                ),
                interactive=True,
                value=load_config_presence(),
            )
            presence.change(
                fn=toggle,
                inputs=[presence],
                outputs=[],
            )


def toggle(checkbox):
    save_config(bool(checkbox))
    if load_config_presence() == True:
        try:
            RPCManager.start_presence()
        except KeyboardInterrupt:
            RPCManager.stop_presence()
    else:
        RPCManager.stop_presence()
