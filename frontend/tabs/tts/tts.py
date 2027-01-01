import json
import os
import random
import sys
import traceback

import gradio as gr

now_dir = os.getcwd()
sys.path.append(now_dir)

from frontend.i18n.i18n import I18nAuto
from frontend.ui.app_shell import step_card
from core import run_tts_script
from backend.architectures.hsvc.tts import native_tts_options
from frontend.tabs.inference.inference import (
    change_choices,
    create_folder_and_move_files,
    default_weight,
    extract_model_and_epoch,
    filter_dropdowns,
    get_files,
    get_speakers_id,
    match_index,
    path_choices,
    refresh_embedders_folders,
    update_filter_visibility,
)
from frontend.tabs.settings.sections.filter import (
    get_filter_trigger,
    load_config_filter,
)

i18n = I18nAuto()


with open(
    os.path.join("backend", "lib", "tools", "tts_voices.json"), "r", encoding="utf-8"
) as file:
    tts_voices_data = json.load(file)


def tts_voice_label(voice: dict) -> str:
    friendly = voice.get("FriendlyName") or ""
    if " - " in friendly:
        microsoft, language = friendly.rsplit(" - ", 1)
        return f"{language} — {microsoft}"
    return voice.get("ShortName", "")


voice_choices = [(tts_voice_label(v), v.get("ShortName", "")) for v in tts_voices_data]
short_names = [v.get("ShortName", "") for v in tts_voices_data]


LANGUAGE_NAMES = {
    "ar": "Arabic",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "ta": "Tamil",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


def native_speaker_choices(options, lang, voice_source, selected=None):
    voices = options.get("speakers", [])
    if voice_source == "default" and any(voice["languages"] for voice in voices):
        voices = [voice for voice in voices if lang in voice["languages"]]
    choices = [
        (f"{voice['name']} ({voice['id']})", str(voice["id"])) for voice in voices
    ]
    ids = {value for _, value in choices}
    if selected in ids:
        return choices, selected
    default = options.get("default_speakers", {}).get(lang)
    for voice in voices:
        if default == voice["name"] or str(default) == str(voice["id"]):
            return choices, str(voice["id"])
    return choices, choices[0][1] if choices else None


def process_input(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            file.read()
        gr.Info(i18n("The file has been loaded!"))
        return file_path, file_path
    except UnicodeDecodeError:
        gr.Info(i18n("The file has to be in UTF-8 encoding."))
        return None, None


# TTS tab
def tts_tab():
    trigger = get_filter_trigger()
    tts_mode = gr.Radio(
        label=i18n("Speech Engine"),
        choices=[
            (i18n("Native HSVC"), "hsvc-native"),
            (i18n("Edge TTS + HSVC"), "edge-hsvc"),
            (i18n("Edge TTS + RVC"), "edge-rvc"),
        ],
        value="edge-rvc",
    )
    hstts_voice_source = gr.Radio(
        label=i18n("Native Voice Source"),
        choices=[
            (i18n("Default Voices"), "default"),
            (i18n("Custom Model (Trained)"), "custom"),
            (i18n("One-Shot (Reference Audio)"), "oneshot"),
        ],
        value="default",
        visible=False,
    )
    with step_card(
        1,
        "Voice Model",
        i18n,
        description="Select the voice model and index file used for conversion.",
    ) as voice_model_card:
        with gr.Row():
            with gr.Column(scale=1, min_width=240):
                model_file = gr.Dropdown(
                    label=i18n("Voice Model"),
                    info=i18n("Select the voice model to use for the conversion."),
                    choices=path_choices(
                        sorted(get_files("model"), key=extract_model_and_epoch)
                    ),
                    interactive=True,
                    value=default_weight,
                    allow_custom_value=True,
                )
            with gr.Column(scale=1, min_width=240):
                index_file = gr.Dropdown(
                    label=i18n("Index File"),
                    info=i18n("Select the index file to use for the conversion."),
                    choices=path_choices(sorted(get_files("index"))),
                    value=match_index(default_weight),
                    interactive=True,
                    allow_custom_value=True,
                )
        filter_box_tts = gr.Textbox(
            label=i18n("Filter"),
            info=i18n("Path must contain:"),
            placeholder=i18n("Type to filter..."),
            interactive=True,
            scale=0,
            visible=load_config_filter(),
            elem_id="filter_box_tts",
        )
        filter_box_tts.blur(
            fn=filter_dropdowns,
            inputs=[filter_box_tts],
            outputs=[model_file, index_file],
        )
        trigger.change(
            fn=update_filter_visibility,
            inputs=[trigger],
            outputs=[filter_box_tts, model_file, index_file],
            show_progress=False,
        )
        with gr.Row():
            unload_button = gr.Button(i18n("Unload Voice"), size="sm")
            refresh_button = gr.Button(i18n("Refresh models and indexes"), size="sm")

            unload_button.click(
                fn=lambda: (
                    {"value": "", "__type__": "update"},
                    {"value": "", "__type__": "update"},
                ),
                inputs=[],
                outputs=[model_file, index_file],
            )

    with step_card(
        2,
        "Speech Input",
        i18n,
        description="Pick a TTS voice, speed and enter text or upload a file.",
    ):
        with gr.Column(scale=1, min_width=0):
            tts_voice = gr.Dropdown(
                label=i18n("TTS Voices"),
                info=i18n("Select the TTS voice to use for the conversion."),
                choices=voice_choices,
                interactive=True,
                value=random.choice(short_names),
                elem_classes="applio-tts-voice",
            )
        with gr.Column(visible=False) as native_inputs:
            hstts_ref_audio = gr.Audio(
                label=i18n("Reference Audio (3–10 s target voice)"),
                type="filepath",
                editable=False,
                visible=False,
            )
            with gr.Row():
                hstts_language = gr.Dropdown(
                    label=i18n("Native TTS Language"),
                    interactive=True,
                    allow_custom_value=True,
                )
                hstts_speaker = gr.Dropdown(
                    label=i18n("Native Speaker"),
                    interactive=True,
                    allow_custom_value=True,
                )
            hstts_steps = gr.Slider(
                minimum=4,
                maximum=32,
                step=1,
                value=12,
                label=i18n("Sampling Steps"),
                info=i18n(
                    "Higher values sharpen pronunciation and prosody (12–16 recommended)."
                ),
                interactive=True,
            )
            hstts_model = gr.File(
                label=i18n(
                    "HSTTS Checkpoint (optional — defaults to HSTTS-Base-48k_v5_31M)"
                ),
                file_types=[".pth"],
                type="filepath",
            )
            native_status = gr.Markdown(visible=False)
            native_options = gr.State({})
        tts_rate = gr.Slider(
            minimum=-100,
            maximum=100,
            step=1,
            label=i18n("TTS Speed"),
            info=i18n("Increase or decrease TTS speed."),
            value=0,
            interactive=True,
        )
        with gr.Tabs(elem_classes="applio-input-mode"):
            with gr.Tab(label=i18n("Text to Speech")):
                tts_text = gr.Textbox(
                    label=i18n("Text to Synthesize"),
                    info=i18n("Enter the text to synthesize."),
                    placeholder=i18n("Enter text to synthesize"),
                    lines=3,
                )
            with gr.Tab(label=i18n("File to Speech")):
                txt_file = gr.File(
                    label=i18n("Upload a .txt file"),
                    type="filepath",
                )
                input_tts_path = gr.Textbox(
                    label=i18n("Input path for text file"),
                    placeholder=i18n(
                        "The path to the text file that contains content for text to speech."
                    ),
                    value="",
                    interactive=True,
                )
    with step_card(
        3,
        "Conversion Parameters",
        i18n,
        description="Tune pitch, voice matching, algorithms and output settings.",
    ):
        pitch = gr.Slider(
            minimum=-24,
            maximum=24,
            step=1,
            label=i18n("Pitch"),
            info=i18n(
                "Set the pitch of the audio, the higher the value, the higher the pitch."
            ),
            value=0,
            interactive=True,
        )
        with gr.Accordion(i18n("Advanced Settings"), open=False) as conversion_settings:
            with gr.Accordion(i18n("Voice Matching"), open=True):
                index_rate = gr.Slider(
                    minimum=0,
                    maximum=1,
                    label=i18n("Search Feature Ratio"),
                    info=i18n(
                        "Influence exerted by the index file; a higher value corresponds to greater influence. However, opting for lower values can help mitigate artifacts present in the audio."
                    ),
                    value=0.75,
                    interactive=True,
                )
                rms_mix_rate = gr.Slider(
                    minimum=0,
                    maximum=1,
                    label=i18n("Volume Envelope"),
                    info=i18n(
                        "Substitute or blend with the volume envelope of the output. The closer the ratio is to 1, the more the output envelope is employed."
                    ),
                    value=1,
                    interactive=True,
                )
                protect = gr.Slider(
                    minimum=0,
                    maximum=0.5,
                    label=i18n("Protect Voiceless Consonants"),
                    info=i18n(
                        "Lower values reduce the index’s influence on voiceless consonants and breath sounds, helping preserve them during conversion. Protection is strongest at 0.0 and off at 0.5."
                    ),
                    value=0.5,
                    interactive=True,
                )
            with gr.Accordion(i18n("Models & Algorithms"), open=False):
                sid = gr.Dropdown(
                    label=i18n("Speaker ID"),
                    info=i18n("Select the speaker ID to use for the conversion."),
                    choices=get_speakers_id(model_file.value),
                    value=0,
                    interactive=True,
                )
                f0_method = gr.Dropdown(
                    filterable=False,
                    label=i18n("Pitch extraction algorithm"),
                    info=i18n(
                        "Auto uses RMVPE and checks uncertain HSVC notes with SwiftF0."
                    ),
                    choices=[
                        "auto",
                        "crepe",
                        "rmvpe",
                        "fcpe",
                        "swift",
                        "hspe",
                        "hspe-fast",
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
                        "spin",
                        "spin-v2",
                        "chinese-hubert-base",
                        "japanese-hubert-base",
                        "korean-hubert-base",
                        "custom",
                    ],
                    value="contentvec",
                    interactive=True,
                )
                with gr.Column(visible=False) as embedder_custom:
                    with gr.Accordion(i18n("Custom Embedder"), open=True):
                        with gr.Row():
                            embedder_model_custom = gr.Dropdown(
                                label=i18n("Select Custom Embedder"),
                                choices=path_choices(refresh_embedders_folders()),
                                interactive=True,
                                allow_custom_value=True,
                            )
                            refresh_embedders_button = gr.Button(
                                i18n("Refresh embedders")
                            )
                        folder_name_input = gr.Textbox(
                            label=i18n("Folder Name"), interactive=True
                        )
                        with gr.Row():
                            bin_file_upload = gr.File(
                                label=i18n("Upload .bin"),
                                type="filepath",
                                interactive=True,
                            )
                            config_file_upload = gr.File(
                                label=i18n("Upload .json"),
                                type="filepath",
                                interactive=True,
                            )
                        move_files_button = gr.Button(
                            i18n("Move files to custom embedder folder")
                        )
            with gr.Accordion(i18n("Advanced Pitch & Tuning"), open=False):
                autotune = gr.Checkbox(
                    label=i18n("Autotune"),
                    info=i18n(
                        "Apply a soft autotune to your inferences, recommended for singing conversions."
                    ),
                    visible=True,
                    value=False,
                    interactive=True,
                )
                autotune_strength = gr.Slider(
                    minimum=0,
                    maximum=1,
                    label=i18n("Autotune Strength"),
                    info=i18n(
                        "Set the autotune strength - the more you increase it the more it will snap to the chromatic grid."
                    ),
                    visible=False,
                    value=1,
                    interactive=True,
                )
                proposed_pitch = gr.Checkbox(
                    label=i18n("Proposed Pitch"),
                    info=i18n(
                        "Adjust the input audio pitch to match the voice model range."
                    ),
                    visible=True,
                    value=False,
                    interactive=True,
                )
                proposed_pitch_threshold = gr.Slider(
                    minimum=50.0,
                    maximum=1200.0,
                    label=i18n("Proposed Pitch Threshold"),
                    info=i18n(
                        "Male voice models typically use 155.0 and female voice models typically use 255.0."
                    ),
                    visible=False,
                    value=155.0,
                    interactive=True,
                )
                f0_file = gr.File(
                    label=i18n(
                        "The f0 curve represents the variations in the base frequency of a voice over time, showing how pitch rises and falls."
                    ),
                    visible=True,
                )
            with gr.Accordion(i18n("Audio cleanup"), open=False):
                hsvc_auto_gain = gr.Checkbox(
                    label=i18n("Raise quiet HSVC audio toward −16 LUFS (up to 6 dB)"),
                    value=True,
                )
                hsvc_clarity = gr.Checkbox(
                    label=i18n("Preserve consonant detail in HSVC"), value=True
                )
                cleanup_mode = gr.Dropdown(
                    label=i18n("Audio cleanup"),
                    choices=[
                        (i18n("Off"), "off"),
                        (i18n("Light cleanup (FFmpeg)"), "light"),
                        (i18n("Speech enhancement (DeepFilterNet3)"), "speech"),
                    ],
                    value="off",
                    interactive=True,
                    info=i18n(
                        "Cleans converted speech before export. Leave Off for clean TTS. Speech mode downloads about 35 MB on first use; processing stays local."
                    ),
                )
                cleanup_strength = gr.Slider(
                    minimum=1,
                    maximum=30,
                    step=1,
                    value=12,
                    label=i18n("Noise reduction limit (dB)"),
                    interactive=True,
                )
            with gr.Accordion(i18n("Formant Shifting"), open=False):
                formant_shifting = gr.Checkbox(
                    label=i18n("Formant Shifting"),
                    info=i18n(
                        "Enable formant shifting. Used for male to female and vice-versa convertions."
                    ),
                    visible=True,
                    value=False,
                    interactive=True,
                )
                formant_qfrency = gr.Slider(
                    minimum=0,
                    maximum=16,
                    step=0.1,
                    label=i18n("Quefrency for formant shifting"),
                    info=i18n("Modifies formants width and spectral envelope."),
                    visible=False,
                    value=1.0,
                    interactive=True,
                )
                formant_timbre = gr.Slider(
                    minimum=0,
                    maximum=16,
                    step=0.1,
                    label=i18n("Timbre for formant shifting"),
                    info=i18n("Adjusts vocal tract length / timbre brightness."),
                    visible=False,
                    value=1.0,
                    interactive=True,
                )
        with gr.Accordion(i18n("Output Settings"), open=False):
            output_tts_path = gr.Textbox(
                label=i18n("Output Path for TTS Audio"),
                placeholder=i18n("Enter output path"),
                value=os.path.join(now_dir, "assets", "audios", "tts_output.wav"),
                interactive=True,
            )
            output_rvc_path = gr.Textbox(
                label=i18n("Output Path for Converted Audio"),
                placeholder=i18n("Enter output path"),
                value=os.path.join(now_dir, "assets", "audios", "tts_rvc_output.wav"),
                interactive=True,
            )
            export_format = gr.Dropdown(
                filterable=False,
                label=i18n("Export Format"),
                info=i18n("Select the format to export the audio."),
                choices=["WAV", "MP3", "FLAC", "OGG", "M4A"],
                value="WAV",
                interactive=True,
            )

    def update_route(route, voice_source):
        native = route == "hsvc-native"
        oneshot = native and voice_source == "oneshot"
        edge = gr.update(visible=not native)
        voice_model = gr.update(visible=not native or voice_source == "custom")
        native_only = gr.update(visible=native)
        return (
            voice_model,
            edge,
            native_only,
            native_only,
            gr.update(visible=oneshot),
            gr.update(visible=native and not oneshot),
            edge,
            edge,
            edge,
            gr.update(interactive=not native),
        )

    def refresh_native_options(
        route, checkpoint, voice_source, voice_model, lang, speaker, previous
    ):
        if route != "hsvc-native":
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        needs_voice = voice_source == "custom" and not voice_model
        decoder = voice_model if voice_source == "custom" else None
        try:
            options = native_tts_options(checkpoint, decoder)
        except (ValueError, OSError, RuntimeError) as error:
            status = gr.update(value=str(error), visible=True)
            empty = gr.update(choices=[], value=None)
            return empty, empty, {}, status

        languages = options["languages"] or list(options["default_speakers"]) or ["en"]
        if lang not in languages:
            lang = "en" if "en" in languages else languages[0]
        message = ""
        if needs_voice:
            options = {**options, "speakers": [], "default_speakers": {}}
            message = i18n("Choose your fine-tuned HSVC checkpoint under Voice Model.")
        elif voice_source == "oneshot":
            message = i18n(
                "Upload or record a 3–10 s voice clip above to clone its timbre and prosody."
            )
        if options["hsvc_decoder"] != previous.get("hsvc_decoder") or options[
            "tts_model"
        ] != previous.get("tts_model"):
            speaker = None
        choices, selected = native_speaker_choices(options, lang, voice_source, speaker)
        language_choices = [
            (i18n(LANGUAGE_NAMES.get(code, code)), code) for code in languages
        ]
        return (
            gr.update(choices=language_choices, value=lang),
            gr.update(choices=choices, value=selected),
            options,
            gr.update(value=message, visible=bool(message)),
        )

    route_outputs = [
        voice_model_card,
        tts_voice,
        hstts_voice_source,
        native_inputs,
        hstts_ref_audio,
        hstts_speaker,
        conversion_settings,
        output_rvc_path,
        export_format,
        index_file,
    ]
    metadata_inputs = [
        tts_mode,
        hstts_model,
        hstts_voice_source,
        model_file,
        hstts_language,
        hstts_speaker,
        native_options,
    ]
    metadata_outputs = [hstts_language, hstts_speaker, native_options, native_status]
    for selector in (tts_mode, hstts_voice_source):
        selector.change(
            fn=update_route,
            inputs=[tts_mode, hstts_voice_source],
            outputs=route_outputs,
            show_progress=False,
        ).then(
            fn=refresh_native_options,
            inputs=metadata_inputs,
            outputs=metadata_outputs,
            show_progress=False,
        )
    for selector in (hstts_model, model_file):
        selector.change(
            fn=refresh_native_options,
            inputs=metadata_inputs,
            outputs=metadata_outputs,
            show_progress=False,
        )

    def refresh_native_speakers(options, lang, voice_source, speaker):
        choices, selected = native_speaker_choices(options, lang, voice_source, speaker)
        return gr.update(choices=choices, value=selected)

    hstts_language.input(
        fn=refresh_native_speakers,
        inputs=[native_options, hstts_language, hstts_voice_source, hstts_speaker],
        outputs=[hstts_speaker],
        show_progress=False,
    )

    def enforce_terms(terms_accepted, *args):
        if not terms_accepted:
            message = i18n("You must agree to the Terms of Use to proceed.")
            gr.Info(message)
            return message, None
        try:
            gr.Info(i18n("Starting text-to-speech..."))
            mode, native_model, language, speaker, voice_source, ref_audio, steps = (
                args[-7:]
            )
            result = run_tts_script(
                *args[:-9],
                hsvc_auto_gain=args[-9],
                hsvc_clarity=args[-8],
                tts_mode=mode,
                hstts_model=native_model,
                hstts_language=language,
                hstts_speaker=speaker,
                hstts_voice_source=voice_source,
                hstts_ref_audio=ref_audio,
                hstts_steps=int(steps or 12),
            )
            gr.Info(result[0])
            return result
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            gr.Warning(str(error))
            return str(error), None
        except Exception:
            traceback.print_exc()
            gr.Warning(
                i18n(
                    "An error occurred during TTS conversion. Please check the console logs for more details."
                )
            )
            return (
                i18n(
                    "An error occurred during TTS conversion. Please check the console logs for more details."
                ),
                None,
            )

    with step_card(
        4,
        "Generate Speech",
        i18n,
        description="Agree to the terms and generate speech with your voice model.",
    ):
        terms_checkbox = gr.Checkbox(
            label=i18n("I agree to the terms of use"),
            info=i18n(
                "Please ensure compliance with the terms and conditions detailed in [this document](https://github.com/IAHispano/Applio/blob/main/TERMS_OF_USE.md) before proceeding with your inference."
            ),
            value=False,
            interactive=True,
        )
        convert_button = gr.Button(i18n("Convert"), variant="primary")
        with gr.Row(equal_height=True, elem_classes="applio-output-row"):
            vc_output1 = gr.Textbox(
                label=i18n("TTS output"),
                info=i18n("The output information will be displayed here."),
            )
            vc_output2 = gr.Audio(label=i18n("Export Audio"))

    def toggle_visible(checkbox):
        return {"visible": checkbox, "__type__": "update"}

    def toggle_visible_formant(checkbox):
        return [
            {"visible": checkbox, "__type__": "update"},
            {"visible": checkbox, "__type__": "update"},
        ]

    def toggle_visible_embedder_custom(embedder_model):
        if embedder_model == "custom":
            return {"visible": True, "__type__": "update"}
        return {"visible": False, "__type__": "update"}

    autotune.change(
        fn=toggle_visible,
        inputs=[autotune],
        outputs=[autotune_strength],
    )
    proposed_pitch.change(
        fn=toggle_visible,
        inputs=[proposed_pitch],
        outputs=[proposed_pitch_threshold],
    )
    formant_shifting.change(
        fn=toggle_visible_formant,
        inputs=[formant_shifting],
        outputs=[formant_qfrency, formant_timbre],
    )

    def refresh_tts_models(model):
        models, indexes, _, speakers, _ = change_choices(model)
        return models, indexes, speakers

    model_file.change(
        fn=lambda model: (
            match_index(model),
            gr.update(choices=get_speakers_id(model), value=0),
        ),
        inputs=[model_file],
        outputs=[index_file, sid],
    )
    refresh_button.click(
        fn=refresh_tts_models,
        inputs=[model_file],
        outputs=[model_file, index_file, sid],
    ).then(
        fn=filter_dropdowns,
        inputs=[filter_box_tts],
        outputs=[model_file, index_file],
    )
    txt_file.upload(
        fn=process_input,
        inputs=[txt_file],
        outputs=[input_tts_path, txt_file],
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
    convert_button.click(
        fn=enforce_terms,
        inputs=[
            terms_checkbox,
            input_tts_path,
            tts_text,
            tts_voice,
            tts_rate,
            pitch,
            index_rate,
            rms_mix_rate,
            protect,
            f0_method,
            output_tts_path,
            output_rvc_path,
            model_file,
            index_file,
            autotune,
            autotune_strength,
            proposed_pitch,
            proposed_pitch_threshold,
            export_format,
            embedder_model,
            embedder_model_custom,
            sid,
            formant_shifting,
            formant_qfrency,
            formant_timbre,
            cleanup_mode,
            cleanup_strength,
            hsvc_auto_gain,
            hsvc_clarity,
            tts_mode,
            hstts_model,
            hstts_language,
            hstts_speaker,
            hstts_voice_source,
            hstts_ref_audio,
            hstts_steps,
        ],
        outputs=[vc_output1, vc_output2],
    )
