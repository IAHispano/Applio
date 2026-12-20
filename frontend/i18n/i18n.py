import os, sys
import json
from pathlib import Path
from locale import getlocale

from frontend.preferences import read_preferences

now_dir = os.getcwd()
sys.path.append(now_dir)


class I18nAuto:
    LANGUAGE_PATH = os.path.join(now_dir, "frontend", "i18n", "languages")

    def __init__(self, language=None):
        lang = read_preferences()["lang"]
        override = lang["override"]
        lang_prefix = lang["selected_lang"]

        self.language = lang_prefix

        if override == False:
            language = language or getlocale()[0]
            lang_prefix = language[:2] if language is not None else "en"
            available_languages = self._get_available_languages()
            matching_languages = [
                lang for lang in available_languages if lang.startswith(lang_prefix)
            ]
            self.language = matching_languages[0] if matching_languages else "en_US"

        self.language_map = self._load_language_list()

    def _load_language_list(self):
        try:
            file_path = Path(self.LANGUAGE_PATH) / f"{self.language}.json"
            with open(file_path, "r", encoding="utf-8") as file:
                return json.load(file)
        except FileNotFoundError:
            fallback = Path(self.LANGUAGE_PATH) / "en_US.json"
            with open(fallback, "r", encoding="utf-8") as file:
                return json.load(file)

    def _get_available_languages(self):
        language_files = [path.stem for path in Path(self.LANGUAGE_PATH).glob("*.json")]
        return language_files

    def _language_exists(self, language):
        return (Path(self.LANGUAGE_PATH) / f"{language}.json").exists()

    def __call__(self, key):
        return self.language_map.get(key, key)
