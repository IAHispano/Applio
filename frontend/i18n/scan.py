import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANGUAGES_DIR = Path(__file__).parent / "languages"
EXCLUDE = {".venv", "env", ".git", "__pycache__", "tests"}


def _strings_from_expr(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value] if node.value.strip() else []
    if isinstance(node, ast.IfExp):
        return _strings_from_expr(node.body) + _strings_from_expr(node.orelse)
    return []


def extract_i18n_strings(tree, rel_path: str):
    strings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else None)
            )
            if name in ("i18n", "translate") and node.args:
                strings.extend(_strings_from_expr(node.args[0]))
            elif name in ("step_card", "step_header"):
                if len(node.args) >= 2:
                    strings.extend(_strings_from_expr(node.args[1]))
                if len(node.args) >= 4:
                    strings.extend(_strings_from_expr(node.args[3]))
                for kw in node.keywords:
                    if kw.arg in ("title", "description"):
                        strings.extend(_strings_from_expr(kw.value))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    continue
                if rel_path == "frontend/ui/app_shell.py" and target.id == "SECTIONS":
                    if isinstance(node.value, (ast.Tuple, ast.List)):
                        for section in node.value.elts:
                            if (
                                isinstance(section, (ast.Tuple, ast.List))
                                and len(section.elts) == 2
                            ):
                                strings.extend(_strings_from_expr(section.elts[0]))
                                if isinstance(section.elts[1], (ast.Tuple, ast.List)):
                                    for item in section.elts[1].elts:
                                        if (
                                            isinstance(item, (ast.Tuple, ast.List))
                                            and len(item.elts) >= 2
                                        ):
                                            strings.extend(
                                                _strings_from_expr(item.elts[1])
                                            )
                elif (
                    rel_path == "frontend/ui/app_shell.py"
                    and target.id == "DESCRIPTIONS"
                ):
                    if isinstance(node.value, ast.Dict):
                        for val in node.value.values:
                            strings.extend(_strings_from_expr(val))
                elif (
                    rel_path == "frontend/tabs/tts/tts.py"
                    and target.id == "LANGUAGE_NAMES"
                ):
                    if isinstance(node.value, ast.Dict):
                        for val in node.value.values:
                            strings.extend(_strings_from_expr(val))
                elif (
                    rel_path == "frontend/tabs/settings/sections/lang.py"
                    and target.id == "AUTO_LANGUAGE"
                ):
                    strings.extend(_strings_from_expr(node.value))
    return strings


def process_file(path: Path):
    try:
        code = path.read_text(encoding="utf8", errors="ignore")
    except Exception:
        return []
    rel = path.relative_to(ROOT).as_posix()
    if (
        "i18n" not in code
        and "translate" not in code
        and "step_card" not in code
        and "step_header" not in code
        and rel
        not in (
            "frontend/ui/app_shell.py",
            "frontend/tabs/tts/tts.py",
            "frontend/tabs/settings/sections/lang.py",
        )
    ):
        return []
    try:
        tree = ast.parse(code, filename=str(path))
    except SyntaxError:
        return []
    found = extract_i18n_strings(tree, rel)
    if found and "--quiet" not in sys.argv:
        print(rel, len(found))
    return found


def main():
    check_mode = "--check" in sys.argv
    prune_mode = "--prune" in sys.argv

    code_keys = set()
    for py_file in sorted(ROOT.rglob("*.py")):
        if any(part in EXCLUDE for part in py_file.parts):
            continue
        code_keys.update(process_file(py_file))

    standard_file = LANGUAGES_DIR / "en_US.json"
    standard_data = json.loads(standard_file.read_text(encoding="utf-8"))
    standard_keys = set(standard_data.keys())
    unused_keys = standard_keys - code_keys
    missing_keys = code_keys - standard_keys

    print(f"\nTotal unique extracted keys: {len(code_keys)}")
    print(
        f"en_US.json keys: {len(standard_keys)} (unused: {len(unused_keys)}, missing: {len(missing_keys)})"
    )
    if missing_keys:
        for k in sorted(missing_keys):
            print("\tMISSING:", k)

    if check_mode:
        errors = len(missing_keys)
        for lang_file in sorted(LANGUAGES_DIR.glob("*.json")):
            if lang_file.name == "en_US.json":
                continue
            data = json.loads(lang_file.read_text(encoding="utf-8"))
            lang_missing = standard_keys - set(data.keys())
            if lang_missing:
                print(f"{lang_file.name}: missing {len(lang_missing)} keys")
                errors += len(lang_missing)
        if errors:
            sys.exit(1)
        print("All Applio i18n dictionaries are complete and in sync.")
        return

    if not code_keys:
        print("No keys found, skipping write to avoid wiping en_US.json")
        return

    merged_keys = code_keys if prune_mode else (standard_keys | code_keys)
    new_data = {k: k for k in sorted(merged_keys)}
    standard_file.write_text(
        json.dumps(new_data, ensure_ascii=False, indent=4, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
