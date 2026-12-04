"""F0 curve extraction (engine utility, no UI dependencies)."""

import os
import sys

now_dir = os.getcwd()
if now_dir not in sys.path:
    sys.path.append(now_dir)

import librosa
from matplotlib import pyplot as plt

from rvc.lib.predictors.F0Extractor import F0Extractor
from rvc.lib.user_config import get_logs_dir, get_outputs_dir


def extract_f0_curve(
    audio_path: str,
    method: str,
    image_path: str = None,
    txt_path: str = None,
):
    """Export a pitch plot and curve without decoding the input twice."""
    print("Extracting F0 Curve...")
    default_dir = (
        get_outputs_dir()
        if (os.environ.get("APPLIO_OUTPUTS_DIR") or "").strip()
        else get_logs_dir()
    )
    image_path = image_path or os.path.join(default_dir, "f0_plot.png")
    txt_path = txt_path or os.path.join(default_dir, "f0_curve.txt")
    os.makedirs(os.path.dirname(os.path.abspath(image_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(txt_path)), exist_ok=True)
    sr = librosa.get_samplerate(audio_path)
    hop_length = 160

    librosa.note_to_hz("C1")
    librosa.note_to_hz("C8")

    f0_extractor = F0Extractor(audio_path, sample_rate=sr, method=method)
    f0 = f0_extractor.extract_f0()

    plt.figure(figsize=(10, 4))
    plt.plot(f0)
    plt.title(method)
    plt.xlabel("Time (frames)")
    plt.ylabel("Frequency (Hz)")
    plt.savefig(image_path)
    plt.close()

    with open(txt_path, "w") as txtfile:
        for i, f0_value in enumerate(f0):
            frequency = i * sr / hop_length
            txtfile.write(f"{frequency},{f0_value}\n")

    print("F0 Curve extracted successfully!")
    return image_path, txt_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Applio F0 Curve Extractor")
    parser.add_argument("--input-path", required=True, help="Input audio file")
    parser.add_argument("--method", default="rmvpe", help="Pitch extraction method")
    parser.add_argument("--output-image", default=None, help="Output plot image path")
    parser.add_argument(
        "--output-txt", default=None, help="Output curve text file path"
    )
    args = parser.parse_args()

    extract_f0_curve(
        audio_path=args.input_path,
        method=args.method,
        image_path=args.output_image,
        txt_path=args.output_txt,
    )
