"""Launch Applio's Gradio frontend from the project directory."""

import os
from pathlib import Path

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    from frontend.app import main

    main()
