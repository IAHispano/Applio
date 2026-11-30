"""Compatibility entry point for Applio's former standalone HSVC inference CLI."""

import sys

from hsvc.audio import clean_hsvc_controls, compute_energy_100hz_torch
from hsvc.cli import main as hsvc_main
from hsvc.pipeline import HSVCPipeline

__all__ = ["HSVCPipeline", "clean_hsvc_controls", "compute_energy_100hz_torch", "main"]


def main():
    hsvc_main(
        [
            "infer",
            "--embedder",
            "models/embedders/contentvec",
            "--rmvpe-path",
            "models/predictors/rmvpe.pt",
            *sys.argv[1:],
        ]
    )


if __name__ == "__main__":
    main()
