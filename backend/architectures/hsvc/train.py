"""Compatibility entry point for Applio's former HSVC training CLI."""

import sys

from hsvc.train import main as hsvc_main, train_hsvc

__all__ = ["main", "train_hsvc"]


def main():
    hsvc_main(
        [
            "--base-package",
            "models/pretraineds/hsvc/HSVC-Base-48k_v4.1_21M.pth",
            "--base-discriminator",
            "models/pretraineds/hsvc/HSVC-Base-48k_v4.1_21M_d.pth",
            *sys.argv[1:],
        ]
    )


if __name__ == "__main__":
    main()
