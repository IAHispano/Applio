"""Compatibility entry point for standalone HSVC checkpoint conversion."""

import sys

from hsvc.cli import main as hsvc_main
from hsvc.convert import batch_convert_hsvc_checkpoint, convert_hsvc_checkpoint

__all__ = ["batch_convert_hsvc_checkpoint", "convert_hsvc_checkpoint", "main"]


def main():
    hsvc_main(["convert-sr", *sys.argv[1:]])


if __name__ == "__main__":
    main()
