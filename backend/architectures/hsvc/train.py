"""Compatibility entry point for Applio's former HSVC training CLI."""

import inspect
import os
import sys

from hsvc.train import main as hsvc_main, train_hsvc

__all__ = ["main", "train_hsvc"]


def _configured_precision() -> str:
    try:
        from backend.lib.user_config import load_config

        val = str(load_config().get("precision", "auto") or "auto").strip().lower()
        if val in ("auto", "fp32", "fp16", "bf16"):
            return val
    except Exception:
        pass
    return "auto"


def main():
    extra = list(sys.argv[1:])
    prec = _configured_precision()
    os.environ.setdefault("HSVC_PRECISION", prec)
    has_precision_flag = any(
        arg == "--precision" or arg.startswith("--precision=") for arg in extra
    )
    prefix = [
        "--base-package",
        "models/pretraineds/hsvc/HSVC-Base-48k_v5_21M.pth",
        "--base-discriminator",
        "models/pretraineds/hsvc/HSVC-Base-48k_v5_21M_d.pth",
    ]
    if (
        not has_precision_flag
        and "precision" in inspect.signature(train_hsvc).parameters
    ):
        prefix.extend(["--precision", prec])
    hsvc_main([*prefix, *extra])


if __name__ == "__main__":
    main()
