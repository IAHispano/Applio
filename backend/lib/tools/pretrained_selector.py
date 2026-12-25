"""Compatibility entry point for callers using the standalone selector."""


def pretrained_selector(vocoder, sample_rate):
    from backend.lib.tools.prerequisites_download import ensure_pretrained

    if str(sample_rate).strip().lower() == "auto":
        return ensure_pretrained(vocoder, "auto")
    return ensure_pretrained(vocoder, int(sample_rate))
