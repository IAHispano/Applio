"""Resolve HSVC V5 native TTS and one-shot reference encoder checkpoints."""

from pathlib import Path


def resolve_hstts_model(path=None) -> Path:
    """Return an explicit HSTTS .pth checkpoint, or auto-download HSTTS-Base-48k_v5_31M."""
    if not path:
        local = Path("models/pretraineds/hsvc/HSTTS-Base-48k_v5_31M.pth")
        if local.is_file() and local.stat().st_size > 0:
            return local.resolve()
        from hsvc.hub import download_tts_base

        return download_tts_base()

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"HSTTS checkpoint not found: {source}")
    if source.suffix.lower() != ".pth":
        raise ValueError("Select a valid HSTTS .pth checkpoint.")
    return source


def resolve_hsvc_v5_base(path=None) -> Path:
    """Return an explicit HSVC generator .pth checkpoint, or auto-download HSVC-Base-48k_v5_21M."""
    if path:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"HSVC checkpoint not found: {source}")
        return source

    local = Path("models/pretraineds/hsvc/HSVC-Base-48k_v5_21M.pth")
    if local.is_file() and local.stat().st_size > 0:
        return local.resolve()

    from hsvc.hub import download_pretrained

    return Path(download_pretrained("v5")).resolve()


def resolve_hsvc_ref_encoder(path=None) -> Path:
    """Return an explicit HSVCReferenceEncoder .pth, or auto-download the V5 one-shot encoder."""
    if path:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"HSVC reference encoder not found: {source}")
        return source

    for candidate in (
        Path("models/pretraineds/hsvc/HSVC-Base-48k_v5_21M_ref_encoder.pth"),
        Path("models/pretraineds/hsvc/HSVC-Base-48k_v5_21M_ref_encoder_fp16.pth"),
    ):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.resolve()

    from hsvc.hub import download_pretrained

    return Path(download_pretrained("v5-ref-encoder")).resolve()


def native_tts_options(path=None, decoder=None):
    """Read the selected model's languages and voices for the TTS controls."""
    from hsvc.tts import get_tts_options

    checkpoint = resolve_hstts_model(path) if path else None
    return get_tts_options(checkpoint, hsvc_checkpoint=decoder)
