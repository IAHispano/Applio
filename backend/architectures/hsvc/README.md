# HSVC — Harmonic-Spectral Voice Conversion (48 kHz)

**HSVC** (*Harmonic-Spectral Voice Conversion*) is Applio's native 48 kHz voice conversion architecture designed as a modern, real-time-capable counterpart to classic RVC v2 (both architectures remain available side-by-side in training, and inference/realtime auto-detect checkpoints automatically).

The [HSVC technical report](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Technical_Report.pdf) documents the V5 architecture, benchmark protocols, matched single-speaker RVC v2 comparison, multi-paradigm `vc-benchmark` evaluation, and limitations.

---

## Installation and development

Applio installs the [standalone HSVC package](https://pypi.org/project/hsvc/) from PyPI (`hsvc[train,faiss,tts]`) via [`requirements-engine.txt`](../../../requirements-engine.txt). To update an existing checkout, run the engine installer from the Applio directory.

```bash
python -m pip install -r requirements-engine.txt
```

The standalone repository owns the generator, feature streamer, losses, training, and packaged configs. Applio owns its UI, offline and live audio integration, and experiment orchestration. The former Applio commands for HSVC inference, training, pretraining, dataset preparation, and checkpoint conversion forward to the package. Develop engine changes in [IAHispano/HSVC](https://github.com/IAHispano/HSVC) and publish a GitHub Release to push the new version to PyPI automatically. For a local engine checkout, install that checkout in the Applio environment with `python -m pip install -e /path/to/HSVC`.

## Architecture Overview

Instead of upsampling raw waveforms through transposed convolutions (`ConvTranspose1d`), HSVC operates directly in the **harmonic-spectral STFT domain** at 48 kHz (`hop = 240` samples = `5 ms`, `n_fft = 2048`, `win = 960` Hann window):

```text
SpIn v2 (50 Hz -> 100 Hz linear) ──► Speaker-Invariant Bottleneck (768 -> 256 -> 384)
                                                    │
F0 + VUV Conf + 10 ms Energy + HF Energy ──► Prosody Frontend (19-d Fourier/Dynamics)
                                                    │
                                     ┌──────────────▼──────────────┐
                                     │   Neural Timbre Memory Bank │  (16 phoneme/register prototypes/spk)
                                     └──────────────┬──────────────┘
                                                    │
                     100 Hz ConvNeXt-FiLM Backbone (8 blocks, 20 ms convolution right context)
                                                    │
                     200 Hz Sub-Frame ConvNeXt-FiLM Refiner (4 blocks, 5 ms convolution right context)
                                                    │
             ┌──────────────────────────────────────┴──────────────────────────────────────┐
             ▼                                                                             ▼
   Raised-Cosine Harmonic Source                                             Causal FreqCoord 2D Spectral Refiner
  • Aligned + golden-ratio phase-scattered pulses                           • 128-bin ERB + log/lin freq coords
  • Energy-gated glottal-sync noise                                         • 4 × Causal Per-Frame ConvNeXt-GLU FiLM
             │                                                                             │
             └─────────────────────────► 256-Band Cepstral Phase Prior ◄──────────────────────┘
                                          Complex Harmonic & Noise Filtering
                                                    │
                             Silence-Gated 2048-pt iSTFT + Soft Headroom Limiter (48 kHz)
```

### Key Design Choices
- **Automatic & continuous multi-rate adaptation (`sample_rate="auto"`).** One universal 48 kHz V5 checkpoint adapts natively to **any** sampling rate in `16–48 kHz` (`22k`, `24k`, `32k`, `40k`, `44.1k`, `48k`, etc.). Selecting `auto` measures the dataset's true voice bandwidth (ignoring container headers and ultrasonic noise floors) and snaps to an exact integer-hop rate.
- **Strict causal 2D normalization.** V5 replaces utterance-wide 2D `GroupNorm` with per-frame frequency-only causal normalization (`spec_2d_causal_norm=True`), guaranteeing exact bounded lookahead (`20 ms` + `5 ms` = `25 ms` decoder context) with zero future leakage during live `80 ms` streaming (`9.9 / 14.4 ms` p50/p95).
- **Quiet pauses.** Energy gating with `use_spec_res=False` delivers exact digital silence (`-240.0 dBFS`) on both pure silence and inter-phrase pauses.
- **Single-speaker fine-tuning (`V5`).** Unanchors the `Spec2D` spectral decoder and 100 Hz backbone with light SpIn v2 projection adaptation, training-only domain-invariant augmentations (`±12 st` prosody F0 jitter, harmonic-stripe masking, 12–40 dB HF cue dropout, feature perturbation), and active-RMS control calibration. Fine-tuning converges in ~75–100 epochs (`~10–13 min` on an RTX 3060 Ti). Recommended FAISS retrieval: `index_rate=0.30` (preserves cross-lingual clarity while strengthening speaker timbre).
- **Drop-in Applio compatibility**: works with SpIn v2 (default for V5), RMVPE / FCPE / SwiftF0 pitch extractors, FAISS `.index` retrieval, WebUI Inference, and live Realtime `VoiceChanger`.

---

## Pretrained Model Info (`HSVC-Base-48k V5`)

| Property | Value |
|---|---|
| **Architecture / Version** | `hsvc` (`V5`, `48000_v5`, 330k steps from scratch), `48000 Hz` universal base (`16k–48k Hz` / `auto`), **SpIn v2** (768-d), **Causal `Spec2D`** + `soft_headroom_limit` (`±0.85` linear knee), `use_spec_res=False` |
| **Parameters** | Generator `21.80M` (`83.24 MiB` FP32 / `41.66 MiB` FP16, `768` speaker slots) · Discriminator `5.06M` 12-head `MultiDomainSANDiscriminator` (`19.42 MiB`) · One-Shot Reference Encoder `2.64M` (`10.10 MiB` FP32 / `5.06 MiB` FP16) · Native TTS `HSTTS-Base-48k_v5_31M` `30.64M` (`116.95 MiB` FP32 / `58.52 MiB` FP16) |
| **Pretraining Corpus** | [`IAHispano/hsvc-48k-flac-756h`](https://huggingface.co/datasets/IAHispano/hsvc-48k-flac-756h) — `755.97 hours` (`729.80h` train / `566,463` clips) across `597` speakers & singers in `15` languages (`22` held-out source speaker IDs), preprocessed with `45 Hz` HPF, active-RMS calibration, SpIn v2 features, and hybrid (`RMVPE + SwiftF0`) pitch |
| **Training Objective** | `12`-head SAN (`5` MPD + `3` compressed MRD + `3` HF Phase + `1` Hilbert Envelope) + `HarmonicPeakValleyLoss` + cross-speaker `swap_contrast_loss` + `SubbandEnvelopeLoss` + `45 Hz` HPF + decoupled ContentVec phonetic anchor (`10.0 / 0.88`) |
| **Expected Local Path** | `models/pretraineds/hsvc/HSVC-Base-48k_v5_21M.pth`, `_d.pth`, `_ref_encoder.pth`, & `HSTTS-Base-48k_v5_31M.pth` |
| **HuggingFace Release** | [`IAHispano/HSVC-Base-48k_v5_21M`](https://huggingface.co/IAHispano/HSVC-Base-48k_v5_21M) & [`IAHispano/HSTTS-Base-48k_v5_31M`](https://huggingface.co/IAHispano/HSTTS-Base-48k_v5_31M) (mirrored in `https://huggingface.co/IAHispano/Applio/resolve/main/Resources/hsvc/`, override via `APPLIO_HSVC_PRETRAIN_URL`) |

### Checksums (`HSVC-Base-48k_v5_21M` & `HSTTS-Base-48k_v5_31M`, default)
- `HSVC-Base-48k_v5_21M.pth` (FP32, 83.24 MiB): `aa37d08b03a6e0ee31852fcae65314fe490428192ed435674ee5dceae5be3763`
- `HSVC-Base-48k_v5_21M_fp16.pth` (FP16, 41.66 MiB): `52835da0d3c95834ec86808d35d31680c5dd930c1915c9ad74bc6efb9efca5eb`
- `HSVC-Base-48k_v5_21M_d.pth` (12-head SAN Disc, 19.42 MiB): `c463d0f088550739a5851e3f36e841d3004d5f1d2e17d99daa5f0a7fc17c58ce`
- `HSVC-Base-48k_v5_21M_ref_encoder.pth` (One-Shot RefEnc FP32, 10.10 MiB): `c53e15efa0726497f5c20a0d91e5bf066ef48d6c67976c4159ace5df518aa784`
- `HSVC-Base-48k_v5_21M_ref_encoder_fp16.pth` (One-Shot RefEnc FP16, 5.06 MiB): `7be85ce8508065d1a5ac97ec5c90782688c7e671e813801626a8e6625c456091`
- `HSTTS-Base-48k_v5_31M.pth` (9-lang IPA TTS FP32, 116.95 MiB): `8729537ebe118d9dc54bd09c43e40bb302cad5bf8deecce8b861e1076b9e9466`
- `HSTTS-Base-48k_v5_31M_fp16.pth` (9-lang IPA TTS FP16, 58.52 MiB): `39a697d28f22b53ef5832c6c9e35c09f1cd4dce9973a7dd45c5b71d21245f289`

> **HSVC V5 vs 14 External Paradigms (`vc-benchmark` Suite 1 & 2, 4,768 evals):** Ranks **#1** (`67.8 ± 1.8` Multi-Spk / `67.6 ± 1.8` One-Shot, `14–0` Holm–Bonferroni across 16 systems) with `79.1× RT` offline, `9.9 / 14.4 ms` live `80 ms` streaming, `-240.0 dBFS` silence & pause floor, `1.23 dB` LUFS SD, and `0.918–0.922` Pitch F1 at `+12 st` octave-up transposition (`4.1–4.2%` octave error vs `17.0–50.5%` in external SVC systems).

> **HSVC V5 vs RVC v2 (matched `p225` evaluation across 804 unseen utterances):** Trained on identical 213 VCTK `p225` clips (`723.87 s`), **HSVC V5 (100 epochs, `index_rate=0.0/0.30`)** outperforms 200-epoch RVC v2 (`index_rate=0.75`) in English WER (`7.27–7.56%` vs `9.70%`), Spanish 16 kHz WER (`13.84–15.40%` vs `21.22%`), Singing Pitch F1 (`0.953` vs `0.908`), silence floor (`−240.0` vs `−52.8 dBFS`), and 200 Hz comb (`−1.79` vs `5.34 dB`), while matching target speaker similarity at `ir=0.75` (`0.903` EN / `0.829` Singing WavLM-SV).

### Quick Usage (All 4 HSVC V5 Modes)
- **1A. VC Trained (WebUI & CLI):** Select `Architecture → HSVC` in the Train tab (`Sampling Rate = auto` detects true dataset voice bandwidth automatically).
  ```bash
  python core.py train --model-name my_voice --architecture HSVC --sample-rate auto --total-epoch 100 --save-every-epoch 20 --batch-size 6
  ```
- **1B. VC One-Shot / Vocal-Color (WebUI & CLI):** Choose `Voice Mode → HSVC V5 One-Shot` in Inference and upload a 3–10 s reference clip (optionally select a fine-tuned HSVC model for within-singer vocal-color switching).
  ```bash
  python core.py infer --input-path in.wav --output-path out.wav --hsvc-ref-audio ref_5s.wav
  ```
- **2A. TTS Trained / Built-in / Native VC Reuse (WebUI & CLI):** Choose `Speech Engine → Native HSVC` in the TTS tab (`Default Voices` or `Custom Model (Trained)` to speak directly in any fine-tuned HSVC V5 voice).
  ```bash
  python core.py tts --tts-mode hsvc-native --hstts-voice-source custom --pth-path logs/my_voice/my_voice.pth --hstts-language es --tts-text "Hola desde HSVC V5." --output-tts-path out.wav
  ```
- **2B. TTS One-Shot Zero-Shot (WebUI & CLI):** Choose `Speech Engine → Native HSVC` → `One-Shot (Reference Audio)` and upload a 3–10 s voice clip.
  ```bash
  python core.py tts --tts-mode hsvc-native --hstts-voice-source oneshot --hstts-ref-audio ref_5s.wav --hstts-language es --tts-text "Hola con clonación de voz en un solo clip." --output-tts-path out_oneshot.wav
  ```
- **Inference & Realtime:** Select any `.pth` model (HSVC at 16k–48k or classic RVC v2); Applio automatically detects the architecture, target sample rate, and checkpoint embedder (`spin-v2` for V5).

### Offline pitch, articulation and output level

Applio's default **auto** pitch setting starts with RMVPE. On HSVC checkpoints, it checks missing notes against SwiftF0, the input waveform and neighboring pitch estimates before applying pitch shifts or autotune. It also checks whether RMVPE tracked a subharmonic of a note at or above 950 Hz. This works with existing checkpoints and indexes. RVC keeps its usual RMVPE path.

Auto uses the local `models/predictors/swift.onnx` or the HSVC predictor cache. If SwiftF0 is unavailable, Applio logs a warning and continues with RMVPE. Enabling the manual RMVPE high-register corrector takes precedence over the second pass. Select **rmvpe** or pass `--f0-method rmvpe` to reproduce the original extraction path.

**Preserve consonant detail in HSVC** is on by default. Following an audible unvoiced sound, a stable pitch estimate can strengthen the opening cycles of a vowel without extending the note. The converter also compares short changes in energy across broad frequency bands to preserve consonant releases and brief closures. It reconstructs the output from the converted voice's spectrum and phase. The input waveform is never mixed into the result. Formant shifting bypasses this processing because it uses a different input path.

With this option on, an IVF voice index set to search just one cell will search up to eight cells per query. This can improve matches for short sounds at a small cost in conversion time. Other probe counts and the index file on disk stay unchanged.

In **Output Settings**, Applio can raise quiet HSVC files toward −16 LUFS. This is enabled by default and independent of pitch selection. It applies one gain to the whole file, capped at 6 dB and limited by the headroom below a −1 dB peak estimated at 4× the output rate. A loud transient can keep the result below the loudness target. Disable this option when you need the original levels for mixing.

Use `--no-hsvc-clarity` to disable the articulation pass independently. To use the original pitch extraction, articulation and level settings together, pass `--f0-method rmvpe --no-hsvc-clarity --no-hsvc-auto-gain`. These controls apply to Applio file conversion, including batches and converted TTS audio. Live inference, training labels and the standalone `hsvc` CLI keep their existing behavior. For aligned comparisons, see the [continuity benchmark](../../../tests/benchmark/README.md#checking-voicing-gaps).

---

## Pretraining HSVC on Custom Datasets

### Option A — Directly from Applio's Gradio WebUI (Just Like RVC!)
1. Put your single-speaker or multi-speaker dataset (`0/`, `1/`, `2/`, ...) through the standard **Preprocess** and **Extract** steps in the Train tab.
2. Select **`Architecture → HSVC`** and **uncheck `Pretrained`** (or leave the Custom Pretrained generator path empty).
3. Click **Train**:
   - Multi-speaker datasets automatically enable **Utterance GRL (`0.25`) + SpecAugment Speaker Critic + Cross-Speaker Swap + Hinged Frozen ContentVec Phonetic Anchor (`6.0 * ReLU(0.84 - cos)`)**.
   - Both Generator (`<model_name>.pth`) and Discriminator (`<model_name>_d.pth`) are exported automatically so you can drop them into `models/pretraineds/custom/` and use them immediately as Custom Pretraineds!

### Option B — Large-Scale Multi-Corpus CLI Pretraining (100h–1000h+)
You can pretrain a new HSVC base model from scratch (or continue/warm-start from an existing HSVC checkpoint) on any multi-speaker, multilingual, speech, or singing dataset in two steps:

### 1. Organize Audio & Extract Compact Features
Arrange your audio as either `<dataset_dir>/<speaker>/*.flac` or `<dataset_dir>/<domain>/<speaker>/*.flac` (domains starting with `singing` are automatically balanced in the singing pool, and language tags like `speech_es` or `singing_ja` are inferred automatically):

```bash
hsvc prepare \
  --dataset-dir /path/to/my_corpus \
  --manifest logs/my_pretrain/manifest.json \
  --feat-dir logs/my_pretrain/features \
  --holdout-speakers spk_eval_1,spk_eval_2
```

*(Already have a `manifest.json`, e.g., from `blaise-tk/hsvc-48k-flac-756h`? Omit `--dataset-dir` and pass `--manifest` directly.)*

### 2. Run Multi-Speaker Base Pretraining
```bash
hsvc pretrain \
  --manifest logs/my_pretrain/manifest.json \
  --feat-dir logs/my_pretrain/features \
  --out-dir logs/my_pretrain/checkpoints \
  --export-prefix hsvc_base_48k_custom \
  --steps 150000 \
  --sampling-alpha 0.5 \
  --singing-ratio 0.25 \
  --content-anchor-weight 6.0 \
  --content-anchor-hinge 0.84 \
  --grl-lambda 0.25
```

- Pass `--init-from models/pretraineds/hsvc/hsvc_base_48k.pth --init-disc models/pretraineds/hsvc/hsvc_base_48k_d.pth` to warm-start from an existing pretrained base (speaker tables expand & re-initialize automatically).
- Pass `--resume` to resume cleanly from `<out-dir>/latest_ckpt.pt`.
- Exports `<export-prefix>.pth` (FP32), `<export-prefix>_fp16.pth` (FP16), and `<export-prefix>_d.pth` (Discriminator) at every `--save-every` milestone.
