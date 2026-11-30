# HSVC — Harmonic-Spectral Voice Conversion (48 kHz)

**HSVC** (*Harmonic-Spectral Voice Conversion*) is Applio's native 48 kHz voice conversion architecture designed as a modern, real-time-capable counterpart to classic RVC v2 (both architectures remain available side-by-side in training, and inference/realtime auto-detect checkpoints automatically).

The [HSVC technical report](https://github.com/IAHispano/HSVC/blob/0036984d3b88e990b7a522e5427b51afb442d912/paper/HSVC_Technical_Report.pdf) documents the architecture, benchmark protocols, and limitations.

---

## Architecture Overview

Instead of upsampling raw waveforms through transposed convolutions (`ConvTranspose1d`), HSVC operates directly in the **harmonic-spectral STFT domain** at 48 kHz (`hop = 240` samples = `5 ms`, `n_fft = 2048`, `win = 960` Hann window):

```text
ContentVec (50 Hz -> 100 Hz linear) ──► Speaker-Invariant Bottleneck (768 -> 256 -> 384)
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
   Raised-Cosine Harmonic Source                                             FreqCoord 2D Spectral Refiner
  • Aligned + golden-ratio phase-scattered pulses                           • 128-bin ERB + log/lin freq coords
  • Energy-gated glottal-sync noise                                • 4 × 2D ConvNeXt-GLU FiLM blocks
             │                                                                             │
             └─────────────────────────► 256-Band Cepstral Phase Prior ◄──────────────────────┘
                                          Complex Harmonic & Noise Filtering
                                                    │
                                   Silence-Gated 2048-pt iSTFT (48 kHz)
```

### Core Modules
- [`model.py`](model.py) — `HSVCConfig`, `HSVCGenerator`, checkpoint auto-detection (`is_hsvc_checkpoint`), and FP32/FP16 package export/load.
- [`source.py`](source.py) — `BandlimitedSourceGenerator`: closed-form tapered harmonic pulses and energy-gated glottal-synchronized noise.
- [`spectral.py`](spectral.py) — ERB/Mel cepstral phase prior (`build_erb_interpolation_matrix`), bounded-lookahead 1D `StreamingConvNeXtFiLMBlock`, 2D `FreqCoordSpectralBlock`, and `NeuralTimbreBank`.
- [`discriminators.py`](discriminators.py) — `DualDomainDiscriminator` (compact MPD + 3-scale Hann-windowed Multi-Resolution STFT discriminators), utterance-level GRL `UtteranceSpeakerAdversary`, and SpecAugment-hardened `HardenedSpectralSpeakerCritic`.
- [`losses.py`](losses.py) — `HSVCLoss`: 4-scale MR-STFT spectral convergence + log-magnitude, HF-weighted log-Mel L1, temporal/frequency Mel deltas, 10 ms RMS loudness matching, and explicit silence-floor suppression.
- [`streaming.py`](streaming.py) — `HSVCStreamer`: overlap-add synthesis from a supplied feature sequence, with shared oscillator phase and white noise across overlapping windows.
- [`prepare_pretrain.py`](prepare_pretrain.py) — Manifest builder (`<dir>/<speaker>/*` or `<dir>/<domain>/<speaker>/*`) & resumable sharded int8+scale feature extractor for pretraining HSVC on any custom corpus.
- [`pretrain.py`](pretrain.py) — Full multi-speaker & multilingual HSVC base pretraining pipeline (XLS-R temperature sampling, hinged ContentVec phonetic anchor, cross-speaker swap + GRL, silence augmentation, optional warm-start, FP32/FP16/D export).

### Key Design Choices
- **Multi-rate checkpoint adaptation.** One 48 kHz checkpoint supports synthesis at 24, 32, 40, 44.1, and 48 kHz. The FFT grid and frame timing are approximate after rounding, and fidelity varies with the source.
- **Quiet pauses.** The released checkpoint uses energy gating and disables additive STFT residuals. The offline benchmark reports a floor of -240 dBFS when RMS falls below its measurement threshold.
- **Streaming context.** The 2D normalization uses statistics from the whole synthesis window. Feature streaming and Applio's live VoiceChanger callback use separate paths.
- **Single-speaker fine-tuning.** The content bottleneck is frozen while the timbre bank and backbone adapt. The report's three-track RVC comparison used the earlier 100k-step HSVC checkpoint.
- **Drop-in Applio compatibility**: works with Applio's existing ContentVec embedder, RMVPE / FCPE / SwiftF0 pitch extractors, FAISS `.index` retrieval, WebUI Inference, and live Realtime `VoiceChanger`.

---

## Pretrained Model Info (`HSVC-Base-48k v2`)

| Property | Value |
|---|---|
| **Architecture / Version** | `hsvc` (`v2`), `48000 Hz` base (`24k / 32k / 40k / 44.1k / 48k`), ContentVec (768-d), `use_spec_res=False` |
| **Parameters** | Generator `21.33M` (`18.46M` core + `661`-slot timbre bank · `82 MB` FP32 / `41 MB` FP16) · Discriminator `10.99M` (`42 MB`) |
| **Pretraining Corpus** | [`blaise-tk/hsvc-48k-flac-756h`](https://huggingface.co/datasets/blaise-tk/hsvc-48k-flac-756h) — `755.97 hours` (`729.80h` train / `566,485` clips) across `597` speakers & singers in `15` languages (`22` held-out source speaker IDs) |
| **Training Schedule** | `156,000 steps` (`batch_size=12`, XLS-R temperature sampling `α=0.5`, `75%` speech / `25%` singing, hinged ContentVec phonetic anchor `0.84`, `GRL=0.25`, + `6k`-step voiced-masked full-band & unshifted low-F0 polish) |
| **Expected Local Path** | `models/pretraineds/hsvc/hsvc_base_48k.pth` & `hsvc_base_48k_d.pth` |
| **HuggingFace Release / Dev** | `HSVC-Base-48k_v2_21M` (`https://huggingface.co/IAHispano/Applio/resolve/main/Resources/hsvc/`, override via `APPLIO_HSVC_PRETRAIN_URL`) |

### Checksums (`HSVC-Base-48k_v2_21M`, step 156k)
- `HSVC-Base-48k_v2_21M.pth` (`hsvc_base_48k.pth`, FP32, 82 MB): `8d3cbf8ea14377e404ccd84c0c7a470686371d5e223f86a1aed52dd77e3d467c`
- `HSVC-Base-48k_v2_21M_fp16.pth` (`hsvc_base_48k_fp16.pth`, FP16, 41 MB): `48943469f97206ea8cf72cba1ed48f228cd58f3a4aa3cb6459e31f5589bd20a1`
- `HSVC-Base-48k_v2_21M_d.pth` (`hsvc_base_48k_d.pth`, Disc, 42 MB): `834deec81f2d7d28e5e800c43ce8f5602bd6291774d607c7b83c80758c2f132d`

### Quick Usage
- **WebUI Train:** Select `Architecture → HSVC` in the Train tab and pick any target sampling rate (`32000`, `40000`, `44100`, or `48000 Hz`). The single `hsvc_base_48k.pth` pretrained automatically adapts to your chosen rate.
- **CLI Train:**
  ```bash
  python core.py train --model-name my_voice --architecture HSVC --sample-rate 40000 --total-epoch 50 --save-every-epoch 10 --batch-size 6
  ```
- **Zero-Shot Multi-SR Inference CLI:**
  ```bash
  python -m backend.architectures.hsvc.pipeline --model models/pretraineds/hsvc/hsvc_base_48k.pth --input in.wav --output out_32k.wav --speaker exp_ex01 --target-sr 32000
  ```
- **Convert Checkpoint to Another Sample Rate / FP16:**
  ```bash
  python -m backend.lib.tools.hsvc_convert_sr --input models/pretraineds/hsvc/hsvc_base_48k.pth --out-dir ./converted --rates 32000 40000 44100 48000 --fp16
  ```
- **Inference & Realtime:** Select any `.pth` model (HSVC at 32k/40k/44.1k/48k or classic RVC v2); Applio automatically detects the architecture and target sample rate.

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
python -m backend.architectures.hsvc.prepare_pretrain \
  --dataset-dir /path/to/my_corpus \
  --manifest logs/my_pretrain/manifest.json \
  --feat-dir logs/my_pretrain/features \
  --holdout-speakers spk_eval_1,spk_eval_2
```

*(Already have a `manifest.json`, e.g., from `blaise-tk/hsvc-48k-flac-756h`? Omit `--dataset-dir` and pass `--manifest` directly.)*

### 2. Run Multi-Speaker Base Pretraining
```bash
python -m backend.architectures.hsvc.pretrain \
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
