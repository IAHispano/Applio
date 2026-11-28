# HSVC — Harmonic-Spectral Voice Conversion (48 kHz)

**HSVC** (*Harmonic-Spectral Voice Conversion*) is Applio's native 48 kHz voice conversion architecture designed as a modern, real-time-capable counterpart to classic RVC v2 (both architectures remain available side-by-side in training, and inference/realtime auto-detect checkpoints automatically).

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
                     100 Hz Bounded-Lookahead ConvNeXt-FiLM Backbone (8 blocks, 20 ms lookahead)
                                                    │
                     200 Hz Sub-Frame ConvNeXt-FiLM Refiner (4 blocks, 5 ms lookahead)
                                                    │
             ┌──────────────────────────────────────┴──────────────────────────────────────┐
             ▼                                                                             ▼
   Bandlimited Alias-Free Source                                             FreqCoord 2D Spectral Refiner
  • Aligned + golden-ratio phase-scattered pulses                           • 128-bin ERB + log/lin freq coords
  • Strictly energy-gated glottal-sync noise                                • 4 × 2D ConvNeXt-GLU FiLM blocks
             │                                                                             │
             └─────────────────────────► 256-Band ERB Minimum-Phase ◄──────────────────────┘
                                          Complex Harmonic & Noise Filtering
                                                    │
                                   Silence-Gated 2048-pt iSTFT (48 kHz)
```

### Core Modules
- [`model.py`](model.py) — `HSVCConfig`, `HSVCGenerator`, checkpoint auto-detection (`is_hsvc_checkpoint`), and FP32/FP16 package export/load.
- [`source.py`](source.py) — `BandlimitedSourceGenerator`: closed-form alias-free raised-cosine-tapered harmonic pulses (`aligned` + 7-class golden-ratio `scattered`) and strictly energy-gated glottal-synchronized noise (`-240 dBFS` pure digital silence floor).
- [`spectral.py`](spectral.py) — ERB/Mel minimum-phase Hilbert cepstral basis (`build_erb_interpolation_matrix`), bounded-lookahead 1D `StreamingConvNeXtFiLMBlock`, 2D `FreqCoordSpectralBlock`, and `NeuralTimbreBank`.
- [`discriminators.py`](discriminators.py) — `DualDomainDiscriminator` (compact MPD + 3-scale Hann-windowed Multi-Resolution STFT discriminators), utterance-level GRL `UtteranceSpeakerAdversary`, and SpecAugment-hardened `HardenedSpectralSpeakerCritic`.
- [`losses.py`](losses.py) — `HSVCLoss`: 4-scale MR-STFT spectral convergence + log-magnitude, HF-weighted log-Mel L1, temporal/frequency Mel deltas, 10 ms RMS loudness matching, and explicit silence-floor suppression.
- [`streaming.py`](streaming.py) — `HSVCStreamer`: bounded-context, phase-continuous overlap-add streaming wrapper.
- [`prepare_pretrain.py`](prepare_pretrain.py) — Manifest builder (`<dir>/<speaker>/*` or `<dir>/<domain>/<speaker>/*`) & resumable sharded int8+scale feature extractor for pretraining HSVC on any custom corpus.
- [`pretrain.py`](pretrain.py) — Full multi-speaker & multilingual HSVC base pretraining pipeline (XLS-R temperature sampling, hinged ContentVec phonetic anchor, cross-speaker swap + GRL, silence augmentation, optional warm-start, FP32/FP16/D export).

### Key Design Choices
- **Single Universal Pretrained Across Sample Rates (`24k / 32k / 40k / 44.1k / 48k`)**: Unlike HiFi-GAN's fixed-stride transposed convolutions, HSVC operates at constant `100 Hz / 200 Hz` frame rates and constant `23.4375 Hz` FFT bin spacing (`n_fft_dec = 2 * round(2048 * sr / 48000 / 2)`), slicing the 48 kHz physical-Hz ERB & minimum-phase filter basis and applying `sqrt(sr / 48000)` source density normalization. One `hsvc_base_48k.pth` adapts zero-shot (within `±0.07 dB` RMS) and fine-tunes natively at **32 kHz, 40 kHz, 44.1 kHz, or 48 kHz** via `model.adapt_sample_rate(target_sr)` — no separate per-sample-rate pretrains required.
- **Zero transposed convolutions & zero unmodulated STFT residuals (`use_spec_res=False`)**: eliminates HiFi-GAN checkerboard aliasing and prevents stationary `200 Hz` (`sr / hop_dec`) STFT comb lines.
- **Strict energy-gated excitation**: silence frames drop cleanly below `-108` to `-120 dBFS` in live realtime streaming without needing aggressive noise gates.
- **Frozen GRL-purified bottleneck on fine-tuning**: keeps cross-speaker disentanglement intact during single-speaker fine-tuning while adapting timbre in ~1.9–2.0× less time and ~1.4 GB less VRAM than RVC v2.
- **Drop-in Applio compatibility**: works with Applio's existing ContentVec embedder, RMVPE / FCPE / SwiftF0 pitch extractors, FAISS `.index` retrieval, WebUI Inference, and live Realtime `VoiceChanger`.

---

## Pretrained Model Info (`HSVC-Base-48k`)

| Property | Value |
|---|---|
| **Architecture / Version** | `hsvc` (`v1`), `48000 Hz`, ContentVec (768-d) |
| **Parameters** | Generator `19.57M` (`78.4 MB` FP32 / `39.2 MB` FP16) · Discriminator `10.99M` (`44.0 MB`) |
| **Pretraining Corpus** | `104.45 hours` (`102,810` clips) across `145` speakers & singers in `9` languages (VCTK, Expresso, VocalSet, GTSinger — strictly holding out unseen eval speakers) |
| **Training Schedule** | `100,000 steps` (`batch_size=12`, ~`267 hours` audio seen), including `90k → 100k` Frozen-ContentVec Phonetic-Anchored Polish (`use_spec_res=False`) |
| **Expected Local Path** | `models/pretraineds/hsvc/hsvc_base_48k.pth` & `hsvc_base_48k_d.pth` |
| **HuggingFace Auto-Download** | `https://huggingface.co/IAHispano/Applio/resolve/main/Resources/hsvc/` (override via `APPLIO_HSVC_PRETRAIN_URL`) |

### Checksums (100k Release)
- `hsvc_base_48k.pth` (FP32, 78.4 MB): `a4f2d05e2fb4acb1cf1f9e58bebbb8f6addb45682339b922e1fe9b885b91e51e`
- `hsvc_base_48k_fp16.pth` (FP16, 39.2 MB): `82c0a85a638610d9711d4301565bb80f66dd57e81dfe9554ca621710dbeb0529`
- `hsvc_base_48k_d.pth` (Disc, 44.0 MB): `5acb06cb9ec33c4354502ec0b65adfbf22610da2b28906794abd99e63e69058b`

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
