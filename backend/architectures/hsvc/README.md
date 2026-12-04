# HSVC — Harmonic-Spectral Voice Conversion (48 kHz)

**HSVC** (*Harmonic-Spectral Voice Conversion*) is Applio's native 48 kHz voice conversion architecture designed as a modern, real-time-capable counterpart to classic RVC v2 (both architectures remain available side-by-side in training, and inference/realtime auto-detect checkpoints automatically).

The [HSVC technical report](https://github.com/IAHispano/HSVC/blob/fee23fd234264a6283d371f76222a47ae1184366/paper/HSVC_Technical_Report.pdf) documents the architecture, benchmark protocols, cross-version trade-offs (`v1`/`v2`/`v3`), and limitations.

---

## Installation and development

Applio installs the [standalone HSVC engine](https://github.com/IAHispano/HSVC) from a pinned GitHub source archive in [`requirements-engine.txt`](../../../requirements-engine.txt). To update an existing checkout, run the engine installer from the Applio directory.

```bash
python -m pip install -r requirements-engine.txt
```

The standalone repository owns the generator, feature streamer, losses, training, and packaged configs. Applio owns its UI, offline and live audio integration, and experiment orchestration. The former Applio commands for HSVC inference, training, pretraining, dataset preparation, and checkpoint conversion forward to the package. Develop engine changes in HSVC, then update the archive revision in Applio after validation. For a local engine checkout, install that checkout in the Applio environment with `python -m pip install -e /path/to/HSVC`.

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

### Key Design Choices
- **Multi-rate checkpoint adaptation.** One 48 kHz checkpoint supports synthesis at 24, 32, 40, 44.1, and 48 kHz. The FFT grid and frame timing are approximate after rounding, and fidelity varies with the source.
- **Quiet pauses.** The released checkpoint uses energy gating and disables additive STFT residuals. The offline benchmark reports a floor of -240 dBFS when RMS falls below its measurement threshold.
- **Streaming context.** The 2D normalization uses statistics from the whole synthesis window. Feature streaming and Applio's live VoiceChanger callback use separate paths.
- **Single-speaker fine-tuning.** The content bottleneck is frozen while the timbre bank and backbone adapt. The report's three-track RVC comparison used the earlier 100k-step HSVC checkpoint.
- **Drop-in Applio compatibility**: works with Applio's existing ContentVec embedder, RMVPE / FCPE / SwiftF0 pitch extractors, FAISS `.index` retrieval, WebUI Inference, and live Realtime `VoiceChanger`.

---

## Pretrained Model Info (`HSVC-Base-48k v3`)

| Property | Value |
|---|---|
| **Architecture / Version** | `hsvc` (`v3`, `v3.1-5k` polish), `48000 Hz` base (`24k / 32k / 40k / 44.1k / 48k`), ContentVec (768-d), `use_spec_res=False` |
| **Parameters** | Generator `21.33M` (`18.46M` core + `661`-slot timbre bank · `81.5 MB` FP32 / `40.8 MB` FP16) · Discriminator `10.99M` (`42.0 MB`) |
| **Pretraining Corpus** | [`blaise-tk/hsvc-48k-flac-756h`](https://huggingface.co/datasets/blaise-tk/hsvc-48k-flac-756h) — `755.97 hours` (`729.80h` train / `566,463` clips) across `597` speakers & singers in `15` languages (`22` held-out source speaker IDs), preprocessed with `45 Hz` HPF, active-RMS calibration, and hybrid (`RMVPE + SwiftF0`) pitch |
| **Training Schedule** | `355,000 steps` (`250k` Stage-1 + `100k` Stage-2 swap-hardened discriminator/4–8 kHz/F0-fundamental fixes + `5k` `v3.1` polish with `content_anchor_weight=14.0`, `hinge=0.89`, `[-12, +4] dB` gain aug, quiet clips restored, `sub_f0=0.5`) |
| **Expected Local Path** | `models/pretraineds/hsvc/hsvc_base_48k.pth` & `hsvc_base_48k_d.pth` |
| **HuggingFace Release / Dev** | [`IAHispano/HSVC-Base-48k_v3_21M`](https://huggingface.co/IAHispano/HSVC-Base-48k_v3_21M) (default in `https://huggingface.co/IAHispano/Applio/resolve/main/Resources/hsvc/`, override via `APPLIO_HSVC_PRETRAIN_URL`; legacy `v2` preserved in [`IAHispano/HSVC-Base-48k_v2_21M`](https://huggingface.co/IAHispano/HSVC-Base-48k_v2_21M)) |

### Checksums (`HSVC-Base-48k_v3_21M`, default)
- `HSVC-Base-48k_v3_21M.pth` (`hsvc_base_48k.pth`, FP32, 81.5 MB): `e1830f95e40791cf08e41da503dbdd99c6b5a232024f6c473f0cfa370c857327`
- `HSVC-Base-48k_v3_21M_fp16.pth` (`hsvc_base_48k_fp16.pth`, FP16, 40.8 MB): `a913e645fa1ce7f146cdbca5eca4dc35464bdc2e6de1cb8368de53e40dc0e0c7`
- `HSVC-Base-48k_v3_21M_d.pth` (`hsvc_base_48k_d.pth`, Disc, 42.0 MB): `85ab8d911fe2068c89b344242fc970687dd6b77dd562ffb87a0afdd2780067e6`

<details>
<summary>Legacy v2 Checksums (<code>HSVC-Base-48k_v2_21M</code>, step 156k)</summary>

- `HSVC-Base-48k_v2_21M.pth` (FP32, 81.5 MB): `8d3cbf8ea14377e404ccd84c0c7a470686371d5e223f86a1aed52dd77e3d467c`
- `HSVC-Base-48k_v2_21M_fp16.pth` (FP16, 40.8 MB): `48943469f97206ea8cf72cba1ed48f228cd58f3a4aa3cb6459e31f5589bd20a1`
- `HSVC-Base-48k_v2_21M_d.pth` (Disc, 42.0 MB): `834deec81f2d7d28e5e800c43ce8f5602bd6291774d607c7b83c80758c2f132d`

</details>

> **v3 vs v2 trade-off:** Across the 810-conversion benchmark ([`BENCHMARK_V3_1.md`](../../../tests/benchmark/BENCHMARK_V3_1.md)), `v3` statistically ties `v2` overall (`70.0` vs `70.2`, Wilcoxon Holm-Bonferroni) while improving Pitch F1 (`0.797` vs `0.780`, `-1.7c`), speaker shift (`+0.076` vs `+0.066`), 200 Hz sweep comb (`0.41` vs `1.41 dB`), `unseen_uk` (`+2.4`), `unseen_spanish` (`+1.8`), `mic_bandlimit` (`+1.2`), and clean 30-epoch single-speaker fine-tuning (`p225`: `74.84` vs `74.07`, `1` vs `5` HF clicks). Legacy `v2` remains available for heavily noisy un-denoised microphones or whispered inputs.

### Quick Usage
- **WebUI Train:** Select `Architecture → HSVC` in the Train tab and pick any target sampling rate (`32000`, `40000`, `44100`, or `48000 Hz`). The single `hsvc_base_48k.pth` pretrained automatically adapts to your chosen rate.
- **CLI Train:**
  ```bash
  python core.py train --model-name my_voice --architecture HSVC --sample-rate 40000 --total-epoch 50 --save-every-epoch 10 --batch-size 6
  ```
- **Zero-Shot Multi-SR Inference CLI:**
  ```bash
  hsvc infer --model models/pretraineds/hsvc/hsvc_base_48k.pth --input in.wav --output out_32k.wav --speaker exp_ex01 --target-sr 32000
  ```
- **Convert Checkpoint to Another Sample Rate / FP16:**
  ```bash
  hsvc convert-sr --input models/pretraineds/hsvc/hsvc_base_48k.pth --out-dir ./converted --rates 32000 40000 44100 48000 --fp16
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
