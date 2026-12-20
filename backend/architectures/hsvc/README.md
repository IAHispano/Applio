# HSVC — Harmonic-Spectral Voice Conversion (48 kHz)

**HSVC** (*Harmonic-Spectral Voice Conversion*) is Applio's native 48 kHz voice conversion architecture designed as a modern, real-time-capable counterpart to classic RVC v2 (both architectures remain available side-by-side in training, and inference/realtime auto-detect checkpoints automatically).

The [HSVC technical report](https://github.com/IAHispano/HSVC/blob/main/paper/HSVC_Technical_Report.pdf) documents the architecture, benchmark protocols, cross-version trade-offs (`v1`/`v2`/`v3`/`v4`/`v4.1`/`v4.1.1`), matched single-speaker RVC v2 comparison, and limitations.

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
- **Single-speaker fine-tuning (`v4.1.1`).** Unanchors the `Spec2D` spectral decoder and 100 Hz backbone with light ContentVec projection adaptation, training-only domain-invariant augmentations (`±12 st` prosody F0 jitter, harmonic-stripe masking, 12–40 dB HF cue dropout for 16 kHz bandwidth extension, ContentVec perturbation), and active-RMS control calibration. Fine-tuning converges in ~75–100 epochs (`~10–13 min` on an RTX 3060 Ti).
- **Drop-in Applio compatibility**: works with Applio's existing ContentVec embedder, RMVPE / FCPE / SwiftF0 pitch extractors, FAISS `.index` retrieval, WebUI Inference, and live Realtime `VoiceChanger`.

---

## Pretrained Model Info (`HSVC-Base-48k v4.1`)

| Property | Value |
|---|---|
| **Architecture / Version** | `hsvc` (`v4.1`, `48000_v4_spec`, 15k peak), `48000 Hz` base (`16k–48k Hz`), ContentVec (768-d), `Spec2D` + `soft_headroom_limit` (`±0.85` linear knee), `use_spec_res=False` |
| **Parameters** | Generator `21.80M` (`83.2 MiB` FP32 / `41.7 MiB` FP16, `768` speaker slots) · Discriminator `5.06M` 12-head `MultiDomainSANDiscriminator` (`19.4 MiB`, `54%` smaller than v3) |
| **Pretraining Corpus** | [`IAHispano/hsvc-48k-flac-756h`](https://huggingface.co/datasets/IAHispano/hsvc-48k-flac-756h) — `755.97 hours` (`729.80h` train / `566,463` clips) across `597` speakers & singers in `15` languages (`22` held-out source speaker IDs), preprocessed with `45 Hz` HPF, active-RMS calibration, and hybrid (`RMVPE + SwiftF0`) pitch |
| **Training Objective** | `12`-head SAN (`5` MPD + `3` compressed MRD + `3` HF Phase + `1` Hilbert Envelope) + `HarmonicPeakValleyLoss` + cross-speaker `swap_contrast_loss` + `SubbandEnvelopeLoss` + `45 Hz` HPF + hinged ContentVec anchor (`12.0 / 0.88`) |
| **Expected Local Path** | `models/pretraineds/hsvc/HSVC-Base-48k_v4.1_21M.pth` & `HSVC-Base-48k_v4.1_21M_d.pth` |
| **HuggingFace Release / Dev** | [`IAHispano/HSVC-Base-48k_v4.1_21M`](https://huggingface.co/IAHispano/HSVC-Base-48k_v4.1_21M) (default in `https://huggingface.co/IAHispano/Applio/resolve/main/Resources/hsvc/`, override via `APPLIO_HSVC_PRETRAIN_URL`; legacy `v3` & `v2` preserved in [`IAHispano/HSVC-Base-48k_v3_21M`](https://huggingface.co/IAHispano/HSVC-Base-48k_v3_21M) and [`IAHispano/HSVC-Base-48k_v2_21M`](https://huggingface.co/IAHispano/HSVC-Base-48k_v2_21M)) |

### Checksums (`HSVC-Base-48k_v4.1_21M`, default)
- `HSVC-Base-48k_v4.1_21M.pth` (FP32, 83.2 MiB): `55c4b44d165310a2530fea68bc18a07c6c7cb82db2f709afb9a12405b0c3cc94`
- `HSVC-Base-48k_v4.1_21M_fp16.pth` (FP16, 41.7 MiB): `acc437c8e4cb065f546d1428e0174ab270f2122f28c4239ce188ce503b81c9ce`
- `HSVC-Base-48k_v4.1_21M_d.pth` (12-head SAN Disc, 19.4 MiB): `ce702d965d3885d99aa2acfe27c0d5ae7261af18ee792b69f7367d360fe559d1`

<details>
<summary>Legacy v3 &amp; v2 Checksums (<code>HSVC-Base-48k_v3_21M</code> / <code>v2_21M</code>)</summary>

- `HSVC-Base-48k_v3_21M.pth` (FP32, 81.5 MiB): `e1830f95e40791cf08e41da503dbdd99c6b5a232024f6c473f0cfa370c857327`
- `HSVC-Base-48k_v3_21M_fp16.pth` (FP16, 40.8 MiB): `a913e645fa1ce7f146cdbca5eca4dc35464bdc2e6de1cb8368de53e40dc0e0c7`
- `HSVC-Base-48k_v3_21M_d.pth` (Disc, 42.0 MiB): `85ab8d911fe2068c89b344242fc970687dd6b77dd562ffb87a0afdd2780067e6`
- `HSVC-Base-48k_v2_21M.pth` (FP32, 81.5 MiB): `8d3cbf8ea14377e404ccd84c0c7a470686371d5e223f86a1aed52dd77e3d467c`
- `HSVC-Base-48k_v2_21M_fp16.pth` (FP16, 40.8 MiB): `48943469f97206ea8cf72cba1ed48f228cd58f3a4aa3cb6459e31f5589bd20a1`
- `HSVC-Base-48k_v2_21M_d.pth` (Disc, 42.0 MiB): `834deec81f2d7d28e5e800c43ce8f5602bd6291774d607c7b83c80758c2f132d`

</details>

> **v4.1 vs v3/v4:** Across the 23-configuration / 18,630-evaluation `vc-benchmark` suite, `v4.1 (15k)` achieves **`69.9 ± 1.0` VC Score (`15–1` wins–losses)**, statistically beating `v3 (350k)` (`69.5`) and outperforming `v4` (`LinearFIRVocoder`, `66.7–67.3`) by `+2.6 to +3.2` points, while delivering `+5.1 dB` richer 8–20 kHz harmonic extension (`-19.9 / -18.3 dB`), `81.7× RT` offline, `10.2 ms` 80 ms streaming, `1,631 MB` offline / `979 MB` streaming VRAM, and stronger 30-epoch single-speaker fine-tuning on `p225` high-pitch singing (`+2.1` to `+2.6` VC Score, `+0.028` to `+0.072` WavLM-SV Target vs. 100-epoch `v3`).

> **v4.1.1 vs RVC v2 (matched `p225` evaluation across 804 unseen utterances):** Trained on identical 213 VCTK `p225` clips (`723.87 s`), identical `PairedBatches` (`seed=42`), and shared ContentVec/RMVPE/FAISS index (`index_rate=0.75`, `pitch=0`), **HSVC v4.1.1 (100 epochs, 13 min on RTX 3060 Ti)** outperforms 200-epoch RVC v2 (44 min) in English WER (`9.16%` vs `9.70%`), Spanish 16 kHz WER (`17.85%` vs `21.22%`, `p < 1e-4`), Pitch F1 across all cohorts (`0.838/0.835/0.943` vs `0.779/0.817/0.908`), singing loudness stability (`±1.0` vs `±1.3 dB` LUFS), offline speed (`81.8×` vs `10.3× RT`), native 80 ms real-time streaming (`10.1 ms` vs N/A), silence floor (`−240.0` vs `−52.8 dBFS`), and 200 Hz comb (`2.88` vs `5.34 dB`), while reaching `0.941` WavLM / `0.753` WeSpeaker on same-gender female English (`0.946 / 0.787` RVC).

### Quick Usage
- **WebUI Train:** Select `Architecture → HSVC` in the Train tab and pick any target sampling rate (`32000`, `40000`, `44100`, or `48000 Hz`). The single `HSVC-Base-48k_v4.1_21M.pth` pretrained automatically adapts to your chosen rate.
- **CLI Train:**
  ```bash
  python core.py train --model-name my_voice --architecture HSVC --sample-rate 48000 --total-epoch 100 --save-every-epoch 20 --batch-size 6
  ```
- **Zero-Shot Multi-SR Inference CLI:**
  ```bash
  hsvc infer --model models/pretraineds/hsvc/HSVC-Base-48k_v4.1_21M.pth --input in.wav --output out_32k.wav --speaker exp_ex01 --target-sr 32000
  ```
- **Convert Checkpoint to Another Sample Rate / FP16:**
  ```bash
  hsvc convert-sr --input models/pretraineds/hsvc/HSVC-Base-48k_v4.1_21M.pth --out-dir ./converted --rates 32000 40000 44100 48000 --fp16
  ```
- **Inference & Realtime:** Select any `.pth` model (HSVC at 32k/40k/44.1k/48k or classic RVC v2); Applio automatically detects the architecture and target sample rate.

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
