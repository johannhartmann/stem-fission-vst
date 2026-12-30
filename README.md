# stem-fission-vst (MIT)

Cross-platform **C++20** core and audio plugin workspace for single-stem source separation and dereverb powered by [`stem-fission`](https://github.com/johannhartmann/stem-fission) ONNX/CoreML model packs hosted on Hugging Face Hub: [`johannhartmann/stem-fission-onnx`](https://huggingface.co/johannhartmann/stem-fission-onnx).

Plugin format & architecture concept (Tier 1 + Tier 1b): **[`CONCEPT.md`](CONCEPT.md)** (and upstream model concept: [`stem-fission/CONCEPT.md`](https://github.com/johannhartmann/stem-fission/blob/perf/triton-fp8/CONCEPT.md)).

## Plugin Formats (Tier 1 + Tier 1b)
- **Tier 1 (via `CLAP` + [`free-audio/clap-wrapper`](https://github.com/free-audio/clap-wrapper), MIT):**
  - **`CLAP`** (primary)
  - **`VST3`** (Steinberg VST3 SDK ≥ 3.8.0 is MIT)
  - **`AUv2`** (macOS / Logic Pro)
- **Tier 1b (offline / clip-mode — eliminates 14 s live PDC!):**
  - **`ARA2`** (Celemony Audio Random Access clip rendering)
  - **Standalone CLI / App** (`stem_fission_standalone`, zero-dependency WAV I/O)

## What Is Included Now (Phase 2 Core + Standalone Foundation)
- **Zero-dependency C++20 static library (`stem_fission_core`)**:
  - `include/stem_fission_core/backend.hpp` — `IModelBackend` + atomic `ISessionTransaction` interface (device-resident encoder cache, zero cross-instance feature leaking).
  - `include/stem_fission_core/dsp.hpp` / `src/dsp.cpp` — bit-accurate parity with `stem-fission`'s PyTorch DSP (`106.87–138.26 dB` SNR vs. `dsp_gold/`):
    - `SincResampler` (`sinc_interp_hann` `44.1 → 24 kHz` & `sinc_interp_kaiser` `48 / 96 ↔ 44.1 kHz`)
    - Slaney `LogMelSpectrogram` (`N_FFT=1024, HOP=240, N_MELS=128`)
    - `SeparatorStft` / `iSTFT` (`N_FFT=2048, HOP=441, center=True`) + `applyComplexMask`
    - `makeFadeWindow`, `downmixStereo`, lock-free `SpscRingBuffer`, PDC-matched `DryDelayLine`
  - `include/stem_fission_core/processor.hpp` / `src/processor.cpp` — shared **`ChunkedSeparatorEngine`** backing live RT (`CLAP`/`VST3`/`AUv2`) and offline clip modes (`ARA2`, `isNonRealtime()`, Standalone).
  - `include/stem_fission_core/wav_io.hpp` / `src/wav_io.cpp` — zero-dependency RIFF/WAVE reader/writer (`16-bit PCM`, `24-bit PCM`, `32-bit float`, mono/stereo).
  - `include/stem_fission_core/manifest.hpp` / `src/manifest.cpp` — `manifest.json` (schema v1) parser, validator, and SHA-256 verification.
  - `include/stem_fission_core/sha256.hpp` / `src/sha256.cpp` — standalone FIPS 180-4 SHA-256.
- **Tier 1b Standalone CLI (`apps/stem_fission_cli.cpp`)** — `stem_fission_standalone` executable (supports `--identity-self-test` until `OrtBackend`/`CoreMLBackend` are linked on Windows/macOS).
- **CMake Plugin Matrix (`cmake/plugin_targets.cmake`)** — explicit options for `STEM_FISSION_ENABLE_{CLAP,VST3,AUV2,ARA2}`.
- **Verification suite (`tests/test_core.cpp`)** — SHA-256, manifest v1, DSP gold parity, `ChunkedSeparatorEngine` (single/multi-chunk/short/iterative/48 kHz/mono/cancel), and `wav_io` round-trips.

## Build & Test
```bash
cmake -B build -G Ninja -DSTEM_FISSION_GOLD_DIR=/path/to/dsp_gold
cmake --build build
ctest --test-dir build --output-on-failure
```

## License & Upstream Attribution
- This repository: **MIT License** (`LICENSE`).
- Upstream model & weights: [`facebook/stem-fission`](https://huggingface.co/facebook/stem-fission) (`LICENSE`, `LICENSE_PupuM2D` bundled inside each model pack).
- Converted ONNX FP16 packs: [`johannhartmann/stem-fission-onnx`](https://huggingface.co/johannhartmann/stem-fission-onnx).
- "VST" is a trademark of Steinberg Media Technologies GmbH.