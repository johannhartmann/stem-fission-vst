# stem-fission-vst (MIT)

Cross-platform **C++20** core and audio plugin workspace for single-stem source separation and dereverb powered by [`stem-fission`](https://github.com/johannhartmann/stem-fission) ONNX/CoreML model packs hosted on Hugging Face Hub: [`johannhartmann/stem-fission-onnx`](https://huggingface.co/johannhartmann/stem-fission-onnx).

Architecture specification: [`CONCEPT.md`](https://github.com/johannhartmann/stem-fission/blob/perf/triton-fp8/CONCEPT.md).

## What Is Included Now (Phase 2 Core)
- **Zero-dependency C++20 static library (`stem_fission_core`)**:
  - `include/stem_fission_core/backend.hpp` — `IModelBackend` + atomic `ISessionTransaction` interface (device-resident encoder cache, zero cross-instance feature leaking).
  - `include/stem_fission_core/dsp.hpp` / `src/dsp.cpp` — bit-accurate parity with `stem-fission`'s PyTorch DSP:
    - `SincResampler` supporting both `sinc_interp_hann` (`44.1 → 24 kHz` encoder) and `sinc_interp_kaiser` (`48 / 96 ↔ 44.1 kHz` host)
    - Slaney `LogMelSpectrogram` (`N_FFT=1024, HOP=240, N_MELS=128`, reflect pad `392`)
    - `SeparatorStft` / `iSTFT` (`N_FFT=2048, HOP=441, center=True`, `[re_L, re_R, im_L, im_R]` layout) + complex mask & mixture-consistency helper
    - `FadeWindow` (linear 2 s crossfade for 8 s chunks / 6 s hop)
    - Lock-free `SpscRingBuffer` and PDC-matched `DryDelayLine` (zero allocations in audio callback)
  - `include/stem_fission_core/manifest.hpp` / `src/manifest.cpp` — `manifest.json` (schema v1) parser, validator, and SHA-256 verification.
  - `include/stem_fission_core/sha256.hpp` / `src/sha256.cpp` — standalone FIPS 180-4 SHA-256.
- **Verification suite (`tests/test_core.cpp`)** — validates SHA-256, manifest parsing, SPSC/DelayLine real-time primitives, and exact DSP parity (`>= 70 dB` SNR) against real-music gold vectors in `dsp_gold/`.

## Build & Test
```bash
cmake -B build -G Ninja -DSTEM_FISSION_GOLD_DIR=/path/to/dsp_gold
cmake --build build
ctest --test-dir build --output-on-failure
```

## Planned Plugin Targets (Windows x64/ARM64 & macOS ARM64)
- **Primary MIT wrapper:** `CLAP` + [`free-audio/clap-wrapper`](https://github.com/free-audio/clap-wrapper) → builds **CLAP**, **VST3** (Steinberg VST3 SDK ≥ 3.8.0 is MIT), and **AUv2** (macOS) + **ARA2** path.
- **Windows backend:** Windows ML 2.x / ONNX Runtime C API (`NvTensorRTRtx`, `OpenVINO`, `AMDGPU`, `VitisAI`, `QNN`, `WebGpu`/`DirectML`).
- **macOS ARM64 backend:** CoreML (`.mlmodelc` from `coremltools`, contingency: `ggml-metal`).
- **Optional companion:** Standalone drag-and-drop WAV/FLAC stem exporter using the same `stem_fission_core`.

## License & Upstream Attribution
- This repository: **MIT License** (`LICENSE`).
- Upstream model & weights: [`facebook/stem-fission`](https://huggingface.co/facebook/stem-fission) (`LICENSE`, `LICENSE_PupuM2D` bundled inside each model pack).
- Converted ONNX FP16 packs: [`johannhartmann/stem-fission-onnx`](https://huggingface.co/johannhartmann/stem-fission-onnx).
- "VST" is a trademark of Steinberg Media Technologies GmbH.
