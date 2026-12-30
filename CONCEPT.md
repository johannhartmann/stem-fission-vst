# Architektur- & Plugin-Format-Konzept: `stem-fission-vst` (MIT)

> **Ziel:** Ein vollständig lokal laufendes, **durchgehend MIT-lizenziertes** Single-Stem- und Dereverb-Audioprodukt auf Basis von [`stem-fission`](https://github.com/johannhartmann/stem-fission) und den fertigen Model-Packs unter [`johannhartmann/stem-fission-onnx`](https://huggingface.co/johannhartmann/stem-fission-onnx) — **ohne Python-Laufzeit**, mit **gemeinsamem C++20-Core (`stem_fission_core`)** für alle **Tier-1-** und **Tier-1b-Formate**.

---

## 1. Repository-Trennung (durchgehend MIT)

| Repository | Verantwortung | Lizenz |
|---|---|---|
| **`johannhartmann/stem-fission`** *(Python/ML)* | Triton-FP8-Referenzinferenz, ONNX-/CoreML-Export-Toolchain (`tools/export_models.py`), `manifest.json`-v1- & SHA-256-Generator, `dsp_gold/`-Vektoren, HF-Hub-Publishing | MIT *(Gewichte behalten `LICENSE` + `LICENSE_PupuM2D`)* |
| **`johannhartmann/stem-fission-onnx`** *(Hugging Face Hub)* | 6 verifizierte `onnx-fp16`-Model-Packs (`v1-small`, `v1-large-encoder`, `v1-large-sep-{vocals,drums,bass}`, `dereverb-v1-large`) + `dsp_gold/` | Original-Modelllizenzen |
| **`johannhartmann/stem-fission-vst`** *(dieses Repo, C++20)* | `stem_fission_core` (DSP, `ChunkedSeparatorEngine`, `IModelBackend`, `manifest.json` v1, SHA-256, `wav_io`), **Tier-1-Plugins** (`CLAP`, `VST3`, `AUv2`), **Tier-1b** (`ARA2` + Standalone WAV-App/CLI), native Backends (**Windows ML 2.x** & **CoreML**) | **MIT** *(„VST“ ist eine Marke von Steinberg)* |

**Warum kein JUCE 8?** JUCE 8 ist GPLv3/Commercial und kollidiert mit MIT sowie mit proprietären Vendor-EP-DLLs (`NvTensorRTRtx`, `QNN`). Seit **Oktober 2025** ist das **Steinberg VST3 SDK ≥ 3.8.0** **MIT-lizenziert**, ebenso **`CLAP` + `free-audio/clap-wrapper`** und das **`ARA2`-SDK** (Apache-2.0/MIT-kompatible Integration prüfen, kein GPL-Zwang).

---

## 2. Plugin-Format-Strategie (Tier 1 + Tier 1b)

Alle Formate nutzen **denselben** `stem_fission_core` (`ChunkedSeparatorEngine` + `IModelBackend`). Es gibt **keine** doppelte DSP-, Resampling- oder Chunking-Logik.

| Tier | Format | Plattformen | Mechanismus | Haupt-DAWs / Nutzen | Latenz-/Workflow-Modell |
|---|---|---|---|---|---|
| **Tier 1** | **`CLAP`** | Win x64, Win ARM64, macOS ARM64 | Primäres Plugin-Target (`free-audio/clap`) | Reaper, Bitwig, Studio One, FL Studio | Live-PDC (`10 s` / `14 s`) + `isNonRealtime()`-Bounce |
| **Tier 1** | **`VST3`** | Win x64, Win ARM64, macOS ARM64 | **`free-audio/clap-wrapper`** (VST3 SDK ≥ 3.8.0, MIT) | Cubase, Ableton Live, Reaper, Studio One, FL Studio | Identisch zu `CLAP` (`getTailLengthSeconds() = PDC`) |
| **Tier 1** | **`AUv2`** | macOS ARM64 | **`free-audio/clap-wrapper`** (AudioUnit v2) | **Logic Pro**, GarageBand, Ableton macOS | Identisch zu `CLAP` |
| **Tier 1b** | **`ARA2`** | Win x64, Win ARM64, macOS ARM64 | Celemony `ARA_SDK` über `clap-wrapper` / native Bridge | Cubase, Studio One, Logic Pro, Reaper | **Kein 14-s-Live-PDC nötig!** DAW übergibt den kompletten Clip für Offline-Random-Access-Rendering |
| **Tier 1b** | **Standalone App / CLI** | Win x64, Win ARM64, macOS ARM64, Linux | `stem_fission_standalone` (`stem_fission_core` + `wav_io`) | Drag-and-Drop / Batch WAV-Stem-Export, Headless-Benchmarks | Direkt `processOffline()` (8-s-Chunks, 2-s-Fade, optional Reflection-Edge-Pad) |
| *Später* | *`LV2`* | Linux (optional) | Separate Wrapper-Schicht bei Bedarf | Ardour, Mixbus, Reaper Linux | Wie Tier 1 |
| *Nicht v1* | *`AAX`, `VST2`, `AUv3`* | — | Bewusst ausgeschlossen | Pro Tools (Signing/iLok), abgekündigt, iOS/iPadOS | — |

---

## 3. Gemeinsame Architektur: Live-RT, Offline-Bounce, ARA2 & Standalone

```mermaid
flowchart TD
    subgraph Formats["Tier 1 & Tier 1b Shells"]
        CLAP["CLAP (Primär)"]
        VST3["VST3 (clap-wrapper)"]
        AU["AUv2 (clap-wrapper, macOS)"]
        ARA["ARA2 (Clip Random Access)"]
        SA["Standalone App / CLI (wav_io)"]
    end

    CLAP --> RT["RT Audio Shell (Lock-Free SPSC + DryDelayLine)"]
    VST3 --> RT
    AU --> RT
    RT -->|"isNonRealtime() == false"| W["Worker Thread (14s / 10s PDC)"]
    RT -->|"isNonRealtime() == true"| ENG
    ARA -->|"Ganzer Clip (Offline)"| ENG
    SA -->|"WAV/FLAC -> WAV"| ENG
    W --> ENG["ChunkedSeparatorEngine (stem_fission_core)"]
    ENG --> DSP["SincResampler + LogMel + STFT/iSTFT + Fade + Consistency"]
    ENG --> IF["IModelBackend + atomare ISessionTransaction"]
    IF --> WIN["Windows x64/ARM64: Windows ML 2.x / ORT C API"]
    IF --> MAC["macOS ARM64: CoreML (.mlmodelc)"]
```

### 3.1 Live-Stream-Modus (`CLAP` / `VST3` / `AUv2`)
- Festes Modellfenster: **`CHUNK_LEN = 352.800` Samples (8 s @ 44.1 kHz)**, **`hop = 6,0 s`**, **`fade = 2,0 s`**.
- **PDC-Formel:** `PDC = 8,0 s + infer_budget`
  - **Standard-Live-Profil** (`infer_budget = 6,0 s`): **`14,0 s`** (`617.400` @ 44.1 kHz, `672.000` @ 48 kHz, `1.344.000` @ 96 kHz).
  - **Fast-Live-Profil** (`infer_budget = 2,0 s`, Desktop-GPUs): **`10,0 s`**.
- **`getTailLengthSeconds() == PDC_seconds`**, keine dynamische PDC-Änderung während Playback.
- **Audio-Thread-Garantie:** 0 Allokationen, 0 Locks, 0 Exceptions; `DryDelayLine` wird bei `prepare()` fest vorallokiert. Bei Budget-Überschreitung knacksfreier Crossfade auf die phasengleich verzögerte Dry-Spur.
- **`isNonRealtime() == true`:** Synchron blockierender Aufruf von `ChunkedSeparatorEngine::processOffline()` (kein Timeout, kein Dry-Bypass).

### 3.2 `ARA2`-Clip-Modus (Tier 1b)
ARA2 passt architektonisch ideal zu einem 8-Sekunden-AI-Separator:
1. Die DAW registriert den **Audio-Clip (`ARAAudioSource`)** und liest PCM-Blöcke direkt in einen Hintergrund-Job (`ARARenderer`).
2. `ChunkedSeparatorEngine::processOffline()` verarbeitet den gesamten Clip **ohne Live-PDC** mit symmetrischem Edge-Padding (`reflect` bei `len > 4 s`, sonst `zero-pad`) und Fortschritts-/Abbruch-Callback.
3. Das fertige Stem-Ergebnis wird **clip-bezogen gecacht** (Content-Hash + `pack_id` + `stem` + `passes`).
4. Playback liest null-latenzfrei aus dem Cache; erst bei Parameterwechsel (`stem`, `passes`, `pack`, `mix`, `reverb`) wird neu gerendert.

### 3.3 Standalone App / CLI (Tier 1b)
- **`stem_fission_standalone`** (`apps/stem_fission_cli.cpp`) nutzt `wav_io` (16/24-Bit PCM, 32-Bit IEEE Float, Mono/Stereo) und `ChunkedSeparatorEngine::processOffline()`.
- Zweck:
  1. End-to-End-Hardware-Benchmarks auf Windows x64, Windows ARM64 und macOS ARM64 **ohne DAW**.
  2. Drag-and-Drop-/Batch-Stem-Export (GUI-Layer optional später mit `Dear ImGui` oder nativer Drop-Zone).
  3. Verifizierter `--identity-self-test`-Modus für CI ohne Modell-Download.

---

## 4. Plattform-Backends & Model-Packs

| Plattform | Runtime / Backend | Standard-Pack (`johannhartmann/stem-fission-onnx`) | Optionale Tuning-Packs (gleiche C++-Runtime) |
|---|---|---|---|
| **Windows x64** | **Windows ML 2.x** (`ExecutionProviderCatalog`, Win 11 24H2+; Win 10: ORT + DirectML) | **`onnx-fp16`** (NVIDIA `NvTensorRTRtx`, Intel `OpenVINO`, AMD `AMDGPU`, Fallback `WebGpu`/`DirectML`/CPU) | `modelopt-fp8` (RTX 40), `nvfp4-hybrid` (RTX 50), `NNCF` (Intel), `Quark` (AMD XDNA NPU) |
| **Windows ARM64** | **Windows ML 2.x** (`QNN` EP auf Hexagon HTP) | **`onnx-fp16`** (Adreno/CPU Fallback) | **`onnx-qnn-w8a16`** (`AIMET` + `QNN O=3` + `EPContext`) |
| **macOS ARM64** | **CoreML (`.mlmodelc`)** via `CoreMLBackend.mm` | **`coreml-fp16`** (ANE + GPU, Unified Memory) | `coreml-w8a16` (`palettize_weights`), `coreml-a8w8` (M4+) |

**Wichtige Regeln für die Backend-Implementierung:**
- **Atomare `ISessionTransaction`:** `beginChunk(mel)` hält den Session-Mutex über alle `1..3` Refinement-Passes — verhindert Cross-Instance-Feature-Leaking und vermeidet ~560 MB Host-Copies pro 3-Pass-Chunk.
- **Kein `DllMain`-Init:** Windows-ML-/WinRT- und ORT-Init nur im Worker-Thread (oder Helper-Prozess); Win-10-ORT-DLL via `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)`.
- **Numerik:** Alle `RMSNorm`/`LayerNorm`-Reduktionen bleiben zwingend **`FP32`** (`eps=1e-24` underflowt und `sum(x^2)` overflowt in reinem `FP16`).
- **Stamm-/Kanal-Reihenfolge:** `v1-Small` nutzt `["drums", "bass", "other", "vocals"]` (`vocals = 3`). `v1-Large` lädt `v1-large-encoder` einmalig gemeinsam für `vocals`/`drums`/`bass`.

---

## 5. Bereits verifizierter Stand (`stem_fission_core` + `dsp_gold/`)

| DSP-Stage | C++20 vs. PyTorch SNR | Gate |
|---|---:|---:|
| `Resample 44.1->24k (Hann, width=6, rolloff=0.99)` | **117.425 dB** | ≥ 70 dB |
| `Log-Mel (1024/240, 128 Slaney)` | **106.87 dB** | ≥ 70 dB |
| `Resample 48->44.1k (Kaiser, width=64, rolloff=0.95, beta=14.77)` | **107.216 dB** | ≥ 70 dB |
| `Resample 96->44.1k (Kaiser, width=64, rolloff=0.95, beta=14.77)` | **107.78 dB** | ≥ 70 dB |
| `Separator STFT (2048/441, center=True)` | **135.259 dB** | ≥ 70 dB |
| `Separator iSTFT identity` | **138.258 dB** | ≥ 70 dB |

*(Reale `onnx-fp16` HF-Verifikation: `v1-small` vocals Δ `−0.005 dB`, `v1-large-sep-vocals` Δ `+0.003 dB`, `drums` Δ `+0.023 dB`, `bass` Δ `+0.030 dB`, `dereverb` Masks `45.32 dB` SNR, 0 `NaN`/`Inf` bei Stille & Full-Scale.)*

---

## 6. CMake-Build-Matrix (Tier 1 & Tier 1b)

| Option | Default | Zweck |
|---|---|---|
| `STEM_FISSION_BUILD_TESTS` | `ON` | CTest-Suite (`test_core` + `dsp_gold/`-Parität + `ChunkedSeparatorEngine` + `wav_io`) |
| `STEM_FISSION_BUILD_STANDALONE` | `ON` | Tier 1b CLI/Standalone-Binary (`stem_fission_standalone`) |
| `STEM_FISSION_ENABLE_CLAP` | `OFF` | Tier 1 `CLAP`-Plugin (benötigt `CLAP_DIR`) |
| `STEM_FISSION_ENABLE_VST3` | `OFF` | Tier 1 `VST3` via `free-audio/clap-wrapper` (benötigt `CLAP_WRAPPER_DIR`, `VST3_SDK_DIR`) |
| `STEM_FISSION_ENABLE_AUV2` | `OFF` | Tier 1 `AUv2` auf macOS via `clap-wrapper` (benötigt `CLAP_WRAPPER_DIR`) |
| `STEM_FISSION_ENABLE_ARA2` | `OFF` | Tier 1b `ARA2`-Extension (benötigt `ARA_SDK_DIR`) |

### Nächste Schritte auf Windows & macOS
1. **Windows (`x64` / `arm64`):** `OrtBackend.cpp` gegen Windows ML 2.x / ORT C API implementieren → `stem_fission_standalone` mit realen Packs aus `johannhartmann/stem-fission-onnx` benchmarken → `CLAP` + `VST3` + `ARA2` mit `pluginval` (strictness 10) testen.
2. **macOS (`arm64`):** `v1-small` & `v1-large` per `coremltools` nach `.mlmodelc` kompilieren → `CoreMLBackend.mm` implementieren → `CLAP` + `VST3` + `AUv2` + `ARA2` mit `auval` & `pluginval` prüfen (Reaper, Logic Pro, Cubase, Ableton Live).
3. **Release:** Signierung (Authenticode / Developer ID + Notarisierung), Manifest-gepinnter HF-Download-Manager (`*.part` + 2× Disk-Space-Check + SHA-256 + atomares `rename`), DLL-Koexistenztest unter Windows.
