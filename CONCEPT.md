# Architektur-, Performance- & Plugin-Format-Konzept: `stem-fission-vst` (MIT)

> **Ziel:** Ein vollständig lokal laufendes, **permissiv lizenziertes (MIT)** Single-Stem- und Dereverb-Audioprodukt auf Basis von [`facebook/stem-fission`](https://huggingface.co/facebook/stem-fission) und den verifizierten ONNX-Packs unter [`johannhartmann/stem-fission-onnx`](https://huggingface.co/johannhartmann/stem-fission-onnx) — **ohne Python-Laufzeit**, mit **gemeinsamem C++20-Core (`stem_fission_core`)** für **Tier 1** (`CLAP`, `VST3`, `AUv2`) und **Tier 1b** (`ARA2`, Standalone WAV/CLI).

---

## 1. Repository-Trennung, Quellen & Lizenzen

| Komponente | Quelle / URL | Verantwortung | Lizenz |
|---|---|---|---|
| **Originalmodell** | [`huggingface.co/facebook/stem-fission`](https://huggingface.co/facebook/stem-fission) | Upstream-Architektur & Originalgewichte (`v1-Small`, `v1-Large`, `dereverb-v1-Large`) | Original-Lizenzen (`LICENSE` + `LICENSE_PupuM2D` in jedem Pack) |
| **Export-Toolchain** | [`github.com/johannhartmann/stem-fission`](https://github.com/johannhartmann/stem-fission) | Triton-FP8-Referenz, `tools/export_models.py`, `manifest.json`-v1- & SHA-256-Generator, `dsp_gold/`-Erzeugung | **MIT** |
| **Model-Packs (live)** | [`huggingface.co/johannhartmann/stem-fission-onnx`](https://huggingface.co/johannhartmann/stem-fission-onnx) | 6 verifizierte `onnx-fp16`-Packs + `dsp_gold/` *(gepinnte Revision: `3618a311068537e2f158dd112db80fee1873e01f`)* | Original-Modelllizenzen |
| **Plugin & Core** | [`github.com/johannhartmann/stem-fission-vst`](https://github.com/johannhartmann/stem-fission-vst) *(dieses Repo)* | `stem_fission_core` (DSP, `ChunkedSeparatorEngine`, `IModelBackend`, `manifest.json` v1, SHA-256, `wav_io`), Tier-1- & Tier-1b-Shells, Windows-ML-2.x- & CoreML-Backends | **MIT** *(„VST“ ist Marke von Steinberg)* |

**Warum dieser Plugin-Stack (kein JUCE 8)?**
- **JUCE 8** ist GPLv3/Commercial und kollidiert mit MIT sowie mit proprietären Vendor-EP-DLLs (`NvTensorRTRtx`, `QNN`).
- **Steinberg VST3 SDK ≥ 3.8.0** (seit Okt. 2025): **MIT**.
- **`free-audio/clap`** & **`free-audio/clap-wrapper`**: **MIT**.
- **`Celemony/ARA_SDK`**: **Apache License 2.0** (permissiv, MIT-kompatibel; `NOTICE`-Pflicht beachten).
- **Vor Redistribution prüfen:** Lizenz-/EULA-Bedingungen proprietärer Vendor-EP-DLLs (`NvTensorRTRtx`, `QNN`/QAIRT) — Windows ML 2.x umgeht das Bundling auf Windows 11 24H2+ über `ExecutionProviderCatalog`.

---

## 2. Hugging-Face-Model-Packs (Live-Bestand & Roadmap)

### 2.1 Verifizierte `onnx-fp16`-Packs (live auf Hugging Face)
Download-URL-Muster (immer über gepinnten Commit):
```text
https://huggingface.co/johannhartmann/stem-fission-onnx/resolve/3618a311068537e2f158dd112db80fee1873e01f/<pack_dir>/<file>
```

| Verzeichnis | `pack_id` | Rolle | Größe | Stems / Besonderheiten | Verifikation (`ORT CPU FP16`, `MUSDB18-HQ/test`) |
|---|---|---|---:|---|---|
| [`v1-small-fp16/`](https://huggingface.co/johannhartmann/stem-fission-onnx/tree/3618a311068537e2f158dd112db80fee1873e01f/v1-small-fp16) | `v1-small-onnx-fp16-v1.0.0` | `combined` | 849 MB | `["drums","bass","other","vocals"]` (`0..3`), `inputs=1, outputs=4` | Enc **30.12 dB** (`0.999483`), Masks **35.23 dB**, `vocals` Δ **`−0.005 dB`** |
| [`v1-large-encoder-fp16/`](https://huggingface.co/johannhartmann/stem-fission-onnx/tree/3618a311068537e2f158dd112db80fee1873e01f/v1-large-encoder-fp16) | `v1-large-encoder-onnx-fp16-v1.0.0` | `encoder` *(shared)* | 1.6 GB | Einmalig gemeinsam für `vocals`, `drums`, `bass` (`output_layers=33`) | Enc **20.55 dB** (`0.995597`), 0 `NaN`/`Inf` |
| [`v1-large-sep-vocals-fp16/`](https://huggingface.co/johannhartmann/stem-fission-onnx/tree/3618a311068537e2f158dd112db80fee1873e01f/v1-large-sep-vocals-fp16) | `v1-large-sep-vocals-onnx-fp16-v1.0.0` | `separator` | 125 MB | Benötigt `v1-large-encoder-fp16/` + `pass_embeddings.bin` (`[3, 512]`, `f32`) | Masks **38.31 dB**, `vocals` 1-pass Δ **`+0.003 dB`** |
| [`v1-large-sep-drums-fp16/`](https://huggingface.co/johannhartmann/stem-fission-onnx/tree/3618a311068537e2f158dd112db80fee1873e01f/v1-large-sep-drums-fp16) | `v1-large-sep-drums-onnx-fp16-v1.0.0` | `separator` | 125 MB | Benötigt `v1-large-encoder-fp16/` + `pass_embeddings.bin` (`[3, 512]`, `f32`) | Masks **36.40 dB**, `drums` 1-pass Δ **`+0.023 dB`** |
| [`v1-large-sep-bass-fp16/`](https://huggingface.co/johannhartmann/stem-fission-onnx/tree/3618a311068537e2f158dd112db80fee1873e01f/v1-large-sep-bass-fp16) | `v1-large-sep-bass-onnx-fp16-v1.0.0` | `separator` | 125 MB | Benötigt `v1-large-encoder-fp16/` + `pass_embeddings.bin` (`[3, 512]`, `f32`) | Masks **43.10 dB**, `bass` 1-pass Δ **`+0.030 dB`** |
| [`dereverb-v1-large-fp16/`](https://huggingface.co/johannhartmann/stem-fission-onnx/tree/3618a311068537e2f158dd112db80fee1873e01f/dereverb-v1-large-fp16) | `dereverb-v1-large-onnx-fp16-v1.0.0` | `combined` | 1.7 GB | `loudest_channel=true`, 1-pass (`reverb = mix - vocals`) | Enc **21.62 dB** (`0.996558`), Masks **45.32 dB** |
| [`dsp_gold/`](https://huggingface.co/johannhartmann/stem-fission-onnx/tree/3618a311068537e2f158dd112db80fee1873e01f/dsp_gold) | — | Test-Fixtures | 21 MB | 9 `float32`-Goldvektoren (`44.1 / 48 / 96 kHz`) + `gold_manifest.json` | Gate `>= 70 dB` SNR |

*Hinweise:*
- **`other`-Stem:** `v1-Large` hat kein eigenes `other`-Pack (`other = mix - vocals - drums - bass`). Im 1-Spur-Plugin wird `other` ausschließlich über **`v1-Small` (Kanal-Index `2`)** angeboten.
- **Lizenzbündel:** Jedes Pack enthält `LICENSE` und `LICENSE_PupuM2D` (SHA-256 in `manifest.json`).
- **Mac-CoreML-Packs (geplant):** Werden nach macOS-Build in einem eigenen HF-Repo `johannhartmann/stem-fission-coreml` (oder als `coreml/`-Unterpfad) mit demselben `manifest.json`-v1-Schema abgelegt.

### 2.2 Status: Live vs. Geplante Tuning-Packs
| Format | Status | Ziel-Hardware | Runtime |
|---|---|---|---|
| **`onnx-fp16`** *(External Data, `FP32` Norms)* | **Live auf HF** | Alle Windows-GPUs (`NvTensorRTRtx`, `OpenVINO`, `AMDGPU`, `WebGpu`/`DirectML`, Adreno, CPU) | Windows ML 2.x / ORT |
| `onnx-modelopt-fp8` | Geplant (Tier 1) | NVIDIA RTX 40 / 50 (`NvTensorRTRtx`) | Windows ML 2.x / ORT |
| `onnx-qnn-w8a16` (`AIMET` + `O=3` + `EPContext`) | Geplant (Tier 1) | Snapdragon X Hexagon HTP NPU (`QNN`) | Windows ML 2.x / ORT |
| `coreml-fp16` / `coreml-w8a16` (`palettize_weights`) | Geplant (Tier 1) | Apple Silicon M1–M4 (ANE + GPU, `.mlmodelc`) | CoreML (`CoreMLBackend.mm`) |
| `onnx-modelopt-nvfp4-hybrid`, `onnx-nncf-int8`, `onnx-quark-int8`, `onnx-qnn-w4a16`, `coreml-a8w8` | Geplant (Tier 2) | RTX 50 / Intel Arc+NPU / AMD XDNA / Snapdragon / M4+ | Identische C++-Runtime |

---

## 3. Plugin-Format-Strategie (Tier 1 + Tier 1b)

Alle Formate nutzen **denselben** `stem_fission_core` (`ChunkedSeparatorEngine` + `IModelBackend`).

| Tier | Format | Plattformen | Mechanismus | Haupt-DAWs / Nutzen | Latenz-/Workflow-Modell |
|---|---|---|---|---|---|
| **Tier 1** | **`CLAP`** | Win x64, Win ARM64, macOS ARM64 | Primäres Plugin-Target (`free-audio/clap`, MIT) | Reaper, Bitwig, Studio One, FL Studio | Live-PDC (`10 s` / `14 s`) + `isNonRealtime()` |
| **Tier 1** | **`VST3`** | Win x64, Win ARM64, macOS ARM64 | **`free-audio/clap-wrapper`** (VST3 SDK ≥ 3.8.0, MIT) | Cubase, Ableton Live, Reaper, Studio One, FL Studio | Identisch zu `CLAP` (`getTailLengthSeconds() = PDC`) |
| **Tier 1** | **`AUv2`** | macOS ARM64 | **`free-audio/clap-wrapper`** (AudioUnit v2) | **Logic Pro**, GarageBand, Ableton macOS | Identisch zu `CLAP` |
| **Tier 1b** | **`ARA2`** | Win x64, Win ARM64, macOS ARM64 | `Celemony/ARA_SDK` (Apache-2.0) **direkt über `free-audio/clap-wrapper`** (unterstützt ARA2 in VST3 & AUv2, z. B. `kAudioUnitProperty_ARAFactory`) | Cubase, Studio One, Logic Pro, Reaper | **Kein 14-s-Live-PDC!** Clip-Offline-Rendering + Cache |
| **Tier 1b** | **Standalone App / CLI** | Win x64, Win ARM64, macOS ARM64, Linux | `stem_fission_standalone` (`wav_io`, aktuell **WAV**; FLAC optional später) | Drag-and-Drop / Batch-Export, Headless-Benchmarks | Direkt `processOffline()` (8-s-Chunks, 2-s-Fade, Edge-Pad) |
| *Später* | *`LV2`* | Linux (optional) | Separate Wrapper-Schicht bei Bedarf | Ardour, Mixbus, Reaper Linux | Wie Tier 1 |
| *Nicht v1* | *`AAX`, `VST2`, `AUv3`* | — | Bewusst ausgeschlossen | Pro Tools (Signing/iLok), abgekündigt, iOS/iPadOS | — |

---

## 4. Gemeinsame Architektur: Live-RT, Offline-Bounce, ARA2 & Standalone

```mermaid
flowchart TD
    subgraph Formats["Tier 1 & Tier 1b Shells"]
        CLAP["CLAP (Primär, MIT)"]
        VST3["VST3 (clap-wrapper, MIT)"]
        AU["AUv2 (clap-wrapper, macOS)"]
        ARA["ARA2 (CLAP-ARA -> VST3/AUv2 via clap-wrapper)"]
        SA["Standalone App / CLI (WAV jetzt, FLAC später)"]
    end

    CLAP --> RT["RT Audio Shell (Lock-Free SPSC + DryDelayLine)"]
    VST3 --> RT
    AU --> RT
    RT -->|"isNonRealtime() == false"| W["Worker Thread (14s / 10s PDC)"]
    RT -->|"isNonRealtime() == true"| ENG
    ARA -->|"ARAAudioSource -> Clip-Cache"| ENG
    SA -->|"WAV -> WAV"| ENG
    W --> ENG["ChunkedSeparatorEngine (stem_fission_core)"]
    ENG --> DSP["SincResampler + LogMel + STFT/iSTFT + Fade + Consistency"]
    ENG --> IF["IModelBackend + atomare ISessionTransaction"]
    IF --> WIN["Win x64/ARM64: Windows ML 2.x / ORT C API"]
    IF --> MAC["macOS ARM64: CoreML (.mlmodelc)"]
```

### 4.1 Live-Stream-Modus (`CLAP` / `VST3` / `AUv2`)
- Festes Modellfenster: **`CHUNK_LEN = 352.800` Samples (8 s @ 44.1 kHz)**, **`hop = 6,0 s`**, **`fade = 2,0 s`**.
- **PDC-Formel:** `PDC = 8,0 s + infer_budget`
  - **Standard-Live-Profil** (`infer_budget = 6,0 s`): **`14,0 s`** (`617.400` @ 44.1 kHz, `672.000` @ 48 kHz, `1.344.000` @ 96 kHz).
  - **Fast-Live-Profil** (`infer_budget = 2,0 s`, nur schnelle Desktop-GPUs): **`10,0 s`**.
- **`getTailLengthSeconds() == PDC_seconds`**, keine dynamische PDC-Änderung während Playback (Wechsel von `passes=1` auf `3` ändert PDC nicht live; UI warnt bei Budget-Überschreitung).
- **Audio-Thread-Garantie:** 0 Allokationen, 0 Locks, 0 Exceptions; `DryDelayLine` wird bei `prepare()` fest vorallokiert. Bei Timeout knacksfreier Crossfade auf die phasengleich verzögerte Dry-Spur.
- **Transport-Reset / Seek / Loop:** Synchrones Leeren von Ringbuffer, OLA-Akkumulator und Budget-Counter bei Play-Start/Diskontinuität.
- **`isNonRealtime() == true`:** Synchron blockierender Aufruf von `ChunkedSeparatorEngine::processOffline()`.

### 4.2 `ARA2`-Clip-Modus (Tier 1b)
1. Die DAW übergibt den Clip (`ARAAudioSource`) → Hintergrund-Job (`ARARenderer`) liest PCM komplett ein.
2. `ChunkedSeparatorEngine::processOffline()` rendert mit symmetrischem Edge-Padding (`reflect` bei `len > 4 s`, sonst `zero-pad`) und Fortschritts-/Abbruch-Callback.
3. **Zweistufiger Cache:**
   - **Stem-Audio-Cache** (Key: Content-Hash + `pack_id` + `stem` + `passes` + `reverbResidual`).
   - **Encoder-Feature-Cache** (Key: Content-Hash + `encoder_pack_id`): Trennt der Nutzer auf demselben Clip z. B. `vocals` **und** `drums` mit `v1-Large`, wird der teure 840M-Encoder nur **einmal** gerechnet.
4. Playback liest null-latenzfrei aus dem Cache.

### 4.3 Standalone App / CLI (Tier 1b)
- **`stem_fission_standalone`** (`apps/stem_fission_cli.cpp`) nutzt `wav_io` (`16/24-Bit PCM`, `32-Bit IEEE Float`, Mono/Stereo; **FLAC** optional als spätere Erweiterung).
- **Aktueller Stand:** `--identity-self-test` läuft end-to-end; `--pack` lädt & validiert bereits `manifest.json` (inkl. `--encoder-pack`-Parameter vorbereitet), bis in Phase 3 `OrtBackend.cpp` / `CoreMLBackend.mm` verlinkt werden.

---

## 5. Performance-, Speicher- & Optimierungsbudget

### 5.1 Referenz-Messwerte vs. Zielbudgets
*Bisher **nur auf NVIDIA Blackwell N1X (Triton `FP8`, PyTorch)** gemessen — **Windows-ML-/ONNX-FP16- und macOS-CoreML-Laufzeiten müssen in Phase 3 auf realer Zielhardware verifiziert werden!***

| Modell | Pass-Konfig | Referenz (Blackwell Triton `FP8`) | Empfohlenes Profil | Ziel-Peak-RAM (Inferenz) | Disk-Größe (`FP16`) |
|---|---|---:|---|---:|---:|
| **`v1-Small`** (1 Stem) | 1-pass | **26,78× RT** (`~0,30 s / 8 s-Chunk`) | **Standard für Laptops & 8-GB-Apple-Silicon** | ~1,6–2,4 GB | ~849 MB |
| **`v1-Large` `vocals`** | 1-pass | **8,83× RT** (`~0,91 s / 8 s-Chunk`) | Desktop-GPU Live (`−0,47 dB` vs. 3-pass) | ~3,0–4,2 GB | ~1,73 GB *(mit Enc)* |
| **`v1-Large` `vocals`** | 3-pass | **3,28× RT** (`~2,44 s / 8 s-Chunk`) | Desktop-GPU / primär **Offline & `ARA2`** | ~3,0–4,2 GB | ~1,73 GB *(mit Enc)* |
| **`dereverb-v1-Large`** | 1-pass | **7,71× RT** (`~1,04 s / 8 s-Chunk`) | Desktop-GPU Live / Offline | ~3,0–4,2 GB | ~1,70 GB |

- **Audio-Instanz-Speicher (`DryDelayLine`):** `14 s @ 96 kHz` Stereo `float32` = **10,75 MB** vorallokiert pro Instanz (`4,94 MB` @ 44.1 kHz).
- **Multi-Instanz-Skalierung:** Bei geteilter Session gilt **`t_eff ≈ N_active × t_chunk`** → ab `> 1` aktiver Live-Instanz warnt das UI und empfiehlt Freeze/`ARA2`.
- **CPU-Fallback-Threading:** `intra_op_num_threads` begrenzen (keine Voll-Core-Übersubskription gegen den DAW-Audio-Thread).

### 5.2 Bekannte CPU-/DSP-Engpässe & konkrete Optimierungsschritte (Phase 3)
| Bereich | Aktueller Stand (`stem_fission_core`) | Bereits aktiv / Geplanter Fix |
|---|---|---|
| **`v1-Small` iSTFT** | `processor.cpp` rekonstruiert **nur den gewählten Stem** | ✅ **Aktiv (−75 % iSTFT)** |
| **`processChunk44k()` Allokationen** | Allokiert `masks` (`~52 MB` bei `v1-Large`), `outAll`, `specIn`, `mono24`, `mel` pro Chunk neu | 🔧 **Vorallokierter Scratch-Workspace** pro Worker-Session (Zero-Alloc im Steady-State) |
| **`Radix2Fft`** | Skalare C++-FFT | 🔧 macOS: **`Accelerate vDSP_fft_zrip`**; Windows: **`PFFFT` / `pocketfft`** (AVX2/NEON) |
| **`SincResampler::process`** | Skalare `double`-Polyphase-Faltung (`width=64` @ 48/96 kHz) | 🔧 `float`-FMA + SIMD (AVX2/NEON) bzw. `vDSP` |
| **`LogMelSpectrogram::compute`** | `128 × 513` MatVec in `double` | 🔧 `float`-SIMD / `vDSP_mmul` |
| **Chunk-Pipelining** | Sequenziell (DSP → Infer → DSP) | 🔧 DSP für Chunk `k+1` parallel zur GPU-/NPU-Inferenz von Chunk `k` |
| **Startup-/Compile-Latenz** | Erststart `TRT-RTX` / `QNN O=3` dauert Sekunden–Minuten | 🔧 **Persistenter Engine-/Context-Cache** (`%LOCALAPPDATA%\<vendor>\stem-fission\`, `~/Library/Caches/...`, `QNN EPContext`) |

---

## 6. Numerik-, Quantisierungs- & Sicherheitsregeln

| Komponente | Erlaubt | Gesperrt | Grund |
|---|---|---|---|
| **`RMSNorm` / `LayerNorm` Reduktion** | **`FP32`** (`eps=1e-24` bzw. `>=1e-12`) | Reines `FP16` | In `FP16` underflowt `1e-24 → 0` (Stille = `NaN`) und `sum(x^2)` overflowt `> 65504` (`Inf`). |
| `AudioEncoder` **Block 0** | **`FP16`** / `BF16` | `FP8`, `INT8`, `INT4` | Outlier drücken Encoder-SNR von `21–24 dB` auf `13.2 dB`. |
| `AudioEncoder` Blöcke `1..N-1` & axiale Sep.-Blöcke | `FP16`, `FP8` *(ModelOpt)*, kalibriertes `W8A16`/`INT8` | Unkalibriertes `INT4`, per-tensor `FP8` | Block-/Row-Skalierung erhält cSDR (`Δ ≤ 0,07 dB`). |
| **`SpectralDecoder`** | **`FP16`** (zwingend) | `FP8`, `INT8`, `INT4` | Direkt vor komplexer Maske; `FP8`-SwiGLU kostete `13–20 dB` SNR. |

- **Atomare `ISessionTransaction`:** `beginChunk(mel)` hält den Session-Mutex über alle `1..3` Refinement-Passes — verhindert Cross-Instance-Feature-Leaking und spart `~560 MB` Host-Copies pro 3-Pass-Chunk.
- **Kein `DllMain`-Init / kein Laden im Host-Scan:** Constructor/Factory-Scan **`< 100 ms`** ohne Modell-Load oder Netzwerk-I/O. Win-10-ORT-DLL explizit via `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)`.
- **Keine rohen `static` Singletons:** Referenzgezählter Session-Manager gebunden an Instanz-Init/Teardown.
- **Atomarer Download-Manager:** Gepinnte HF-Revision, **`2×` Pack-Größe freier Speicherplatz** prüfen, resumable `*.part`-Downloads, **SHA-256-Check**, atomares `rename` + Offline-Import (`.zip`/`.tar`).
- **UI & State-Persistenz:** Leichtgewichtiges MIT-UI (`Dear ImGui`/native View), speichert `pack_id`, `stem`, `passes`, `wetMix`, `reverbResidual`, Live-Profil (`14 s`/`10 s`).

---

## 7. Abnahme-Gates & Bereits verifizierter Stand

### 7.1 Verifizierte C++20-Basis (`stem_fission_core` + `dsp_gold/`)
| Prüfung | Ergebnis | Gate |
|---|---:|---:|
| `Resample 44.1->24k (Hann, width=6, rolloff=0.99)` | **117.425 dB SNR** | ≥ 70 dB |
| `Log-Mel (1024/240, 128 Slaney)` | **106.87 dB SNR** | ≥ 70 dB |
| `Resample 48->44.1k (Kaiser, width=64, rolloff=0.95, beta=14.77)` | **107.216 dB SNR** | ≥ 70 dB |
| `Resample 96->44.1k (Kaiser, width=64, rolloff=0.95, beta=14.77)` | **107.78 dB SNR** | ≥ 70 dB |
| `Separator STFT (2048/441, center=True)` | **135.259 dB SNR** | ≥ 70 dB |
| `Separator iSTFT identity` | **138.258 dB SNR** | ≥ 70 dB |
| `Engine 10s OLA identity` / `48 kHz mono roundtrip` | **140.47 dB / 140.61 dB** | ≥ 65 dB |
| Manifest-v1-Loader + SHA-256 (`v1-small`, `encoder`, `sep-vocals`) | **OK** | Schema v1 + SHA-256 |

### 7.2 Verbindliche Release-Gates (Phase 3–5)
- **Encoder-Parität (realitätsnah kalibriert):** `FP16` `v1-Small >= 28 dB (cos >= 0.999)` / `v1-Large/dereverb >= 20 dB (cos >= 0.995)`; `FP8 >= 20 dB`; `W8A16/INT8 >= 18 dB`.
- **End-to-End cSDR (`20 × MUSDB18-HQ/test`):** `FP16`/`FP8` **`Δ ≤ 0,10 dB`**, `W8A16`/`INT8` **`Δ ≤ 0,30 dB`**.
- **Edge Cases & Sicherheit:** `1 / 1000 / 132423 / 352800` Samples, Stille (`0.0`), Full-Scale, Mono/Stereo, `44.1/48/96 kHz`, Seek/Loop, `isNonRealtime()`-Bounce + Tail: **0 `NaN`/`Inf`**, 0 Klicks, **0 Feature-Leaking** bei 2 parallelen Instanzen.
- **DLL-Koexistenz (Win):** 2 unterschiedliche `onnxruntime.dll`-Versionen im selben Test-Host ohne Konflikt.
- **DAW-Validierung & CI (`win-x64`, `win-arm64`, `osx-arm64`):** `pluginval` (strictness 10), `auval`, ASan/TSan (0 Alloc/Lock in `process`), Host-Scan `< 100 ms`, 30-min-Soak-Test (Reaper, Ableton, Cubase, Logic Pro).
- **Signierung:** Windows Authenticode (`x64`/`arm64`), macOS Developer ID + Hardened Runtime + `notarytool` + Stapling.

---

## 8. CMake-Build-Matrix (Tier 1 & Tier 1b)

| Option | Default | Zweck |
|---|---|---|
| `STEM_FISSION_BUILD_TESTS` | `ON` | CTest (`test_core` + `dsp_gold/`-Parität + `ChunkedSeparatorEngine` + `wav_io`) |
| `STEM_FISSION_BUILD_STANDALONE` | `ON` | Tier 1b CLI/Standalone-Binary (`stem_fission_standalone`) |
| `STEM_FISSION_ENABLE_CLAP` | `OFF` | Tier 1 `CLAP`-Plugin (`STEM_FISSION_CLAP_DIR`) |
| `STEM_FISSION_ENABLE_VST3` | `OFF` | Tier 1 `VST3` via `clap-wrapper` (`STEM_FISSION_CLAP_WRAPPER_DIR`, `STEM_FISSION_VST3_SDK_DIR ≥ 3.8.0`) |
| `STEM_FISSION_ENABLE_AUV2` | `OFF` | Tier 1 `AUv2` auf macOS via `clap-wrapper` (`STEM_FISSION_CLAP_WRAPPER_DIR`) |
| `STEM_FISSION_ENABLE_ARA2` | `OFF` | Tier 1b `ARA2` via `clap-wrapper` (`STEM_FISSION_ARA_SDK_DIR`, Apache-2.0) |

### Nächste Schritte auf Windows & macOS
1. **Windows (`x64` / `arm64`):** `OrtBackend.cpp` (Windows ML 2.x / ORT C API, Scratch-Workspace, Engine-/`EPContext`-Cache) → `stem_fission_standalone` mit Packs aus [`johannhartmann/stem-fission-onnx`](https://huggingface.co/johannhartmann/stem-fission-onnx) benchmarken → `CLAP` + `VST3` + `ARA2` mit `pluginval` (strictness 10) und DLL-Koexistenztest prüfen.
2. **macOS (`arm64`):** `v1-small` & `v1-large` via `coremltools` nach `.mlmodelc` exportieren → `CoreMLBackend.mm` + `vDSP`-FFT/Resampler → `CLAP` + `VST3` + `AUv2` + `ARA2` mit `auval` & `pluginval` in Logic Pro / Reaper / Cubase / Ableton testen.
3. **Release:** Signierung/Notarisierung, atomarer HF-Download-Manager (`resolve/<pinned-rev>/`), GitHub Releases.
