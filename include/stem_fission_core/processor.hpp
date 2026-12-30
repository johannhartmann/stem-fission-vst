#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "stem_fission_core/backend.hpp"
#include "stem_fission_core/dsp.hpp"
#include "stem_fission_core/manifest.hpp"

namespace stem_fission {

struct EngineConfig {
    int hostSampleRate = constants::kSampleRate;
    int channels = 2;                  // 1 (mono) or 2 (stereo)
    int stemChannelIndex = 0;          // e.g. v1-Small vocals = 3; single-stem v1-Large = 0
    int passes = 1;                    // 1..3 for iterative models (v1-Large), 1 otherwise
    bool isIterative = false;          // true for v1-Large (inputs=2, outputs=2, consistency)
    int inputs = 1;                    // 1 for v1-Small/dereverb, 2 for v1-Large
    int outputs = 4;                   // 4 for v1-Small, 2 for v1-Large, 1 for dereverb
    bool loudestChannel = false;       // true for dereverb-v1-Large
    bool reverbResidual = false;       // true -> output (mix - wet) for dereverb
    float wetMix = 1.0f;               // 0.0 (dry) .. 1.0 (wet)
    double liveInferBudgetSec = 6.0;   // 6.0 (Standard-Live: 14 s PDC) or 2.0 (Fast-Live: 10 s PDC)

    static EngineConfig fromManifest(const ModelPackManifest& m,
                                     const std::string& stemName,
                                     int hostSr = constants::kSampleRate,
                                     int channels = 2);
};

struct OfflineOptions {
    bool edgePad = true;               // reflect if len > chunk/2 else zero-pad (offline/ARA2/standalone)
    // Optional progress callback: (completedChunks, totalChunks) -> return false to cancel.
    std::function<bool(std::size_t, std::size_t)> onProgress;
};

struct OfflineStats {
    std::size_t numChunks = 0;
    bool cancelled = false;
};

// Shared processing engine backing ALL Tier 1 (CLAP, VST3, AUv2) and Tier 1b (ARA2, Standalone) targets.
// Reuses the exact same 8 s chunk / 6 s hop / 2 s fade DSP pipeline across live worker and offline modes.
class ChunkedSeparatorEngine {
public:
    explicit ChunkedSeparatorEngine(EngineConfig cfg);

    const EngineConfig& config() const { return cfg_; }
    void setConfig(const EngineConfig& cfg);

    // Live-stream PDC latency in host samples: (8.0 s + liveInferBudgetSec) * hostSampleRate.
    std::size_t latencySamples() const;
    // Matches CLAP/VST3/AUv2 getTailLengthSeconds().
    double tailLengthSeconds() const;

    // Processes a single 44.1 kHz stereo chunk of exact length constants::kChunkLen (352800).
    // inputStereo:  [2, 352800] planar float32
    // outputStereo: [2, 352800] planar float32 (selected stem, or mix - wet if reverbResidual)
    bool processChunk44k(IModelBackend& backend,
                         const float* inputStereo,
                         float* outputStereo,
                         std::string* outError = nullptr) const;

    // Offline / ARA2 / isNonRealtime() / Standalone clip processing at any host sample rate.
    // inPlanar / outPlanar: [channels, numSamples] planar float32.
    bool processOffline(IModelBackend& backend,
                        const float* inPlanar,
                        std::size_t numSamples,
                        float* outPlanar,
                        const OfflineOptions& opts = {},
                        OfflineStats* outStats = nullptr,
                        std::string* outError = nullptr) const;

private:
    EngineConfig cfg_;
    SincResampler encResampler_;
    LogMelSpectrogram melGen_;
    SeparatorStft stft_;
};

}  // namespace stem_fission