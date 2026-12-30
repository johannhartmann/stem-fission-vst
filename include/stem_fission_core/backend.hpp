#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "stem_fission_core/manifest.hpp"

namespace stem_fission {

struct BackendCaps {
    std::string name;       // e.g. "CoreML-ANE", "WinML-NvTensorRTRtx", "WinML-QNN-HTP"
    std::string precision;  // e.g. "fp16", "fp8", "w8a16"
    std::size_t estimatedPeakRamMB = 0;
};

// Scoped transaction holding the backend session mutex for all refinement passes of one chunk.
// Guarantees encoder features stay device-resident and cannot leak across plugin instances.
class ISessionTransaction {
public:
    virtual ~ISessionTransaction() = default;

    // specIn:   [1, C_in, 801, 1025] float32 (or backend-converted to fp16 internally)
    // passIdx:  0..refinement_passes-1 (ignored for non-iterative models)
    // masksOut: [1, C_out, 801, 1025] float32
    virtual bool runSeparatorPass(const float* specIn, int passIdx, float* masksOut) = 0;
};

class IModelBackend {
public:
    virtual ~IModelBackend() = default;
    virtual BackendCaps capabilities() const = 0;

    // For combined packs (e.g. v1-Small, dereverb-v1-Large), pass the same manifest/dir twice
    // or pass an empty encoderManifest.
    virtual bool load(const ModelPackManifest& encoderManifest,
                      const std::filesystem::path& encoderDir,
                      const ModelPackManifest& separatorManifest,
                      const std::filesystem::path& separatorDir) = 0;
    virtual void unload() = 0;

    // mel: [1, 1, 800, 128] float32 -> runs encoder + 200->800 interp + LayerNorm(1024)
    // and caches features in device memory for the returned transaction's lifetime.
    virtual std::unique_ptr<ISessionTransaction> beginChunk(const float* mel) = 0;
};

}  // namespace stem_fission
