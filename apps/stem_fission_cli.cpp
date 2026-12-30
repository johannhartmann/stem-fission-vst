#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "stem_fission_core/backend.hpp"
#include "stem_fission_core/dsp.hpp"
#include "stem_fission_core/manifest.hpp"
#include "stem_fission_core/processor.hpp"
#include "stem_fission_core/wav_io.hpp"

namespace {

using namespace stem_fission;

class IdentityTransaction final : public ISessionTransaction {
public:
    IdentityTransaction(int inputs, int outputs) : inputs_(inputs), outputs_(outputs) {}
    bool runSeparatorPass(const float* /*specIn*/, int /*passIdx*/, float* masksOut) override {
        constexpr int kCh = 2;
        const std::size_t plane = static_cast<std::size_t>(constants::kSepFrames) * constants::kSepFreqs;
        const std::size_t totalPlanes = static_cast<std::size_t>(outputs_) * inputs_ * kCh;
        std::fill(masksOut, masksOut + 2 * totalPlanes * plane, 0.0f);
        // Set real part = 1.0 for input 0 -> output 0..outputs-1 (identity pass-through).
        for (int o = 0; o < outputs_; ++o) {
            for (int c = 0; c < kCh; ++c) {
                const std::size_t mIdx = (static_cast<std::size_t>(o) * inputs_ + 0) * kCh + c;
                std::fill(masksOut + mIdx * plane, masksOut + (mIdx + 1) * plane, 1.0f);
            }
        }
        return true;
    }
private:
    int inputs_;
    int outputs_;
};

class IdentityBackend final : public IModelBackend {
public:
    IdentityBackend(int inputs, int outputs) : inputs_(inputs), outputs_(outputs) {}
    BackendCaps capabilities() const override { return {"Identity-SelfTest", "fp32", 0}; }
    bool load(const ModelPackManifest&, const std::filesystem::path&,
              const ModelPackManifest&, const std::filesystem::path&) override { return true; }
    void unload() override {}
    std::unique_ptr<ISessionTransaction> beginChunk(const float*) override {
        return std::make_unique<IdentityTransaction>(inputs_, outputs_);
    }
private:
    int inputs_;
    int outputs_;
};

void printUsage(const char* prog) {
    std::cout
        << "stem_fission_standalone (Tier 1b CLI / Standalone Foundation)\n"
        << "Usage:\n"
        << "  " << prog << " --input <in.wav> --output <out.wav> [options]\n\n"
        << "Options:\n"
        << "  --pack <dir>           Model pack directory (contains manifest.json)\n"
        << "  --encoder-pack <dir>   Shared encoder pack dir (for v1-Large separator packs)\n"
        << "  --stem <name>          Target stem name (default: vocals)\n"
        << "  --passes <1..3>        Refinement passes for iterative models (default: 1)\n"
        << "  --mix <0..1>           Dry/wet mix (default: 1.0)\n"
        << "  --reverb               Output residual (mix - wet) for dereverb packs\n"
        << "  --format <f32|24|16>   Output WAV format (default: f32)\n"
        << "  --identity-self-test   Run end-to-end DSP/chunking/WAV pipeline without ML backend\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path inputPath;
    std::filesystem::path outputPath;
    std::filesystem::path packDir;
    std::filesystem::path encPackDir;
    std::string stem = "vocals";
    int passes = 1;
    float mix = 1.0f;
    bool reverbResidual = false;
    bool identitySelfTest = false;
    WavFormat outFmt = WavFormat::Float32;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--input") {
            inputPath = needVal("--input");
        } else if (arg == "--output") {
            outputPath = needVal("--output");
        } else if (arg == "--pack") {
            packDir = needVal("--pack");
        } else if (arg == "--encoder-pack") {
            encPackDir = needVal("--encoder-pack");
        } else if (arg == "--stem") {
            stem = needVal("--stem");
        } else if (arg == "--passes") {
            passes = std::max(1, std::atoi(needVal("--passes").c_str()));
        } else if (arg == "--mix") {
            mix = std::clamp(static_cast<float>(std::atof(needVal("--mix").c_str())), 0.0f, 1.0f);
        } else if (arg == "--reverb") {
            reverbResidual = true;
        } else if (arg == "--identity-self-test") {
            identitySelfTest = true;
        } else if (arg == "--format") {
            const std::string f = needVal("--format");
            if (f == "16") outFmt = WavFormat::Pcm16;
            else if (f == "24") outFmt = WavFormat::Pcm24;
            else if (f == "f32" || f == "32") outFmt = WavFormat::Float32;
            else {
                std::cerr << "Unknown --format: " << f << " (use 16, 24, or f32)\n";
                return 2;
            }
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 2;
        }
    }

    if (inputPath.empty() || outputPath.empty()) {
        printUsage(argv[0]);
        return 2;
    }

    AudioBuffer inBuf;
    std::string err;
    if (!readWavFile(inputPath, inBuf, err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 1;
    }
    std::cout << "Loaded " << inputPath.string() << " (" << inBuf.sampleRate << " Hz, "
              << inBuf.channels << " ch, " << inBuf.frames << " frames)\n";

    EngineConfig cfg;
    cfg.hostSampleRate = inBuf.sampleRate;
    cfg.channels = inBuf.channels;
    cfg.wetMix = mix;
    cfg.reverbResidual = reverbResidual;

    if (!identitySelfTest) {
        if (packDir.empty()) {
            std::cerr << "[ERROR] Specify --pack <dir> or use --identity-self-test\n";
            return 2;
        }
        ModelPackManifest sepManifest;
        if (!loadManifest(packDir / "manifest.json", sepManifest, err)) {
            std::cerr << "[ERROR] " << err << "\n";
            return 1;
        }
        cfg = EngineConfig::fromManifest(sepManifest, stem, inBuf.sampleRate, inBuf.channels);
        cfg.passes = sepManifest.model.isIterative ? passes : 1;
        cfg.wetMix = mix;
        cfg.reverbResidual = reverbResidual;

        std::cerr << "[INFO] Loaded manifest " << sepManifest.packId
                  << " (role=" << sepManifest.packRole
                  << ", stem=" << stem
                  << ", channel_index=" << cfg.stemChannelIndex
                  << ", passes=" << cfg.passes << ")\n";
        std::cerr << "[ERROR] No platform ML backend linked in this build yet. "
                  << "Link OrtBackend (Windows ML 2.x) or CoreMLBackend (macOS), "
                  << "or pass --identity-self-test to verify the offline WAV pipeline.\n";
        return 3;
    }

    cfg.isIterative = false;
    cfg.inputs = 1;
    cfg.outputs = 1;
    cfg.stemChannelIndex = 0;

    IdentityBackend backend(cfg.inputs, cfg.outputs);
    ChunkedSeparatorEngine engine(cfg);
    AudioBuffer outBuf;
    outBuf.sampleRate = inBuf.sampleRate;
    outBuf.channels = inBuf.channels;
    outBuf.frames = inBuf.frames;
    outBuf.data.assign(inBuf.data.size(), 0.0f);

    OfflineOptions opts;
    opts.edgePad = true;
    opts.onProgress = [](std::size_t done, std::size_t total) {
        std::cout << "  Chunk " << done << "/" << total << "\n";
        return true;
    };
    OfflineStats stats;
    if (!engine.processOffline(backend, inBuf.data.data(), inBuf.frames, outBuf.data.data(), opts, &stats, &err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 1;
    }
    if (!writeWavFile(outputPath, outBuf, outFmt, err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 1;
    }
    std::cout << "Wrote " << outputPath.string() << " (" << stats.numChunks << " chunk(s))\n";
    return 0;
}
