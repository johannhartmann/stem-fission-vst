#include "stem_fission_core/processor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stem_fission {
namespace {

inline int reflectIdx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

void padStereoChunk(const float* srcStereo,
                    std::size_t srcLen,
                    std::size_t targetLen,
                    bool reflectPad,
                    std::vector<float>& dstStereo) {
    dstStereo.assign(2 * targetLen, 0.0f);
    if (srcLen >= targetLen) {
        std::copy(srcStereo, srcStereo + targetLen, dstStereo.begin());
        std::copy(srcStereo + srcLen, srcStereo + srcLen + targetLen, dstStereo.begin() + targetLen);
        return;
    }
    for (int ch = 0; ch < 2; ++ch) {
        const float* s = srcStereo + static_cast<std::size_t>(ch) * srcLen;
        float* d = dstStereo.data() + static_cast<std::size_t>(ch) * targetLen;
        std::copy(s, s + srcLen, d);
        if (reflectPad && srcLen > 1) {
            for (std::size_t i = srcLen; i < targetLen; ++i) {
                d[i] = s[reflectIdx(static_cast<int>(i), static_cast<int>(srcLen))];
            }
        }
    }
}

void packStereoPairToSpecIn(const float* spec0,
                            const float* spec1,
                            std::size_t plane,
                            float* specIn) {
    // spec0/spec1: [re_L, re_R, im_L, im_R] each of length plane
    // specIn (inputs=2, channels=2):
    //   [re_in0_L, re_in0_R, re_in1_L, re_in1_R, im_in0_L, im_in0_R, im_in1_L, im_in1_R]
    std::memcpy(specIn + 0 * plane, spec0 + 0 * plane, 2 * plane * sizeof(float));
    std::memcpy(specIn + 2 * plane, spec1 + 0 * plane, 2 * plane * sizeof(float));
    std::memcpy(specIn + 4 * plane, spec0 + 2 * plane, 2 * plane * sizeof(float));
    std::memcpy(specIn + 6 * plane, spec1 + 2 * plane, 2 * plane * sizeof(float));
}

void extractOutputSpec(const float* allOutSpec,
                       int outputIdx,
                       int outputs,
                       int channels,
                       std::size_t plane,
                       float* dstSpecRI) {
    const std::size_t outChCount = static_cast<std::size_t>(outputs) * channels;
    for (int c = 0; c < channels; ++c) {
        const float* srcRe = allOutSpec + (static_cast<std::size_t>(outputIdx) * channels + c) * plane;
        const float* srcIm = allOutSpec + (outChCount + static_cast<std::size_t>(outputIdx) * channels + c) * plane;
        std::memcpy(dstSpecRI + static_cast<std::size_t>(c) * plane, srcRe, plane * sizeof(float));
        std::memcpy(dstSpecRI + static_cast<std::size_t>(channels + c) * plane, srcIm, plane * sizeof(float));
    }
}

}  // namespace

EngineConfig EngineConfig::fromManifest(const ModelPackManifest& m,
                                        const std::string& stemName,
                                        int hostSr,
                                        int channels) {
    EngineConfig c;
    c.hostSampleRate = hostSr;
    c.channels = std::clamp(channels, 1, 2);
    c.isIterative = m.model.isIterative;
    c.inputs = std::max(1, m.model.inputs);
    c.outputs = std::max(1, m.model.outputs);
    c.passes = m.model.isIterative ? std::max(1, m.model.defaultPasses) : 1;
    c.loudestChannel = m.audio.loudestChannel;
    const int idx = m.stemIndex(stemName);
    c.stemChannelIndex = (idx >= 0) ? idx : 0;
    return c;
}

ChunkedSeparatorEngine::ChunkedSeparatorEngine(EngineConfig cfg)
    : cfg_(cfg),
      encResampler_(constants::kSampleRate, constants::kEncoderSampleRate, ResampleMethod::Hann, 6, 0.99) {
    setConfig(cfg);
}

void ChunkedSeparatorEngine::setConfig(const EngineConfig& cfg) {
    cfg_ = cfg;
    cfg_.channels = std::clamp(cfg_.channels, 1, 2);
    cfg_.passes = cfg_.isIterative ? std::max(1, cfg_.passes) : 1;
    cfg_.inputs = std::max(1, cfg_.inputs);
    cfg_.outputs = std::max(1, cfg_.outputs);
    cfg_.stemChannelIndex = std::clamp(cfg_.stemChannelIndex, 0, cfg_.outputs - 1);
    cfg_.wetMix = std::clamp(cfg_.wetMix, 0.0f, 1.0f);
    if (cfg_.hostSampleRate <= 0) cfg_.hostSampleRate = constants::kSampleRate;
}

double ChunkedSeparatorEngine::tailLengthSeconds() const {
    return (static_cast<double>(constants::kChunkLen) / static_cast<double>(constants::kSampleRate)) +
           std::max(0.0, cfg_.liveInferBudgetSec);
}

std::size_t ChunkedSeparatorEngine::latencySamples() const {
    return static_cast<std::size_t>(std::llround(tailLengthSeconds() * static_cast<double>(cfg_.hostSampleRate)));
}

bool ChunkedSeparatorEngine::processChunk44k(IModelBackend& backend,
                                             const float* inputStereo,
                                             float* outputStereo,
                                             std::string* outError) const {
    constexpr std::size_t N = static_cast<std::size_t>(constants::kChunkLen);
    constexpr int kCh = 2;
    constexpr int kFrames = constants::kSepFrames;
    constexpr int kFreqs = constants::kSepFreqs;
    const std::size_t plane = static_cast<std::size_t>(kFrames) * kFreqs;

    // 1. Encoder front-end: downmix -> 24 kHz Hann resample -> Log-Mel [800, 128]
    const auto mono = downmixStereo(inputStereo, N, cfg_.loudestChannel);
    const auto mono24 = encResampler_.process(mono.data(), 1, N);
    const auto mel = melGen_.compute(mono24.data(), mono24.size());

    // 2. Acquire atomic session transaction (holds session mutex for all passes of this chunk)
    auto tx = backend.beginChunk(mel.data());
    if (!tx) {
        if (outError) *outError = "IModelBackend::beginChunk() failed";
        return false;
    }

    // 3. Separation pass(es)
    const std::size_t maskSize = static_cast<std::size_t>(2 * cfg_.outputs * cfg_.inputs * kCh) * plane;
    std::vector<float> masks(maskSize, 0.0f);

    if (cfg_.isIterative && cfg_.inputs == 2 && cfg_.outputs == 2) {
        // Initialize estimates = mix / 2 for (target, rest)
        std::vector<float> est0(kCh * N), est1(kCh * N);
        for (std::size_t i = 0; i < kCh * N; ++i) {
            const float half = 0.5f * inputStereo[i];
            est0[i] = half;
            est1[i] = half;
        }
        std::vector<float> specIn(static_cast<std::size_t>(2 * cfg_.inputs * kCh) * plane);
        std::vector<float> outAll(static_cast<std::size_t>(2 * cfg_.outputs * kCh) * plane);
        std::vector<float> tmpSpec(static_cast<std::size_t>(2 * kCh) * plane);

        for (int p = 0; p < cfg_.passes; ++p) {
            const auto s0 = stft_.forward(est0.data(), kCh, N);
            const auto s1 = stft_.forward(est1.data(), kCh, N);
            packStereoPairToSpecIn(s0.data(), s1.data(), plane, specIn.data());

            if (!tx->runSeparatorPass(specIn.data(), p, masks.data())) {
                if (outError) *outError = "runSeparatorPass() failed on pass " + std::to_string(p);
                return false;
            }
            applyComplexMask(specIn.data(), masks.data(), cfg_.inputs, cfg_.outputs, kCh, kFrames, kFreqs, outAll.data());

            extractOutputSpec(outAll.data(), 0, cfg_.outputs, kCh, plane, tmpSpec.data());
            est0 = stft_.inverse(tmpSpec.data(), kCh, kFrames, N);
            extractOutputSpec(outAll.data(), 1, cfg_.outputs, kCh, plane, tmpSpec.data());
            est1 = stft_.inverse(tmpSpec.data(), kCh, kFrames, N);

            // Mixture consistency projection: est_o += (mix - (est_0 + est_1)) / 2
            for (std::size_t i = 0; i < kCh * N; ++i) {
                const float err = 0.5f * (inputStereo[i] - (est0[i] + est1[i]));
                est0[i] += err;
                est1[i] += err;
            }
        }
        const auto& chosen = (cfg_.stemChannelIndex == 1) ? est1 : est0;
        std::copy(chosen.begin(), chosen.end(), outputStereo);
    } else {
        // Non-iterative path (v1-Small, dereverb-v1-Large): only reconstruct selected stem (-75% iSTFT on v1-Small!)
        const auto specIn = stft_.forward(inputStereo, kCh, N);
        if (!tx->runSeparatorPass(specIn.data(), 0, masks.data())) {
            if (outError) *outError = "runSeparatorPass() failed";
            return false;
        }
        std::vector<float> outAll(static_cast<std::size_t>(2 * cfg_.outputs * kCh) * plane);
        applyComplexMask(specIn.data(), masks.data(), 1, cfg_.outputs, kCh, kFrames, kFreqs, outAll.data());

        std::vector<float> stemSpec(static_cast<std::size_t>(2 * kCh) * plane);
        extractOutputSpec(outAll.data(), cfg_.stemChannelIndex, cfg_.outputs, kCh, plane, stemSpec.data());
        const auto stemAudio = stft_.inverse(stemSpec.data(), kCh, kFrames, N);
        std::copy(stemAudio.begin(), stemAudio.end(), outputStereo);
    }

    if (cfg_.reverbResidual) {
        for (std::size_t i = 0; i < kCh * N; ++i) {
            outputStereo[i] = inputStereo[i] - outputStereo[i];
        }
    }
    return true;
}

bool ChunkedSeparatorEngine::processOffline(IModelBackend& backend,
                                            const float* inPlanar,
                                            std::size_t numSamples,
                                            float* outPlanar,
                                            const OfflineOptions& opts,
                                            OfflineStats* outStats,
                                            std::string* outError) const {
    if (outStats) *outStats = {};
    if (numSamples == 0) return true;

    // 1. Expand mono -> stereo planar
    std::vector<float> hostStereo(2 * numSamples);
    if (cfg_.channels == 1) {
        std::copy(inPlanar, inPlanar + numSamples, hostStereo.begin());
        std::copy(inPlanar, inPlanar + numSamples, hostStereo.begin() + numSamples);
    } else {
        std::copy(inPlanar, inPlanar + 2 * numSamples, hostStereo.begin());
    }

    // 2. Resample host -> 44.1 kHz (Kaiser) if needed
    std::vector<float> audio44;
    std::size_t len44 = numSamples;
    if (cfg_.hostSampleRate != constants::kSampleRate) {
        SincResampler toCore(cfg_.hostSampleRate, constants::kSampleRate, ResampleMethod::Kaiser, 64, 0.95, 14.77);
        audio44 = toCore.process(hostStereo.data(), 2, numSamples);
        len44 = audio44.size() / 2;
    } else {
        audio44 = std::move(hostStereo);
    }

    // 3. Plan overlapping 8 s chunks / 6 s hop / 2 s fade
    constexpr std::size_t kChunk = static_cast<std::size_t>(constants::kChunkLen);
    constexpr std::size_t kHop = static_cast<std::size_t>(constants::kHopLen);
    constexpr int kFade = constants::kFadeLen;

    std::vector<std::size_t> starts;
    if (len44 <= kChunk) {
        starts.push_back(0);
    } else {
        for (std::size_t pos = 0; pos < len44; pos += kHop) {
            starts.push_back(pos);
            if (pos + kChunk >= len44) break;
        }
    }

    if (outStats) outStats->numChunks = starts.size();
    std::vector<float> wet44(2 * len44, 0.0f);
    std::vector<float> chunkIn(2 * kChunk, 0.0f);
    std::vector<float> chunkOut(2 * kChunk, 0.0f);
    std::vector<float> rawSlice;

    for (std::size_t cIdx = 0; cIdx < starts.size(); ++cIdx) {
        const std::size_t start = starts[cIdx];
        const std::size_t validLen = std::min(kChunk, len44 - start);
        const bool isFirst = (cIdx == 0);
        const bool isLast = (cIdx + 1 == starts.size());

        rawSlice.resize(2 * validLen);
        std::copy(audio44.begin() + start, audio44.begin() + start + validLen, rawSlice.begin());
        std::copy(audio44.begin() + len44 + start,
                  audio44.begin() + len44 + start + validLen,
                  rawSlice.begin() + validLen);

        const bool reflect = opts.edgePad && (validLen > kChunk / 2);
        padStereoChunk(rawSlice.data(), validLen, kChunk, reflect, chunkIn);

        if (!processChunk44k(backend, chunkIn.data(), chunkOut.data(), outError)) {
            return false;
        }

        const auto win = makeFadeWindow(static_cast<int>(validLen), kFade, isFirst, isLast);
        for (std::size_t i = 0; i < validLen; ++i) {
            const float w = win[i];
            wet44[start + i] += chunkOut[i] * w;
            wet44[len44 + start + i] += chunkOut[kChunk + i] * w;
        }

        if (opts.onProgress && !opts.onProgress(cIdx + 1, starts.size())) {
            if (outStats) outStats->cancelled = true;
            return false;
        }
    }

    // 4. Resample 44.1 kHz -> host SR if needed
    std::vector<float> wetHost;
    if (cfg_.hostSampleRate != constants::kSampleRate) {
        SincResampler toHost(constants::kSampleRate, cfg_.hostSampleRate, ResampleMethod::Kaiser, 64, 0.95, 14.77);
        wetHost = toHost.process(wet44.data(), 2, len44);
    } else {
        wetHost = std::move(wet44);
    }
    const std::size_t wetHostLen = wetHost.size() / 2;

    // 5. Dry/wet mix and fold stereo -> mono when configured
    const float wet = cfg_.wetMix;
    const float dry = 1.0f - wet;
    if (cfg_.channels == 1) {
        for (std::size_t i = 0; i < numSamples; ++i) {
            const float wL = (i < wetHostLen) ? wetHost[i] : 0.0f;
            const float wR = (i < wetHostLen) ? wetHost[wetHostLen + i] : 0.0f;
            outPlanar[i] = dry * inPlanar[i] + wet * (0.5f * (wL + wR));
        }
    } else {
        for (std::size_t i = 0; i < numSamples; ++i) {
            const float wL = (i < wetHostLen) ? wetHost[i] : 0.0f;
            const float wR = (i < wetHostLen) ? wetHost[wetHostLen + i] : 0.0f;
            outPlanar[i] = dry * inPlanar[i] + wet * wL;
            outPlanar[numSamples + i] = dry * inPlanar[numSamples + i] + wet * wR;
        }
    }
    return true;
}

}  // namespace stem_fission