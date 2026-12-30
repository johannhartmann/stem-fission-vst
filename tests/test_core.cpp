#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <tuple>
#include <vector>

#include "stem_fission_core/dsp.hpp"
#include "stem_fission_core/manifest.hpp"
#include "stem_fission_core/processor.hpp"
#include "stem_fission_core/sha256.hpp"
#include "stem_fission_core/wav_io.hpp"

using namespace stem_fission;

namespace {

int failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++failures;
    }
}

std::vector<float> readF32(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open " + p.string());
    const auto sz = static_cast<std::size_t>(in.tellg());
    in.seekg(0);
    std::vector<float> v(sz / sizeof(float));
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz));
    return v;
}

double snrDb(const std::vector<float>& ref, const std::vector<float>& est) {
    if (ref.size() != est.size()) {
        std::cerr << "Size mismatch: ref=" << ref.size() << " est=" << est.size() << "\n";
        return -999.0;
    }
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double d = r - est[i];
        num += r * r;
        den += d * d;
    }
    return 10.0 * std::log10(num / (den + 1e-18));
}

void testSha256() {
    const std::string abc = "abc";
    const auto h = Sha256::hashBytes(reinterpret_cast<const std::uint8_t*>(abc.data()), abc.size());
    check(h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256('abc')");
}

void testRealtimePrimitives() {
    SpscRingBuffer rb(8);
    float in[5] = {1, 2, 3, 4, 5}, out[5]{};
    check(rb.push(in, 5) == 5, "ring push");
    check(rb.availableRead() == 5, "ring avail read");
    check(rb.pop(out, 3) == 3 && out[0] == 1 && out[2] == 3, "ring pop");
    check(rb.push(in, 5) == 5, "ring wrap push");
    check(rb.pop(out, 5) == 5 && out[0] == 4 && out[4] == 3, "ring wrap pop");

    DryDelayLine dl;
    dl.prepare(2, 4);
    float din[12] = {1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60};
    float dout[12]{};
    dl.process(din, dout, 6);
    check(dout[0] == 0 && dout[3] == 0 && dout[4] == 1 && dout[5] == 2, "delay line L");
    check(dout[6] == 0 && dout[9] == 0 && dout[10] == 10 && dout[11] == 20, "delay line R");

    // Fade window edge cases
    const auto wMid = makeFadeWindow(100, 20, false, false);
    check(wMid.front() == 0.0f && wMid.back() == 0.0f && wMid[50] == 1.0f, "fade window mid");
    const auto wFirst = makeFadeWindow(100, 20, true, false);
    check(wFirst.front() == 1.0f && wFirst.back() == 0.0f, "fade window first");
    const auto wShort = makeFadeWindow(10, 20, false, false);
    check(wShort.size() == 10 && wShort.front() == 0.0f, "fade window length < fadeSamples");

    // Stereo downmix (average vs loudest channel)
    const float stereo[8] = {0.1f, 0.1f, 0.1f, 0.1f, 0.5f, 0.5f, 0.5f, 0.5f};
    const auto dAvg = downmixStereo(stereo, 4, false);
    const auto dLoud = downmixStereo(stereo, 4, true);
    check(std::abs(dAvg[0] - 0.3f) < 1e-6f, "downmix average");
    check(std::abs(dLoud[0] - 0.5f) < 1e-6f, "downmix loudest channel");
}

class MockIdentityTransaction final : public ISessionTransaction {
public:
    MockIdentityTransaction(int inputs, int outputs, int targetOut, int* callCounter)
        : inputs_(inputs), outputs_(outputs), targetOut_(targetOut), callCounter_(callCounter) {}
    bool runSeparatorPass(const float*, int, float* masksOut) override {
        if (callCounter_) ++(*callCounter_);
        constexpr int kCh = 2;
        const std::size_t plane = static_cast<std::size_t>(constants::kSepFrames) * constants::kSepFreqs;
        const std::size_t total = static_cast<std::size_t>(outputs_) * inputs_ * kCh;
        std::fill(masksOut, masksOut + 2 * total * plane, 0.0f);
        if (inputs_ == 2 && outputs_ == 2) {
            // Identity for both streams: out0 <- in0, out1 <- in1
            for (int o = 0; o < 2; ++o) {
                for (int c = 0; c < kCh; ++c) {
                    const std::size_t mIdx = (static_cast<std::size_t>(o) * inputs_ + o) * kCh + c;
                    std::fill(masksOut + mIdx * plane, masksOut + (mIdx + 1) * plane, 1.0f);
                }
            }
        } else {
            // Non-iterative identity on targetOut_
            for (int c = 0; c < kCh; ++c) {
                const std::size_t mIdx = (static_cast<std::size_t>(targetOut_) * inputs_ + 0) * kCh + c;
                std::fill(masksOut + mIdx * plane, masksOut + (mIdx + 1) * plane, 1.0f);
            }
        }
        return true;
    }
private:
    int inputs_, outputs_, targetOut_;
    int* callCounter_;
};

class MockIdentityBackend final : public IModelBackend {
public:
    MockIdentityBackend(int inputs, int outputs, int targetOut = 0)
        : inputs_(inputs), outputs_(outputs), targetOut_(targetOut) {}
    int passCalls = 0;
    BackendCaps capabilities() const override { return {"MockIdentity", "fp32", 0}; }
    bool load(const ModelPackManifest&, const std::filesystem::path&,
              const ModelPackManifest&, const std::filesystem::path&) override { return true; }
    void unload() override {}
    std::unique_ptr<ISessionTransaction> beginChunk(const float*) override {
        return std::make_unique<MockIdentityTransaction>(inputs_, outputs_, targetOut_, &passCalls);
    }
private:
    int inputs_, outputs_, targetOut_;
};

std::vector<float> makeTestStereo(std::size_t frames, int sr) {
    std::vector<float> x(2 * frames);
    for (std::size_t i = 0; i < frames; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sr);
        x[i] = static_cast<float>(0.4 * std::sin(2.0 * 3.14159265358979 * 220.0 * t));
        x[frames + i] = static_cast<float>(0.3 * std::sin(2.0 * 3.14159265358979 * 330.0 * t));
    }
    return x;
}

void testProcessorAndWav() {
    // 1. Latency / tail reporting
    EngineConfig latCfg;
    latCfg.hostSampleRate = 48000;
    latCfg.liveInferBudgetSec = 6.0;
    ChunkedSeparatorEngine latEng(latCfg);
    check(std::abs(latEng.tailLengthSeconds() - 14.0) < 1e-9, "Standard-Live tail == 14.0 s");
    check(latEng.latencySamples() == 672000, "Standard-Live PDC == 672000 @ 48 kHz");

    // 2. Short chunk (1000 samples, zero-pad + trim) + non-iterative stem index 3 (v1-Small vocals)
    {
        EngineConfig cfg;
        cfg.hostSampleRate = 44100;
        cfg.channels = 2;
        cfg.isIterative = false;
        cfg.inputs = 1;
        cfg.outputs = 4;
        cfg.stemChannelIndex = 3;
        MockIdentityBackend backend(1, 4, 3);
        ChunkedSeparatorEngine eng(cfg);
        const auto in = makeTestStereo(1000, 44100);
        std::vector<float> out(in.size(), 0.0f);
        OfflineStats st;
        std::string err;
        check(eng.processOffline(backend, in.data(), 1000, out.data(), {}, &st, &err), ("short chunk: " + err).c_str());
        check(st.numChunks == 1 && backend.passCalls == 1, "short chunk count");
        check(snrDb(in, out) > 100.0, "short chunk identity SNR > 100 dB");
    }

    // 3. Multi-chunk overlap-add (10 s = 441000 samples -> 2 chunks with 2 s linear crossfade)
    {
        EngineConfig cfg;
        cfg.hostSampleRate = 44100;
        cfg.channels = 2;
        cfg.isIterative = false;
        cfg.inputs = 1;
        cfg.outputs = 1;
        cfg.stemChannelIndex = 0;
        MockIdentityBackend backend(1, 1, 0);
        ChunkedSeparatorEngine eng(cfg);
        const std::size_t len = 10 * 44100;
        const auto in = makeTestStereo(len, 44100);
        std::vector<float> out(in.size(), 0.0f);
        OfflineStats st;
        std::size_t progressCalls = 0;
        OfflineOptions opts;
        opts.onProgress = [&](std::size_t, std::size_t) { ++progressCalls; return true; };
        check(eng.processOffline(backend, in.data(), len, out.data(), opts, &st), "multi-chunk offline");
        check(st.numChunks == 2 && progressCalls == 2, "multi-chunk count == 2");
        const double s = snrDb(in, out);
        std::cout << "  Engine 10s OLA identity:     SNR = " << s << " dB\n";
        check(s > 100.0, "multi-chunk OLA identity SNR > 100 dB");
    }

    // 4. Iterative 3-pass v1-Large-style path + mixture consistency (mix/2 -> identity -> mix/2)
    {
        EngineConfig cfg;
        cfg.hostSampleRate = 44100;
        cfg.channels = 2;
        cfg.isIterative = true;
        cfg.inputs = 2;
        cfg.outputs = 2;
        cfg.passes = 3;
        cfg.stemChannelIndex = 0;
        MockIdentityBackend backend(2, 2, 0);
        ChunkedSeparatorEngine eng(cfg);
        const std::size_t len = 132423;
        const auto in = makeTestStereo(len, 44100);
        std::vector<float> expected(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) expected[i] = 0.5f * in[i];
        std::vector<float> out(in.size(), 0.0f);
        check(eng.processOffline(backend, in.data(), len, out.data()), "iterative 3-pass offline");
        check(backend.passCalls == 3, "iterative 3-pass executed exactly 3 passes");
        check(snrDb(expected, out) > 100.0, "iterative 3-pass consistency SNR > 100 dB");
    }

    // 5. Cooperative cancellation on multi-chunk job
    {
        EngineConfig cfg;
        cfg.inputs = 1; cfg.outputs = 1;
        MockIdentityBackend backend(1, 1, 0);
        ChunkedSeparatorEngine eng(cfg);
        const auto in = makeTestStereo(10 * 44100, 44100);
        std::vector<float> out(in.size(), 0.0f);
        OfflineOptions opts;
        opts.onProgress = [](std::size_t done, std::size_t) { return done < 1; };
        OfflineStats st;
        const bool ok = eng.processOffline(backend, in.data(), 10 * 44100, out.data(), opts, &st);
        check(!ok && st.cancelled && backend.passCalls == 1, "offline cancellation stops after chunk 1");
    }

    // 6. Non-44.1 kHz host SR (48 kHz mono) round-trip
    {
        EngineConfig cfg;
        cfg.hostSampleRate = 48000;
        cfg.channels = 1;
        cfg.inputs = 1;
        cfg.outputs = 1;
        MockIdentityBackend backend(1, 1, 0);
        ChunkedSeparatorEngine eng(cfg);
        std::vector<float> in(24000);
        for (std::size_t i = 0; i < in.size(); ++i) {
            in[i] = static_cast<float>(0.3 * std::sin(2.0 * 3.14159265358979 * 440.0 * static_cast<double>(i) / 48000.0));
        }
        std::vector<float> out(in.size(), 0.0f);
        check(eng.processOffline(backend, in.data(), in.size(), out.data()), "48 kHz mono offline");
        // Ignore tiny boundary edge samples of Kaiser resample round-trip
        std::vector<float> inMid(in.begin() + 200, in.end() - 200);
        std::vector<float> outMid(out.begin() + 200, out.end() - 200);
        const double s48 = snrDb(inMid, outMid);
        std::cout << "  Engine 48kHz mono roundtrip: SNR = " << s48 << " dB\n";
        check(s48 > 65.0, "48 kHz mono round-trip SNR > 65 dB");
    }

    // 7. WAV I/O round-trip (16-bit, 24-bit, 32-bit float)
    {
        const auto tmpDir = std::filesystem::temp_directory_path();
        AudioBuffer orig;
        orig.sampleRate = 48000;
        orig.channels = 2;
        orig.frames = 1024;
        orig.data = makeTestStereo(orig.frames, orig.sampleRate);
        std::string err;

        for (const auto& [fmt, ext, minSnr] : std::vector<std::tuple<WavFormat, const char*, double>>{
                 {WavFormat::Pcm16, "16", 80.0},
                 {WavFormat::Pcm24, "24", 125.0},
                 {WavFormat::Float32, "f32", 140.0},
             }) {
            const auto p = tmpDir / (std::string("stem_fission_test_") + ext + ".wav");
            check(writeWavFile(p, orig, fmt, err), ("writeWav " + std::string(ext) + ": " + err).c_str());
            AudioBuffer back;
            check(readWavFile(p, back, err), ("readWav " + std::string(ext) + ": " + err).c_str());
            check(back.sampleRate == 48000 && back.channels == 2 && back.frames == 1024, "wav header match");
            check(snrDb(orig.data, back.data) > minSnr, "wav round-trip SNR");
            std::filesystem::remove(p);
        }
    }
}

void testManifestAndGold(const std::filesystem::path& goldDir) {
    // Test manifest loader on sibling packs if present
    const auto packsRoot = goldDir.parent_path();
    const auto smallPackDir = packsRoot / "v1-small-fp16";
    if (std::filesystem::is_regular_file(smallPackDir / "manifest.json")) {
        ModelPackManifest m;
        std::string err;
        check(loadManifest(smallPackDir / "manifest.json", m, err), ("loadManifest v1-small: " + err).c_str());
        check(m.schemaVersion == 1 && m.packRole == "combined", "v1-small role/version");
        check(m.stemIndex("drums") == 0 && m.stemIndex("bass") == 1 &&
              m.stemIndex("other") == 2 && m.stemIndex("vocals") == 3, "v1-Small stem channel order");
        std::cout << "[OK] Loaded manifest: " << m.packId << " (" << m.files.size() << " files)\n";
    }
    const auto encPackDir = packsRoot / "v1-large-encoder-fp16";
    if (std::filesystem::is_regular_file(encPackDir / "manifest.json")) {
        ModelPackManifest m;
        std::string err;
        check(loadManifest(encPackDir / "manifest.json", m, err), ("loadManifest encoder: " + err).c_str());
        check(m.schemaVersion == 1 && m.packRole == "encoder", "encoder role/version");
        std::cout << "[OK] Loaded manifest: " << m.packId << " (" << m.files.size() << " files)\n";
    }
    const auto sepPackDir = packsRoot / "v1-large-sep-vocals-fp16";
    if (std::filesystem::is_regular_file(sepPackDir / "manifest.json")) {
        ModelPackManifest m;
        std::string err;
        check(loadManifest(sepPackDir / "manifest.json", m, err), ("loadManifest sep-vocals: " + err).c_str());
        check(m.schemaVersion == 1 && m.packRole == "separator" && m.model.isIterative &&
              !m.requiresEncoderPackId.empty() && m.stemIndex("vocals") == 0, "sep-vocals role/iterative/req");
        check(verifyPackFiles(sepPackDir, m, err), ("verifyPackFiles sep-vocals: " + err).c_str());
        std::cout << "[OK] Loaded + SHA-256 verified manifest: " << m.packId << " (" << m.files.size() << " files)\n";
    }

    // Gold vector DSP parity checks (Gate: >= 70 dB SNR)
    const auto input44 = readF32(goldDir / "input_44k1.f32");
    const auto mono24Ref = readF32(goldDir / "mono_24k.f32");
    const auto melRef = readF32(goldDir / "log_mel.f32");
    const auto h48In = readF32(goldDir / "host_48000_in.f32");
    const auto h48OutRef = readF32(goldDir / "host_48000_to_44k1.f32");
    const auto h96In = readF32(goldDir / "host_96000_in.f32");
    const auto h96OutRef = readF32(goldDir / "host_96000_to_44k1.f32");
    const auto specRef = readF32(goldDir / "sep_spec_in.f32");
    const auto istftRef = readF32(goldDir / "sep_istft_identity.f32");

    const auto mono = downmixStereo(input44.data(), constants::kChunkLen, false);
    SincResampler resEnc(44100, 24000, ResampleMethod::Hann, 6, 0.99);
    const auto mono24 = resEnc.process(mono.data(), 1, mono.size());
    const double snr24 = snrDb(mono24Ref, mono24);
    std::cout << "  Resample 44.1->24k (Hann):   SNR = " << snr24 << " dB\n";
    check(snr24 >= 70.0, "44.1->24k Hann resample >= 70 dB");

    LogMelSpectrogram melGen;
    const auto mel = melGen.compute(mono24.data(), mono24.size());
    const double snrMel = snrDb(melRef, mel);
    std::cout << "  Log-Mel (1024/240, Slaney):  SNR = " << snrMel << " dB\n";
    check(snrMel >= 70.0, "Log-Mel >= 70 dB");

    SincResampler res48(48000, 44100, ResampleMethod::Kaiser, 64, 0.95, 14.77);
    const auto r48 = res48.process(h48In.data(), 2, 48000);
    const double snr48 = snrDb(h48OutRef, r48);
    std::cout << "  Resample 48->44.1k (Kaiser): SNR = " << snr48 << " dB\n";
    check(snr48 >= 70.0, "48->44.1k Kaiser resample >= 70 dB");

    SincResampler res96(96000, 44100, ResampleMethod::Kaiser, 64, 0.95, 14.77);
    const auto r96 = res96.process(h96In.data(), 2, 96000);
    const double snr96 = snrDb(h96OutRef, r96);
    std::cout << "  Resample 96->44.1k (Kaiser): SNR = " << snr96 << " dB\n";
    check(snr96 >= 70.0, "96->44.1k Kaiser resample >= 70 dB");

    SeparatorStft stft;
    const auto spec = stft.forward(input44.data(), 2, constants::kChunkLen);
    const double snrSpec = snrDb(specRef, spec);
    std::cout << "  Separator STFT (2048/441):   SNR = " << snrSpec << " dB\n";
    check(snrSpec >= 70.0, "Separator STFT >= 70 dB");

    const auto recon = stft.inverse(spec.data(), 2, constants::kSepFrames, constants::kChunkLen);
    const double snrIstft = snrDb(istftRef, recon);
    std::cout << "  Separator iSTFT identity:    SNR = " << snrIstft << " dB\n";
    check(snrIstft >= 70.0, "Separator iSTFT >= 70 dB");

    // Check complex mask identity (mask = 1 + 0i)
    const std::size_t plane = static_cast<std::size_t>(constants::kSepFrames) * constants::kSepFreqs;
    std::vector<float> masks(4 * plane, 0.0f), outSpec(4 * plane, 0.0f);
    std::fill(masks.begin(), masks.begin() + 2 * plane, 1.0f);  // re = 1, im = 0
    applyComplexMask(spec.data(), masks.data(), 1, 1, 2, constants::kSepFrames, constants::kSepFreqs, outSpec.data());
    check(snrDb(spec, outSpec) > 120.0, "complex mask identity");
}

}  // namespace

int main(int argc, char** argv) {
    testSha256();
    testRealtimePrimitives();
    testProcessorAndWav();
    if (argc >= 2) {
        testManifestAndGold(argv[1]);
    }
    if (failures == 0) {
        std::cout << "ALL TESTS PASSED\n";
        return 0;
    }
    std::cerr << failures << " test(s) FAILED\n";
    return 1;
}
