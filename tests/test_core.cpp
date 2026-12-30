#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "stem_fission_core/dsp.hpp"
#include "stem_fission_core/manifest.hpp"
#include "stem_fission_core/sha256.hpp"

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
