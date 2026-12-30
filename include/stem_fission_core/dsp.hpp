#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace stem_fission {

namespace constants {
inline constexpr int kSampleRate = 44100;
inline constexpr int kEncoderSampleRate = 24000;
inline constexpr int kChunkLen = 8 * kSampleRate;      // 352800
inline constexpr int kHopLen = 6 * kSampleRate;        // 264600
inline constexpr int kFadeLen = 2 * kSampleRate;       // 88200
inline constexpr int kEncNFft = 1024;
inline constexpr int kEncHop = 240;
inline constexpr int kEncNMels = 128;
inline constexpr int kEncMelFrames = 800;
inline constexpr int kEncSteps = 200;
inline constexpr int kEncStepLen = 960;
inline constexpr double kMelMean = -4.089994845986366;
inline constexpr double kMelStd = 2.0242277159094813;
inline constexpr int kSepNFft = 2048;
inline constexpr int kSepHop = 441;
inline constexpr int kSepFreqs = kSepNFft / 2 + 1;     // 1025
inline constexpr int kSepFrames = kChunkLen / kSepHop + 1;  // 801
}  // namespace constants

enum class ResampleMethod {
    Hann,    // torchaudio default (used by AudioEncoder: width=6, rolloff=0.99)
    Kaiser,  // used by StemSeparator host resampling (width=64, rolloff=0.95, beta=14.77)
};

// Matches torchaudio.functional.resample exactly (gcd-reduced polyphase FIR).
class SincResampler {
public:
    SincResampler(int origFreq,
                  int newFreq,
                  ResampleMethod method = ResampleMethod::Kaiser,
                  int lowpassFilterWidth = 64,
                  double rolloff = 0.95,
                  double beta = 14.77);

    // Input/output shape: [channels, samples] planar float32.
    std::vector<float> process(const float* input, int channels, std::size_t numSamples) const;
    std::size_t outputLength(std::size_t numSamples) const;

private:
    int origFreq_ = 0;
    int newFreq_ = 0;
    int gcdOrig_ = 0;
    int gcdNew_ = 0;
    int width_ = 0;
    int kernelCols_ = 0;
    std::vector<float> kernel_;  // [gcdNew_, kernelCols_]
};

// In-place radix-2 Cooley-Tukey complex FFT (power-of-two size N).
class Radix2Fft {
public:
    explicit Radix2Fft(int size);
    int size() const { return n_; }
    void forward(float* re, float* im) const;
    void inverse(float* re, float* im) const;  // normalized by 1/N

private:
    int n_ = 0;
    int logN_ = 0;
    std::vector<int> bitRev_;
    std::vector<float> cos_;
    std::vector<float> sin_;
};

// Matches stem_fission.encoder.log_mel_spectrogram exactly.
class LogMelSpectrogram {
public:
    LogMelSpectrogram();

    // mono24k: [samples] at 24000 Hz (192000 for an 8 s chunk)
    // Output: [800 * 128] row-major [frames, mels]
    std::vector<float> compute(const float* mono24k, std::size_t numSamples) const;

private:
    Radix2Fft fft_;
    std::vector<float> window_;     // [1024]
    std::vector<float> melFilter_;  // [513, 128] Slaney-normalized
};

// Matches stem_fission.separator STFT / iSTFT (center=True, reflect pad, Hann window).
class SeparatorStft {
public:
    SeparatorStft();

    // audio: [channels, numSamples] planar float32 (2 x 352800 for stereo 8 s chunk)
    // out:   [2 * channels, frames, 1025] planar: [re_ch0..re_chC, im_ch0..im_chC]
    std::vector<float> forward(const float* audio, int channels, std::size_t numSamples) const;

    // specRI: [2 * channels, frames, 1025] planar -> [channels, targetLength] planar float32
    std::vector<float> inverse(const float* specRI,
                               int channels,
                               int frames,
                               std::size_t targetLength) const;

private:
    Radix2Fft fft_;
    std::vector<float> window_;  // [2048]
};

// Applies complex mask for one separator pass and accumulates into output spectrogram.
// specInRI:  [2 * inputs * channels, frames, freqs]
// masksRI:   [2 * outputs * inputs * channels, frames, freqs]
// outSpecRI: [2 * outputs * channels, frames, freqs]
void applyComplexMask(const float* specInRI,
                      const float* masksRI,
                      int inputs,
                      int outputs,
                      int channels,
                      int frames,
                      int freqs,
                      float* outSpecRI);

// Linear fade-in / fade-out chunk window matching StemSeparator._window().
std::vector<float> makeFadeWindow(int length, int fadeSamples, bool first, bool last);

// Downmix stereo [2, N] -> mono [N]: mean(L, R) or loudest channel (for dereverb).
std::vector<float> downmixStereo(const float* stereoPlanar, std::size_t numSamples, bool loudestChannel);

// Lock-free single-producer single-consumer ring buffer for real-time audio thread <-> worker.
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(std::size_t capacitySamples);

    std::size_t capacity() const { return cap_; }
    std::size_t availableRead() const;
    std::size_t availableWrite() const;
    std::size_t push(const float* data, std::size_t count);
    std::size_t pop(float* data, std::size_t count);
    void clear();

private:
    std::size_t cap_ = 0;
    std::vector<float> buf_;
    std::atomic<std::size_t> head_{0};
    std::atomic<std::size_t> tail_{0};
};

// Fixed-capacity delay line to keep Dry signal strictly phase-aligned with PDC latency.
class DryDelayLine {
public:
    void prepare(int channels, std::size_t delaySamples);
    void reset();
    void process(const float* inPlanar, float* outPlanar, std::size_t numSamples);
    std::size_t delaySamples() const { return delay_; }

private:
    int channels_ = 0;
    std::size_t delay_ = 0;
    std::size_t pos_ = 0;
    std::vector<float> buf_;
};

}  // namespace stem_fission
