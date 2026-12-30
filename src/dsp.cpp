#include "stem_fission_core/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace stem_fission {
namespace {

inline constexpr double kPi = 3.14159265358979323846;

double besselI0(double x) {
    double sum = 1.0;
    double term = 1.0;
    const double y = 0.25 * x * x;
    for (int k = 1; k < 40; ++k) {
        term *= y / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

std::vector<float> makePeriodicHann(int n) {
    std::vector<float> w(n);
    for (int i = 0; i < n; ++i) {
        w[i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n))));
    }
    return w;
}

double hzToMelSlaney(double freq) {
    constexpr double fMin = 0.0;
    constexpr double fSp = 200.0 / 3.0;
    constexpr double minLogHz = 1000.0;
    const double minLogMel = (minLogHz - fMin) / fSp;
    const double logstep = std::log(6.4) / 27.0;
    if (freq >= minLogHz) {
        return minLogMel + std::log(freq / minLogHz) / logstep;
    }
    return (freq - fMin) / fSp;
}

double melToHzSlaney(double mel) {
    constexpr double fMin = 0.0;
    constexpr double fSp = 200.0 / 3.0;
    constexpr double minLogHz = 1000.0;
    const double minLogMel = (minLogHz - fMin) / fSp;
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= minLogMel) {
        return minLogHz * std::exp(logstep * (mel - minLogMel));
    }
    return fMin + fSp * mel;
}

std::vector<float> makeSlaneyMelFilterbank(int nFreqs, double fMin, double fMax, int nMels, int sampleRate) {
    std::vector<double> allFreqs(nFreqs);
    for (int i = 0; i < nFreqs; ++i) {
        allFreqs[i] = (static_cast<double>(sampleRate) / 2.0) * static_cast<double>(i) / static_cast<double>(nFreqs - 1);
    }
    const double mMin = hzToMelSlaney(fMin);
    const double mMax = hzToMelSlaney(fMax);
    std::vector<double> fPts(nMels + 2);
    for (int i = 0; i < nMels + 2; ++i) {
        const double m = mMin + (mMax - mMin) * static_cast<double>(i) / static_cast<double>(nMels + 1);
        fPts[i] = melToHzSlaney(m);
    }
    std::vector<float> fb(static_cast<std::size_t>(nFreqs) * nMels, 0.0f);
    for (int m = 0; m < nMels; ++m) {
        const double fLeft = fPts[m];
        const double fCenter = fPts[m + 1];
        const double fRight = fPts[m + 2];
        const double downDen = fCenter - fLeft;
        const double upDen = fRight - fCenter;
        const double enorm = 2.0 / (fRight - fLeft);
        for (int k = 0; k < nFreqs; ++k) {
            const double down = (allFreqs[k] - fLeft) / downDen;
            const double up = (fRight - allFreqs[k]) / upDen;
            const double val = std::max(0.0, std::min(down, up)) * enorm;
            fb[static_cast<std::size_t>(k) * nMels + m] = static_cast<float>(val);
        }
    }
    return fb;
}

inline int reflectIndex(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

}  // namespace

// ---- SincResampler ----
SincResampler::SincResampler(int origFreq,
                             int newFreq,
                             ResampleMethod method,
                             int lowpassFilterWidth,
                             double rolloff,
                             double beta)
    : origFreq_(origFreq), newFreq_(newFreq) {
    if (origFreq <= 0 || newFreq <= 0) {
        throw std::invalid_argument("Sample rates must be positive");
    }
    const int g = std::gcd(origFreq, newFreq);
    gcdOrig_ = origFreq / g;
    gcdNew_ = newFreq / g;

    const double baseFreq = std::min(static_cast<double>(gcdOrig_), static_cast<double>(gcdNew_)) * rolloff;
    width_ = static_cast<int>(std::ceil(static_cast<double>(lowpassFilterWidth) * static_cast<double>(gcdOrig_) / baseFreq));
    kernelCols_ = 2 * width_ + gcdOrig_;
    kernel_.assign(static_cast<std::size_t>(gcdNew_) * kernelCols_, 0.0f);

    const double invOrig = 1.0 / static_cast<double>(gcdOrig_);
    const double invNew = 1.0 / static_cast<double>(gcdNew_);
    const double scale = baseFreq / static_cast<double>(gcdOrig_);
    const double i0Beta = (method == ResampleMethod::Kaiser) ? besselI0(beta) : 1.0;

    for (int phase = 0; phase < gcdNew_; ++phase) {
        const double phaseShift = static_cast<double>(phase) * invNew;
        for (int j = 0; j < kernelCols_; ++j) {
            const int idx = -width_ + j;
            const double tRaw = (-static_cast<double>(idx) * invOrig + phaseShift) * baseFreq;
            const double tClamped = std::max(-static_cast<double>(lowpassFilterWidth),
                                             std::min(static_cast<double>(lowpassFilterWidth), tRaw));
            double win = 0.0;
            if (method == ResampleMethod::Hann) {
                const double c = std::cos(tClamped * (kPi / static_cast<double>(lowpassFilterWidth) / 2.0));
                win = c * c;
            } else {
                const double ratio = tClamped / static_cast<double>(lowpassFilterWidth);
                const double arg = 1.0 - ratio * ratio;
                win = (arg <= 0.0) ? 0.0 : (besselI0(beta * std::sqrt(arg)) / i0Beta);
            }
            const double x = tRaw * kPi;
            const double sinc = (std::abs(x) < 1e-12) ? 1.0 : (std::sin(x) / x);
            kernel_[static_cast<std::size_t>(phase) * kernelCols_ + j] = static_cast<float>(sinc * win * scale);
        }
    }
}

std::size_t SincResampler::outputLength(std::size_t numSamples) const {
    if (origFreq_ == newFreq_) return numSamples;
    return static_cast<std::size_t>(
        std::ceil(static_cast<double>(gcdNew_) * static_cast<double>(numSamples) / static_cast<double>(gcdOrig_)));
}

std::vector<float> SincResampler::process(const float* input, int channels, std::size_t numSamples) const {
    if (origFreq_ == newFreq_) {
        return std::vector<float>(input, input + static_cast<std::size_t>(channels) * numSamples);
    }
    const std::size_t outLen = outputLength(numSamples);
    const std::size_t padLeft = static_cast<std::size_t>(width_);
    const std::size_t padRight = static_cast<std::size_t>(width_ + gcdOrig_);
    const std::size_t paddedLen = numSamples + padLeft + padRight;
    std::vector<float> out(static_cast<std::size_t>(channels) * outLen, 0.0f);
    std::vector<float> padded(paddedLen, 0.0f);

    const std::size_t numBlocks = (outLen + static_cast<std::size_t>(gcdNew_) - 1) / static_cast<std::size_t>(gcdNew_);
    for (int ch = 0; ch < channels; ++ch) {
        std::fill(padded.begin(), padded.end(), 0.0f);
        std::copy(input + static_cast<std::size_t>(ch) * numSamples,
                  input + static_cast<std::size_t>(ch + 1) * numSamples,
                  padded.begin() + static_cast<std::ptrdiff_t>(padLeft));
        float* dst = out.data() + static_cast<std::size_t>(ch) * outLen;
        for (std::size_t b = 0; b < numBlocks; ++b) {
            const std::size_t inStart = b * static_cast<std::size_t>(gcdOrig_);
            for (int p = 0; p < gcdNew_; ++p) {
                const std::size_t oIdx = b * static_cast<std::size_t>(gcdNew_) + static_cast<std::size_t>(p);
                if (oIdx >= outLen) break;
                const float* kRow = kernel_.data() + static_cast<std::size_t>(p) * kernelCols_;
                const float* xRow = padded.data() + inStart;
                double acc = 0.0;
                for (int j = 0; j < kernelCols_; ++j) {
                    acc += static_cast<double>(xRow[j]) * static_cast<double>(kRow[j]);
                }
                dst[oIdx] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

// ---- Radix2Fft ----
Radix2Fft::Radix2Fft(int size) : n_(size) {
    if (size <= 0 || (size & (size - 1)) != 0) {
        throw std::invalid_argument("Radix2Fft size must be a power of two");
    }
    while ((1 << logN_) < n_) ++logN_;
    bitRev_.resize(n_);
    for (int i = 0; i < n_; ++i) {
        int r = 0;
        for (int b = 0; b < logN_; ++b) {
            r = (r << 1) | ((i >> b) & 1);
        }
        bitRev_[i] = r;
    }
    cos_.resize(n_ / 2);
    sin_.resize(n_ / 2);
    for (int i = 0; i < n_ / 2; ++i) {
        const double ang = -2.0 * kPi * static_cast<double>(i) / static_cast<double>(n_);
        cos_[i] = static_cast<float>(std::cos(ang));
        sin_[i] = static_cast<float>(std::sin(ang));
    }
}

void Radix2Fft::forward(float* re, float* im) const {
    for (int i = 0; i < n_; ++i) {
        const int j = bitRev_[i];
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n_; len <<= 1) {
        const int half = len >> 1;
        const int step = n_ / len;
        for (int i = 0; i < n_; i += len) {
            for (int k = 0; k < half; ++k) {
                const float wr = cos_[k * step];
                const float wi = sin_[k * step];
                const int u = i + k;
                const int v = u + half;
                const float tr = wr * re[v] - wi * im[v];
                const float ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }
}

void Radix2Fft::inverse(float* re, float* im) const {
    for (int i = 0; i < n_; ++i) im[i] = -im[i];
    forward(re, im);
    const float inv = 1.0f / static_cast<float>(n_);
    for (int i = 0; i < n_; ++i) {
        re[i] *= inv;
        im[i] = -im[i] * inv;
    }
}

// ---- LogMelSpectrogram ----
LogMelSpectrogram::LogMelSpectrogram()
    : fft_(constants::kEncNFft),
      window_(makePeriodicHann(constants::kEncNFft)),
      melFilter_(makeSlaneyMelFilterbank(constants::kEncNFft / 2 + 1, 0.0,
                                         constants::kEncoderSampleRate / 2.0,
                                         constants::kEncNMels, constants::kEncoderSampleRate)) {}

std::vector<float> LogMelSpectrogram::compute(const float* mono24k, std::size_t numSamples) const {
    const int nFft = constants::kEncNFft;
    const int hop = constants::kEncHop;
    const int nFreqs = nFft / 2 + 1;
    const int nMels = constants::kEncNMels;
    const int pad = (nFft - hop) / 2;  // 392

    const std::size_t paddedLen = numSamples + 2 * static_cast<std::size_t>(pad);
    std::vector<float> padded(paddedLen);
    for (std::size_t i = 0; i < paddedLen; ++i) {
        const int idx = reflectIndex(static_cast<int>(i) - pad, static_cast<int>(numSamples));
        padded[i] = mono24k[idx];
    }

    const int nFrames = static_cast<int>((paddedLen - static_cast<std::size_t>(nFft)) / static_cast<std::size_t>(hop) + 1);
    std::vector<float> out(static_cast<std::size_t>(nFrames) * nMels, 0.0f);
    std::vector<float> re(nFft), im(nFft), mag(nFreqs);

    for (int f = 0; f < nFrames; ++f) {
        const float* src = padded.data() + static_cast<std::size_t>(f) * hop;
        for (int i = 0; i < nFft; ++i) {
            re[i] = src[i] * window_[i];
            im[i] = 0.0f;
        }
        fft_.forward(re.data(), im.data());
        for (int k = 0; k < nFreqs; ++k) {
            mag[k] = std::sqrt(re[k] * re[k] + im[k] * im[k] + 1e-9f);
        }
        float* dst = out.data() + static_cast<std::size_t>(f) * nMels;
        for (int m = 0; m < nMels; ++m) {
            double sum = 0.0;
            for (int k = 0; k < nFreqs; ++k) {
                sum += static_cast<double>(mag[k]) * static_cast<double>(melFilter_[static_cast<std::size_t>(k) * nMels + m]);
            }
            const double val = std::log(std::max(sum, 1e-5));
            dst[m] = static_cast<float>((val - constants::kMelMean) / constants::kMelStd);
        }
    }
    return out;
}

// ---- SeparatorStft ----
SeparatorStft::SeparatorStft()
    : fft_(constants::kSepNFft),
      window_(makePeriodicHann(constants::kSepNFft)) {}

std::vector<float> SeparatorStft::forward(const float* audio, int channels, std::size_t numSamples) const {
    const int nFft = constants::kSepNFft;
    const int hop = constants::kSepHop;
    const int nFreqs = constants::kSepFreqs;
    const int pad = nFft / 2;  // 1024 (center=True)
    const int nFrames = static_cast<int>(numSamples / static_cast<std::size_t>(hop) + 1);
    const std::size_t strideF = static_cast<std::size_t>(nFrames) * nFreqs;

    // Layout: [re_ch0..re_ch(C-1), im_ch0..im_ch(C-1), frames, freqs]
    std::vector<float> out(static_cast<std::size_t>(2 * channels) * strideF, 0.0f);
    std::vector<float> padded(numSamples + 2 * static_cast<std::size_t>(pad));
    std::vector<float> re(nFft), im(nFft);

    for (int ch = 0; ch < channels; ++ch) {
        const float* srcCh = audio + static_cast<std::size_t>(ch) * numSamples;
        for (std::size_t i = 0; i < padded.size(); ++i) {
            padded[i] = srcCh[reflectIndex(static_cast<int>(i) - pad, static_cast<int>(numSamples))];
        }
        float* dstRe = out.data() + static_cast<std::size_t>(ch) * strideF;
        float* dstIm = out.data() + static_cast<std::size_t>(channels + ch) * strideF;
        for (int f = 0; f < nFrames; ++f) {
            const float* frame = padded.data() + static_cast<std::size_t>(f) * hop;
            for (int i = 0; i < nFft; ++i) {
                re[i] = frame[i] * window_[i];
                im[i] = 0.0f;
            }
            fft_.forward(re.data(), im.data());
            for (int k = 0; k < nFreqs; ++k) {
                dstRe[static_cast<std::size_t>(f) * nFreqs + k] = re[k];
                dstIm[static_cast<std::size_t>(f) * nFreqs + k] = im[k];
            }
        }
    }
    return out;
}

std::vector<float> SeparatorStft::inverse(const float* specRI,
                                          int channels,
                                          int frames,
                                          std::size_t targetLength) const {
    const int nFft = constants::kSepNFft;
    const int hop = constants::kSepHop;
    const int nFreqs = constants::kSepFreqs;
    const int pad = nFft / 2;
    const std::size_t strideF = static_cast<std::size_t>(frames) * nFreqs;
    const std::size_t expectedLen = static_cast<std::size_t>(frames - 1) * hop + nFft;

    std::vector<float> out(static_cast<std::size_t>(channels) * targetLength, 0.0f);
    std::vector<double> ola(expectedLen), winSum(expectedLen);
    std::vector<float> re(nFft), im(nFft);

    for (int ch = 0; ch < channels; ++ch) {
        std::fill(ola.begin(), ola.end(), 0.0);
        std::fill(winSum.begin(), winSum.end(), 0.0);
        const float* srcRe = specRI + static_cast<std::size_t>(ch) * strideF;
        const float* srcIm = specRI + static_cast<std::size_t>(channels + ch) * strideF;
        for (int f = 0; f < frames; ++f) {
            for (int k = 0; k < nFreqs; ++k) {
                re[k] = srcRe[static_cast<std::size_t>(f) * nFreqs + k];
                im[k] = srcIm[static_cast<std::size_t>(f) * nFreqs + k];
            }
            for (int k = nFreqs; k < nFft; ++k) {
                re[k] = re[nFft - k];
                im[k] = -im[nFft - k];
            }
            fft_.inverse(re.data(), im.data());
            const std::size_t base = static_cast<std::size_t>(f) * hop;
            for (int i = 0; i < nFft; ++i) {
                const double w = window_[i];
                ola[base + i] += static_cast<double>(re[i]) * w;
                winSum[base + i] += w * w;
            }
        }
        float* dst = out.data() + static_cast<std::size_t>(ch) * targetLength;
        for (std::size_t i = 0; i < targetLength; ++i) {
            const std::size_t p = i + static_cast<std::size_t>(pad);
            dst[i] = static_cast<float>(ola[p] / std::max(winSum[p], 1e-11));
        }
    }
    return out;
}

void applyComplexMask(const float* specInRI,
                      const float* masksRI,
                      int inputs,
                      int outputs,
                      int channels,
                      int frames,
                      int freqs,
                      float* outSpecRI) {
    const std::size_t plane = static_cast<std::size_t>(frames) * freqs;
    const std::size_t inChCount = static_cast<std::size_t>(inputs) * channels;
    const std::size_t outChCount = static_cast<std::size_t>(outputs) * channels;
    std::fill(outSpecRI, outSpecRI + 2 * outChCount * plane, 0.0f);

    // specInRI layout: [re/im (2), input, channel, frames, freqs]
    // masksRI  layout: [re/im (2), output, input, channel, frames, freqs]
    // outSpecRI layout:[re/im (2), output, channel, frames, freqs]
    for (int o = 0; o < outputs; ++o) {
        for (int c = 0; c < channels; ++c) {
            float* outRe = outSpecRI + (static_cast<std::size_t>(o) * channels + c) * plane;
            float* outIm = outSpecRI + (outChCount + static_cast<std::size_t>(o) * channels + c) * plane;
            for (int inp = 0; inp < inputs; ++inp) {
                const float* sRe = specInRI + (static_cast<std::size_t>(inp) * channels + c) * plane;
                const float* sIm = specInRI + (inChCount + static_cast<std::size_t>(inp) * channels + c) * plane;
                const std::size_t mIdx = (static_cast<std::size_t>(o) * inputs + inp) * channels + c;
                const float* mRe = masksRI + mIdx * plane;
                const float* mIm = masksRI + (static_cast<std::size_t>(outputs) * inChCount + mIdx) * plane;
                for (std::size_t t = 0; t < plane; ++t) {
                    outRe[t] += mRe[t] * sRe[t] - mIm[t] * sIm[t];
                    outIm[t] += mRe[t] * sIm[t] + mIm[t] * sRe[t];
                }
            }
        }
    }
}

std::vector<float> makeFadeWindow(int length, int fadeSamples, bool first, bool last) {
    std::vector<float> w(length, 1.0f);
    if (fadeSamples > 0 && !first) {
        const int n = std::min(fadeSamples, length);
        const float denom = static_cast<float>(std::max(1, n - 1));
        for (int i = 0; i < n; ++i) {
            w[i] *= static_cast<float>(i) / denom;
        }
    }
    if (fadeSamples > 0 && !last) {
        const int n = std::min(fadeSamples, length);
        const float denom = static_cast<float>(std::max(1, n - 1));
        for (int i = 0; i < n; ++i) {
            w[length - n + i] *= 1.0f - static_cast<float>(i) / denom;
        }
    }
    return w;
}

std::vector<float> downmixStereo(const float* stereoPlanar, std::size_t numSamples, bool loudestChannel) {
    const float* L = stereoPlanar;
    const float* R = stereoPlanar + numSamples;
    std::vector<float> mono(numSamples);
    if (loudestChannel) {
        double eL = 0.0, eR = 0.0;
        for (std::size_t i = 0; i < numSamples; ++i) {
            eL += static_cast<double>(L[i]) * static_cast<double>(L[i]);
            eR += static_cast<double>(R[i]) * static_cast<double>(R[i]);
        }
        const float* src = (eR > eL) ? R : L;
        std::copy(src, src + numSamples, mono.begin());
    } else {
        for (std::size_t i = 0; i < numSamples; ++i) {
            mono[i] = 0.5f * (L[i] + R[i]);
        }
    }
    return mono;
}

// ---- SpscRingBuffer ----
SpscRingBuffer::SpscRingBuffer(std::size_t capacitySamples)
    : cap_(capacitySamples), buf_(capacitySamples + 1, 0.0f) {}

std::size_t SpscRingBuffer::availableRead() const {
    const std::size_t h = head_.load(std::memory_order_acquire);
    const std::size_t t = tail_.load(std::memory_order_relaxed);
    return (h >= t) ? (h - t) : (buf_.size() - t + h);
}

std::size_t SpscRingBuffer::availableWrite() const {
    return cap_ - availableRead();
}

std::size_t SpscRingBuffer::push(const float* data, std::size_t count) {
    const std::size_t n = std::min(count, availableWrite());
    std::size_t h = head_.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i < n; ++i) {
        buf_[h] = data[i];
        if (++h == buf_.size()) h = 0;
    }
    head_.store(h, std::memory_order_release);
    return n;
}

std::size_t SpscRingBuffer::pop(float* data, std::size_t count) {
    const std::size_t n = std::min(count, availableRead());
    std::size_t t = tail_.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i < n; ++i) {
        data[i] = buf_[t];
        if (++t == buf_.size()) t = 0;
    }
    tail_.store(t, std::memory_order_release);
    return n;
}

void SpscRingBuffer::clear() {
    head_.store(0, std::memory_order_release);
    tail_.store(0, std::memory_order_release);
}

// ---- DryDelayLine ----
void DryDelayLine::prepare(int channels, std::size_t delaySamples) {
    channels_ = channels;
    delay_ = delaySamples;
    pos_ = 0;
    buf_.assign(static_cast<std::size_t>(channels) * std::max<std::size_t>(1, delaySamples), 0.0f);
}

void DryDelayLine::reset() {
    pos_ = 0;
    std::fill(buf_.begin(), buf_.end(), 0.0f);
}

void DryDelayLine::process(const float* inPlanar, float* outPlanar, std::size_t numSamples) {
    if (delay_ == 0) {
        std::copy(inPlanar, inPlanar + static_cast<std::size_t>(channels_) * numSamples, outPlanar);
        return;
    }
    for (std::size_t i = 0; i < numSamples; ++i) {
        for (int ch = 0; ch < channels_; ++ch) {
            float& cell = buf_[static_cast<std::size_t>(ch) * delay_ + pos_];
            const float delayed = cell;
            cell = inPlanar[static_cast<std::size_t>(ch) * numSamples + i];
            outPlanar[static_cast<std::size_t>(ch) * numSamples + i] = delayed;
        }
        if (++pos_ == delay_) pos_ = 0;
    }
}

}  // namespace stem_fission
