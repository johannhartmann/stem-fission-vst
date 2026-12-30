#include "stem_fission_core/wav_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace stem_fission {
namespace {

uint16_t readU16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t readU32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void writeU16(std::ofstream& out, uint16_t v) {
    const uint8_t b[2] = {static_cast<uint8_t>(v & 0xFFu), static_cast<uint8_t>((v >> 8) & 0xFFu)};
    out.write(reinterpret_cast<const char*>(b), 2);
}

void writeU32(std::ofstream& out, uint32_t v) {
    const uint8_t b[4] = {static_cast<uint8_t>(v & 0xFFu),
                          static_cast<uint8_t>((v >> 8) & 0xFFu),
                          static_cast<uint8_t>((v >> 16) & 0xFFu),
                          static_cast<uint8_t>((v >> 24) & 0xFFu)};
    out.write(reinterpret_cast<const char*>(b), 4);
}

int32_t readS24(const uint8_t* p) {
    int32_t v = static_cast<int32_t>(p[0]) | (static_cast<int32_t>(p[1]) << 8) |
                (static_cast<int32_t>(p[2]) << 16);
    if (v & 0x800000) v |= ~0xFFFFFF;
    return v;
}

}  // namespace

bool readWavFile(const std::filesystem::path& path, AudioBuffer& outBuf, std::string& outError) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        outError = "Cannot open WAV file: " + path.string();
        return false;
    }
    uint8_t riff[12]{};
    in.read(reinterpret_cast<char*>(riff), 12);
    if (!in || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
        outError = "Not a valid RIFF/WAVE file: " + path.string();
        return false;
    }

    bool hasFmt = false;
    bool hasData = false;
    uint16_t audioFormat = 0;
    uint16_t numChannels = 0;
    uint32_t sampleRate = 0;
    uint16_t bitsPerSample = 0;
    std::vector<uint8_t> rawData;

    while (in) {
        uint8_t hdr[8]{};
        in.read(reinterpret_cast<char*>(hdr), 8);
        if (in.gcount() < 8) break;
        const uint32_t chunkSize = readU32(hdr + 4);
        if (std::memcmp(hdr, "fmt ", 4) == 0) {
            if (chunkSize < 16) {
                outError = "Invalid fmt chunk size";
                return false;
            }
            std::vector<uint8_t> fmt(chunkSize);
            in.read(reinterpret_cast<char*>(fmt.data()), chunkSize);
            if (!in) {
                outError = "Truncated fmt chunk";
                return false;
            }
            audioFormat = readU16(fmt.data() + 0);
            numChannels = readU16(fmt.data() + 2);
            sampleRate = readU32(fmt.data() + 4);
            bitsPerSample = readU16(fmt.data() + 14);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat GUID first 2 bytes
            if (audioFormat == 0xFFFE && chunkSize >= 40) {
                audioFormat = readU16(fmt.data() + 24);
            }
            hasFmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            rawData.resize(chunkSize);
            in.read(reinterpret_cast<char*>(rawData.data()), chunkSize);
            if (!in) {
                outError = "Truncated data chunk";
                return false;
            }
            hasData = true;
        } else {
            in.seekg(static_cast<std::streamoff>(chunkSize), std::ios::cur);
        }
        if (chunkSize & 1u) in.seekg(1, std::ios::cur);
    }

    if (!hasFmt || !hasData) {
        outError = "WAV missing fmt or data chunk";
        return false;
    }
    if (numChannels < 1 || numChannels > 2) {
        outError = "Only mono or stereo WAV files are supported (got " + std::to_string(numChannels) + " ch)";
        return false;
    }
    const bool isPcm = (audioFormat == 1);
    const bool isFloat = (audioFormat == 3);
    if (!((isPcm && (bitsPerSample == 16 || bitsPerSample == 24)) || (isFloat && bitsPerSample == 32))) {
        outError = "Unsupported WAV format (tag=" + std::to_string(audioFormat) +
                   ", bits=" + std::to_string(bitsPerSample) + ")";
        return false;
    }

    const std::size_t bytesPerSample = bitsPerSample / 8;
    const std::size_t frameSize = bytesPerSample * numChannels;
    const std::size_t numFrames = rawData.size() / frameSize;

    outBuf.sampleRate = static_cast<int>(sampleRate);
    outBuf.channels = static_cast<int>(numChannels);
    outBuf.frames = numFrames;
    outBuf.data.assign(static_cast<std::size_t>(numChannels) * numFrames, 0.0f);

    for (std::size_t f = 0; f < numFrames; ++f) {
        const uint8_t* framePtr = rawData.data() + f * frameSize;
        for (int ch = 0; ch < outBuf.channels; ++ch) {
            const uint8_t* s = framePtr + static_cast<std::size_t>(ch) * bytesPerSample;
            float val = 0.0f;
            if (isFloat) {
                std::memcpy(&val, s, sizeof(float));
            } else if (bitsPerSample == 16) {
                const int16_t sv = static_cast<int16_t>(readU16(s));
                val = static_cast<float>(sv) / 32768.0f;
            } else {
                const int32_t sv = readS24(s);
                val = static_cast<float>(sv) / 8388608.0f;
            }
            outBuf.channelPtr(ch)[f] = val;
        }
    }
    return true;
}

bool writeWavFile(const std::filesystem::path& path,
                  const AudioBuffer& buf,
                  WavFormat format,
                  std::string& outError) {
    if (buf.channels < 1 || buf.channels > 2 || buf.sampleRate <= 0) {
        outError = "Invalid AudioBuffer parameters for WAV write";
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        outError = "Cannot open output WAV for writing: " + path.string();
        return false;
    }

    const uint16_t tag = (format == WavFormat::Float32) ? 3 : 1;
    const uint16_t bits = (format == WavFormat::Pcm16) ? 16 : (format == WavFormat::Pcm24 ? 24 : 32);
    const uint16_t blockAlign = static_cast<uint16_t>(buf.channels * (bits / 8));
    const uint32_t byteRate = static_cast<uint32_t>(buf.sampleRate) * blockAlign;
    const uint32_t dataBytes = static_cast<uint32_t>(buf.frames * blockAlign);

    out.write("RIFF", 4);
    writeU32(out, 36u + dataBytes);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    writeU32(out, 16u);
    writeU16(out, tag);
    writeU16(out, static_cast<uint16_t>(buf.channels));
    writeU32(out, static_cast<uint32_t>(buf.sampleRate));
    writeU32(out, byteRate);
    writeU16(out, blockAlign);
    writeU16(out, bits);
    out.write("data", 4);
    writeU32(out, dataBytes);

    for (std::size_t f = 0; f < buf.frames; ++f) {
        for (int ch = 0; ch < buf.channels; ++ch) {
            const float x = buf.channelPtr(ch)[f];
            if (format == WavFormat::Float32) {
                out.write(reinterpret_cast<const char*>(&x), sizeof(float));
            } else if (format == WavFormat::Pcm16) {
                const float c = std::clamp(x, -1.0f, 1.0f);
                const int32_t s = static_cast<int32_t>(std::lrintf(c * 32767.0f));
                writeU16(out, static_cast<uint16_t>(static_cast<int16_t>(std::clamp(s, -32768, 32767))));
            } else {
                const float c = std::clamp(x, -1.0f, 1.0f);
                const int32_t s = std::clamp(static_cast<int32_t>(std::lrintf(c * 8388607.0f)), -8388608, 8388607);
                const uint8_t b[3] = {static_cast<uint8_t>(s & 0xFF),
                                      static_cast<uint8_t>((s >> 8) & 0xFF),
                                      static_cast<uint8_t>((s >> 16) & 0xFF)};
                out.write(reinterpret_cast<const char*>(b), 3);
            }
        }
    }
    if (!out) {
        outError = "Write failed for WAV file: " + path.string();
        return false;
    }
    return true;
}

}  // namespace stem_fission