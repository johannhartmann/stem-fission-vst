#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace stem_fission {

struct AudioBuffer {
    int sampleRate = 0;
    int channels = 0;
    std::size_t frames = 0;
    // Planar layout: [channels, frames]
    std::vector<float> data;

    float* channelPtr(int ch) { return data.data() + static_cast<std::size_t>(ch) * frames; }
    const float* channelPtr(int ch) const { return data.data() + static_cast<std::size_t>(ch) * frames; }
};

enum class WavFormat {
    Pcm16,
    Pcm24,
    Float32,
};

// Minimal zero-dependency RIFF/WAVE reader & writer (16-bit PCM, 24-bit PCM, 32-bit IEEE float; mono/stereo).
bool readWavFile(const std::filesystem::path& path, AudioBuffer& outBuf, std::string& outError);
bool writeWavFile(const std::filesystem::path& path,
                  const AudioBuffer& buf,
                  WavFormat format,
                  std::string& outError);

}  // namespace stem_fission