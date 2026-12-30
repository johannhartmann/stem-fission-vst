#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace stem_fission {

class Sha256 {
public:
    Sha256();
    void update(const std::uint8_t* data, std::size_t length);
    std::array<std::uint8_t, 32> finalize();

    static std::string toHex(const std::array<std::uint8_t, 32>& digest);
    static std::string hashBytes(const std::uint8_t* data, std::size_t length);
    static bool hashFile(const std::filesystem::path& path, std::string& outHex);

private:
    void transform(const std::uint8_t block[64]);

    std::array<std::uint32_t, 8> state_{};
    std::array<std::uint8_t, 64> buffer_{};
    std::uint64_t bitCount_ = 0;
    std::size_t bufferLen_ = 0;
};

}  // namespace stem_fission
