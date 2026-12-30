#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace stem_fission {

struct PackFileEntry {
    std::string path;
    std::uint64_t bytes = 0;
    std::string sha256;
};

struct AudioSpec {
    int sampleRate = 44100;
    int encoderSampleRate = 24000;
    int chunkLenSamples = 352800;
    int hopSamples = 264600;
    int fadeSamples = 88200;
    bool loudestChannel = false;
    int encNFft = 1024;
    int encHop = 240;
    int nMels = 128;
    double melMean = -4.089994845986366;
    double melStd = 2.0242277159094813;
    int sepNFft = 2048;
    int sepHop = 441;
};

struct SeparatorSpec {
    bool isIterative = false;
    int inputs = 1;
    int outputs = 1;
    int refinementPasses = 0;
    int defaultPasses = 1;
    std::vector<std::string> stems;
    std::map<std::string, int> stemChannelIndex;
    std::string passEmbeddingsFile;
    std::vector<int> passEmbeddingsShape;
};

struct ModelPackManifest {
    int schemaVersion = 0;
    std::string packId;
    std::string packRole;  // "combined" | "encoder" | "separator"
    std::string requiresEncoderPackId;
    std::string modelVariant;
    std::string backendFormat;
    std::string precision;
    std::string tensorLayout;
    AudioSpec audio;
    int outputLayers = 0;
    int featureDim = 1024;
    SeparatorSpec model;
    std::map<std::string, std::string> inputDtypes;
    std::map<std::string, std::string> outputDtypes;
    std::vector<PackFileEntry> files;

    bool hasRole(const std::string& role) const { return packRole == role; }
    int stemIndex(const std::string& stem) const;
};

// Loads and validates manifest.json (schema_version == 1).
bool loadManifest(const std::filesystem::path& manifestPath,
                  ModelPackManifest& outManifest,
                  std::string& outError);

// Checks every listed file exists, matches exact byte count, and matches SHA-256.
bool verifyPackFiles(const std::filesystem::path& packDir,
                     const ModelPackManifest& manifest,
                     std::string& outError);

}  // namespace stem_fission
