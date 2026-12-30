#include "stem_fission_core/manifest.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <variant>

#include "stem_fission_core/sha256.hpp"

namespace stem_fission {
namespace {

struct JsonValue {
    using Object = std::map<std::string, JsonValue>;
    using Array = std::vector<JsonValue>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> v;

    bool isNull() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool isBool() const { return std::holds_alternative<bool>(v); }
    bool isNum() const { return std::holds_alternative<double>(v); }
    bool isStr() const { return std::holds_alternative<std::string>(v); }
    bool isArr() const { return std::holds_alternative<Array>(v); }
    bool isObj() const { return std::holds_alternative<Object>(v); }

    const JsonValue* get(const std::string& key) const {
        if (!isObj()) return nullptr;
        const auto& o = std::get<Object>(v);
        auto it = o.find(key);
        return it == o.end() ? nullptr : &it->second;
    }
    std::string asStr(const std::string& fallback = "") const {
        return isStr() ? std::get<std::string>(v) : fallback;
    }
    double asNum(double fallback = 0.0) const {
        return isNum() ? std::get<double>(v) : fallback;
    }
    bool asBool(bool fallback = false) const {
        return isBool() ? std::get<bool>(v) : fallback;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonValue& out, std::string& err) {
        skipWs();
        if (!parseValue(out, err)) return false;
        skipWs();
        if (pos_ != s_.size()) {
            err = "Unexpected trailing content in JSON";
            return false;
        }
        return true;
    }

private:
    void skipWs() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool parseValue(JsonValue& out, std::string& err) {
        skipWs();
        if (pos_ >= s_.size()) { err = "Unexpected end of JSON"; return false; }
        const char ch = s_[pos_];
        if (ch == '{') return parseObject(out, err);
        if (ch == '[') return parseArray(out, err);
        if (ch == '"') {
            std::string str;
            if (!parseString(str, err)) return false;
            out.v = std::move(str);
            return true;
        }
        if (s_.compare(pos_, 4, "true") == 0)  { pos_ += 4; out.v = true; return true; }
        if (s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out.v = false; return true; }
        if (s_.compare(pos_, 4, "null") == 0)  { pos_ += 4; out.v = nullptr; return true; }
        return parseNumber(out, err);
    }

    bool parseString(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') { err = "Expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) { err = "Unterminated escape"; return false; }
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: err = "Unsupported JSON escape"; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "Unterminated string";
        return false;
    }

    bool parseNumber(JsonValue& out, std::string& err) {
        const char* start = s_.c_str() + pos_;
        char* end = nullptr;
        const double val = std::strtod(start, &end);
        if (end == start) { err = "Invalid JSON number"; return false; }
        pos_ = static_cast<std::size_t>(end - s_.c_str());
        out.v = val;
        return true;
    }

    bool parseArray(JsonValue& out, std::string& err) {
        ++pos_;  // '['
        JsonValue::Array arr;
        skipWs();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; out.v = std::move(arr); return true; }
        while (true) {
            JsonValue elem;
            if (!parseValue(elem, err)) return false;
            arr.push_back(std::move(elem));
            skipWs();
            if (pos_ >= s_.size()) { err = "Unterminated array"; return false; }
            if (s_[pos_] == ']') { ++pos_; out.v = std::move(arr); return true; }
            if (s_[pos_] != ',') { err = "Expected ',' in array"; return false; }
            ++pos_;
        }
    }

    bool parseObject(JsonValue& out, std::string& err) {
        ++pos_;  // '{'
        JsonValue::Object obj;
        skipWs();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; out.v = std::move(obj); return true; }
        while (true) {
            skipWs();
            std::string key;
            if (!parseString(key, err)) return false;
            skipWs();
            if (pos_ >= s_.size() || s_[pos_] != ':') { err = "Expected ':' after key"; return false; }
            ++pos_;
            JsonValue val;
            if (!parseValue(val, err)) return false;
            obj[std::move(key)] = std::move(val);
            skipWs();
            if (pos_ >= s_.size()) { err = "Unterminated object"; return false; }
            if (s_[pos_] == '}') { ++pos_; out.v = std::move(obj); return true; }
            if (s_[pos_] != ',') { err = "Expected ',' in object"; return false; }
            ++pos_;
        }
    }

    const std::string& s_;
    std::size_t pos_ = 0;
};

}  // namespace

int ModelPackManifest::stemIndex(const std::string& stem) const {
    auto it = model.stemChannelIndex.find(stem);
    return it == model.stemChannelIndex.end() ? -1 : it->second;
}

bool loadManifest(const std::filesystem::path& manifestPath,
                  ModelPackManifest& outManifest,
                  std::string& outError) {
    std::ifstream in(manifestPath);
    if (!in) {
        outError = "Cannot open manifest: " + manifestPath.string();
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string jsonText = ss.str();
    JsonValue root;
    JsonParser parser(jsonText);
    if (!parser.parse(root, outError)) return false;
    if (!root.isObj()) {
        outError = "Manifest root must be a JSON object";
        return false;
    }

    ModelPackManifest m;
    if (auto* v = root.get("schema_version")) m.schemaVersion = static_cast<int>(v->asNum());
    if (m.schemaVersion != 1) {
        outError = "Unsupported manifest schema_version: " + std::to_string(m.schemaVersion);
        return false;
    }
    if (auto* v = root.get("pack_id")) m.packId = v->asStr();
    if (auto* v = root.get("pack_role")) m.packRole = v->asStr();
    if (auto* v = root.get("requires_encoder_pack_id")) m.requiresEncoderPackId = v->asStr();
    if (auto* v = root.get("model_variant")) m.modelVariant = v->asStr();
    if (auto* v = root.get("backend_format")) m.backendFormat = v->asStr();
    if (auto* v = root.get("precision")) m.precision = v->asStr();
    if (auto* v = root.get("tensor_layout")) m.tensorLayout = v->asStr();

    if (m.packId.empty() || (m.packRole != "combined" && m.packRole != "encoder" && m.packRole != "separator")) {
        outError = "Invalid pack_id or pack_role in manifest";
        return false;
    }

    if (auto* a = root.get("audio"); a && a->isObj()) {
        if (auto* v = a->get("sample_rate")) m.audio.sampleRate = static_cast<int>(v->asNum());
        if (auto* v = a->get("encoder_sample_rate")) m.audio.encoderSampleRate = static_cast<int>(v->asNum());
        if (auto* v = a->get("chunk_len_samples")) m.audio.chunkLenSamples = static_cast<int>(v->asNum());
        if (auto* v = a->get("hop_samples")) m.audio.hopSamples = static_cast<int>(v->asNum());
        if (auto* v = a->get("fade_samples")) m.audio.fadeSamples = static_cast<int>(v->asNum());
        if (auto* v = a->get("loudest_channel")) m.audio.loudestChannel = v->asBool();
        if (auto* v = a->get("enc_n_fft")) m.audio.encNFft = static_cast<int>(v->asNum());
        if (auto* v = a->get("enc_hop")) m.audio.encHop = static_cast<int>(v->asNum());
        if (auto* v = a->get("n_mels")) m.audio.nMels = static_cast<int>(v->asNum());
        if (auto* v = a->get("mel_mean")) m.audio.melMean = v->asNum();
        if (auto* v = a->get("mel_std")) m.audio.melStd = v->asNum();
        if (auto* v = a->get("sep_n_fft")) m.audio.sepNFft = static_cast<int>(v->asNum());
        if (auto* v = a->get("sep_hop")) m.audio.sepHop = static_cast<int>(v->asNum());
    }
    if (auto* me = root.get("model_encoder"); me && me->isObj()) {
        if (auto* v = me->get("output_layers")) m.outputLayers = static_cast<int>(v->asNum());
        if (auto* v = me->get("feature_dim")) m.featureDim = static_cast<int>(v->asNum());
    }
    if (auto* mo = root.get("model"); mo && mo->isObj()) {
        if (auto* v = mo->get("is_iterative")) m.model.isIterative = v->asBool();
        if (auto* v = mo->get("inputs")) m.model.inputs = static_cast<int>(v->asNum());
        if (auto* v = mo->get("outputs")) m.model.outputs = static_cast<int>(v->asNum());
        if (auto* v = mo->get("refinement_passes")) m.model.refinementPasses = static_cast<int>(v->asNum());
        if (auto* v = mo->get("default_passes")) m.model.defaultPasses = static_cast<int>(v->asNum());
        if (auto* v = mo->get("pass_embeddings_file")) m.model.passEmbeddingsFile = v->asStr();
        if (auto* v = mo->get("stems"); v && v->isArr()) {
            for (const auto& elem : std::get<JsonValue::Array>(v->v)) {
                m.model.stems.push_back(elem.asStr());
            }
        }
        if (auto* v = mo->get("stem_channel_index"); v && v->isObj()) {
            for (const auto& [k, val] : std::get<JsonValue::Object>(v->v)) {
                m.model.stemChannelIndex[k] = static_cast<int>(val.asNum());
            }
        }
        if (auto* v = mo->get("pass_embeddings_shape"); v && v->isArr()) {
            for (const auto& elem : std::get<JsonValue::Array>(v->v)) {
                m.model.passEmbeddingsShape.push_back(static_cast<int>(elem.asNum()));
            }
        }
    }
    if (auto* id = root.get("input_dtypes"); id && id->isObj()) {
        for (const auto& [k, val] : std::get<JsonValue::Object>(id->v)) m.inputDtypes[k] = val.asStr();
    }
    if (auto* od = root.get("output_dtypes"); od && od->isObj()) {
        for (const auto& [k, val] : std::get<JsonValue::Object>(od->v)) m.outputDtypes[k] = val.asStr();
    }
    if (auto* fs = root.get("files"); fs && fs->isArr()) {
        for (const auto& elem : std::get<JsonValue::Array>(fs->v)) {
            if (!elem.isObj()) continue;
            PackFileEntry e;
            if (auto* v = elem.get("path")) e.path = v->asStr();
            if (auto* v = elem.get("bytes")) e.bytes = static_cast<std::uint64_t>(v->asNum());
            if (auto* v = elem.get("sha256")) e.sha256 = v->asStr();
            if (!e.path.empty()) m.files.push_back(std::move(e));
        }
    }
    if (m.files.empty()) {
        outError = "Manifest lists no files";
        return false;
    }
    outManifest = std::move(m);
    return true;
}

bool verifyPackFiles(const std::filesystem::path& packDir,
                     const ModelPackManifest& manifest,
                     std::string& outError) {
    for (const auto& entry : manifest.files) {
        const auto p = packDir / entry.path;
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) {
            outError = "Missing file: " + p.string();
            return false;
        }
        const auto sz = std::filesystem::file_size(p, ec);
        if (ec || sz != entry.bytes) {
            outError = "Byte size mismatch for " + entry.path + " (got " + std::to_string(sz) +
                       ", expected " + std::to_string(entry.bytes) + ")";
            return false;
        }
        std::string actualHex;
        if (!Sha256::hashFile(p, actualHex)) {
            outError = "Failed to hash file: " + p.string();
            return false;
        }
        if (actualHex != entry.sha256) {
            outError = "SHA-256 mismatch for " + entry.path;
            return false;
        }
    }
    return true;
}

}  // namespace stem_fission
