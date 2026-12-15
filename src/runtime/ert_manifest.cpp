#include "ert_manifest.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>

#include "qwen4/ert_abi.h"

namespace qwen4::runtime {

namespace {

class JsonCursor {
public:
    explicit JsonCursor(const std::string& s) noexcept : s_(s) {}

    void skip_ws() noexcept {
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool eof() const noexcept { return pos_ >= s_.size(); }
    char peek() const noexcept { return eof() ? '\0' : s_[pos_]; }
    size_t pos() const noexcept { return pos_; }

    bool consume(char expected) noexcept {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string* out, std::string* err) {
        skip_ws();
        if (eof() || s_[pos_] != '"') {
            if (err) *err = "Expected '\"' at offset " + std::to_string(pos_);
            return false;
        }
        ++pos_;
        std::string res;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') {
                if (out) *out = std::move(res);
                return true;
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    if (err) *err = "Unterminated escape sequence in JSON string";
                    return false;
                }
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"':  res.push_back('"'); break;
                    case '\\': res.push_back('\\'); break;
                    case '/':  res.push_back('/'); break;
                    case 'b':  res.push_back('\b'); break;
                    case 'f':  res.push_back('\f'); break;
                    case 'n':  res.push_back('\n'); break;
                    case 'r':  res.push_back('\r'); break;
                    case 't':  res.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4u > s_.size()) {
                            if (err) *err = "Truncated \\uXXXX escape in JSON string";
                            return false;
                        }
                        for (size_t k = 0; k < 4u; ++k) {
                            if (!std::isxdigit(static_cast<unsigned char>(s_[pos_ + k]))) {
                                if (err) *err = "Invalid hex digit in \\uXXXX escape";
                                return false;
                            }
                        }
                        pos_ += 4u;
                        res.push_back('?');
                        break;
                    }
                    default:
                        if (err) *err = "Invalid JSON string escape sequence";
                        return false;
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                if (err) *err = "Unescaped control character in JSON string";
                return false;
            } else {
                res.push_back(c);
            }
        }
        if (err) *err = "Unterminated JSON string";
        return false;
    }

    bool parse_uint32(uint32_t* out, std::string* err) {
        skip_ws();
        if (eof()) {
            if (err) *err = "Unexpected EOF expecting unsigned integer";
            return false;
        }
        if (s_[pos_] == '-') {
            if (err) *err = "Negative integer not allowed at offset " + std::to_string(pos_);
            return false;
        }
        if (!std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            if (err) *err = "Expected unsigned integer at offset " + std::to_string(pos_);
            return false;
        }
        const size_t start = pos_;
        uint64_t val = 0ULL;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            val = val * 10ULL + static_cast<uint64_t>(s_[pos_] - '0');
            if (val > std::numeric_limits<uint32_t>::max()) {
                if (err) *err = "Integer overflow at offset " + std::to_string(start);
                return false;
            }
            ++pos_;
        }
        // Reject fractional or exponent suffixes where strict integer is required.
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            if (err) *err = "Expected integer, found floating-point number at offset " + std::to_string(start);
            return false;
        }
        if (pos_ - start > 1u && s_[start] == '0') {
            if (err) *err = "Leading zero in JSON integer at offset " + std::to_string(start);
            return false;
        }
        *out = static_cast<uint32_t>(val);
        return true;
    }

    bool parse_double(double* out, std::string* err) {
        skip_ws();
        if (eof()) {
            if (err) *err = "Unexpected EOF expecting number";
            return false;
        }
        const char* begin = s_.c_str() + pos_;
        char* end = nullptr;
        const double v = std::strtod(begin, &end);
        if (end == begin || !std::isfinite(v)) {
            if (err) *err = "Invalid JSON number at offset " + std::to_string(pos_);
            return false;
        }
        pos_ += static_cast<size_t>(end - begin);
        *out = v;
        return true;
    }

    bool skip_value(std::string* err, uint32_t depth = 0u) {
        if (depth > 64u) {
            if (err) *err = "JSON nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (eof()) {
            if (err) *err = "Unexpected EOF in JSON value";
            return false;
        }
        const char c = s_[pos_];
        if (c == '"') {
            return parse_string(nullptr, err);
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (consume('}')) return true;
            for (;;) {
                if (!parse_string(nullptr, err)) return false;
                if (!consume(':')) {
                    if (err) *err = "Expected ':' in JSON object at offset " + std::to_string(pos_);
                    return false;
                }
                if (!skip_value(err, depth + 1u)) return false;
                if (consume(',')) continue;
                if (consume('}')) return true;
                if (err) *err = "Expected ',' or '}' in JSON object at offset " + std::to_string(pos_);
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(err, depth + 1u)) return false;
                if (consume(',')) continue;
                if (consume(']')) return true;
                if (err) *err = "Expected ',' or ']' in JSON array at offset " + std::to_string(pos_);
                return false;
            }
        }
        if (c == 't' && s_.compare(pos_, 4u, "true") == 0) {
            pos_ += 4u;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5u, "false") == 0) {
            pos_ += 5u;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4u, "null") == 0) {
            pos_ += 4u;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            double dummy = 0.0;
            return parse_double(&dummy, err);
        }
        if (err) *err = "Unexpected token in JSON at offset " + std::to_string(pos_);
        return false;
    }

    bool parse_pair_array(const char* key_name,
                          std::vector<uint32_t>* out,
                          std::string* err) {
        if (!consume('[')) {
            if (err) *err = std::string("Expected '[' for ") + key_name;
            return false;
        }
        out->clear();
        out->reserve(kErtManifestEntryCount);

        skip_ws();
        if (consume(']')) {
            return true;
        }
        for (;;) {
            if (!consume('[')) {
                if (err) {
                    *err = std::string("Expected '[layer, expert]' pair in ") + key_name +
                           " at offset " + std::to_string(pos_);
                }
                return false;
            }
            uint32_t layer = 0u;
            uint32_t expert = 0u;
            if (!parse_uint32(&layer, err)) {
                return false;
            }
            if (!consume(',')) {
                if (err) {
                    *err = std::string("Expected ',' between layer and expert in ") + key_name +
                           " at offset " + std::to_string(pos_);
                }
                return false;
            }
            if (!parse_uint32(&expert, err)) {
                return false;
            }
            if (!consume(']')) {
                if (err) {
                    *err = std::string("Expected ']' closing [layer, expert] pair in ") + key_name +
                           " at offset " + std::to_string(pos_);
                }
                return false;
            }
            if (layer < kErtManifestLayerStart || layer > kErtManifestLayerEnd ||
                expert >= kExpertsPerLayer) {
                if (err) {
                    *err = std::string("Out-of-range [layer, expert] = [") + std::to_string(layer) +
                           ", " + std::to_string(expert) + "] in " + key_name +
                           " (required: 2 <= L <= 39, 0 <= e < 256)";
                }
                return false;
            }
            out->push_back(ert_flat_index(layer, expert));

            if (consume(',')) continue;
            if (consume(']')) return true;
            if (err) {
                *err = std::string("Expected ',' or ']' in ") + key_name +
                       " at offset " + std::to_string(pos_);
            }
            return false;
        }
    }

private:
    const std::string& s_;
    size_t pos_ = 0u;
};

Q4Status validate_permutation_l2_l39(const char* key_name,
                                     const std::vector<uint32_t>& list,
                                     std::string* err) {
    if (list.size() != kErtManifestEntryCount) {
        if (err) {
            *err = std::string(key_name) + " length is " + std::to_string(list.size()) +
                   " (expected exact " + std::to_string(kErtManifestEntryCount) + " = 38 * 256)";
        }
        return Q4Status::INVALID_ARGUMENT;
    }

    std::array<bool, kTotalRoutedExperts> seen{};
    for (size_t i = 0; i < list.size(); ++i) {
        const uint32_t flat = list[i];
        const uint32_t layer = flat / kExpertsPerLayer;
        const uint32_t expert = flat % kExpertsPerLayer;
        if (layer < kErtManifestLayerStart || layer > kErtManifestLayerEnd ||
            expert >= kExpertsPerLayer) {
            if (err) {
                *err = std::string(key_name) + " entry[" + std::to_string(i) + "] has invalid (" +
                       std::to_string(layer) + ", " + std::to_string(expert) + ")";
            }
            return Q4Status::INVALID_ARGUMENT;
        }
        if (seen[flat]) {
            if (err) {
                *err = std::string(key_name) + " contains duplicate expert [L=" +
                       std::to_string(layer) + ", e=" + std::to_string(expert) + "]";
            }
            return Q4Status::INVALID_ARGUMENT;
        }
        seen[flat] = true;
    }
    return Q4Status::OK;
}

} // namespace

Q4Status parse_ert_manifest_json(const std::string& json_text,
                                 Q4ErtManifest* out,
                                 std::string* err) {
    if (out == nullptr) {
        if (err) *err = "parse_ert_manifest_json: null output pointer";
        return Q4Status::INVALID_ARGUMENT;
    }
    *out = Q4ErtManifest{};

    JsonCursor cur(json_text);
    if (!cur.consume('{')) {
        if (err) *err = "ERT manifest JSON must start with '{'";
        return Q4Status::INVALID_ARGUMENT;
    }

    bool has_vram_priority = false;
    bool has_ram_4p5_priority = false;

    cur.skip_ws();
    if (!cur.consume('}')) {
        for (;;) {
            std::string key;
            if (!cur.parse_string(&key, err)) {
                return Q4Status::INVALID_ARGUMENT;
            }
            if (!cur.consume(':')) {
                if (err) *err = "Expected ':' after key '" + key + "'";
                return Q4Status::INVALID_ARGUMENT;
            }

            if (key == "vram_l2_l39_priority") {
                if (!cur.parse_pair_array("vram_l2_l39_priority", &out->vram_l2_l39_priority, err)) {
                    return Q4Status::INVALID_ARGUMENT;
                }
                has_vram_priority = true;
            } else if (key == "ram_4p5_priority") {
                if (!cur.parse_pair_array("ram_4p5_priority", &out->ram_4p5_priority, err)) {
                    return Q4Status::INVALID_ARGUMENT;
                }
                has_ram_4p5_priority = true;
            } else if (key == "ood_guard_thr") {
                if (!cur.parse_double(&out->ood_guard_thr, err)) {
                    return Q4Status::INVALID_ARGUMENT;
                }
                out->has_ood_guard_thr = true;
            } else if (key == "vram_budget_l2_l39") {
                if (!cur.parse_uint32(&out->vram_budget_l2_l39, err)) {
                    return Q4Status::INVALID_ARGUMENT;
                }
                out->has_vram_budget_l2_l39 = true;
            } else if (key == "ram_4p5_budget") {
                if (!cur.parse_uint32(&out->ram_4p5_budget, err)) {
                    return Q4Status::INVALID_ARGUMENT;
                }
                out->has_ram_4p5_budget = true;
            } else {
                if (!cur.skip_value(err)) {
                    return Q4Status::INVALID_ARGUMENT;
                }
            }

            if (cur.consume(',')) continue;
            if (cur.consume('}')) break;
            if (err) *err = "Expected ',' or '}' in ERT manifest JSON object";
            return Q4Status::INVALID_ARGUMENT;
        }
    }

    cur.skip_ws();
    if (!cur.eof()) {
        if (err) *err = "Trailing garbage after ERT manifest JSON object at offset " + std::to_string(cur.pos());
        return Q4Status::INVALID_ARGUMENT;
    }

    if (!has_vram_priority) {
        if (err) *err = "ERT manifest missing required key 'vram_l2_l39_priority'";
        return Q4Status::INVALID_ARGUMENT;
    }
    if (!has_ram_4p5_priority) {
        if (err) *err = "ERT manifest missing required key 'ram_4p5_priority'";
        return Q4Status::INVALID_ARGUMENT;
    }

    Q4Status st = validate_permutation_l2_l39("vram_l2_l39_priority", out->vram_l2_l39_priority, err);
    if (!is_ok(st)) {
        return st;
    }
    st = validate_permutation_l2_l39("ram_4p5_priority", out->ram_4p5_priority, err);
    if (!is_ok(st)) {
        return st;
    }

    // HQ-3 invariant: first 512 entries of ram_4p5_priority MUST all be L in {38, 39}.
    for (uint32_t i = 0u; i < kErtManifestExitBoundaryCount; ++i) {
        const uint32_t flat = out->ram_4p5_priority[i];
        const uint32_t layer = flat / kExpertsPerLayer;
        if (layer != 38u && layer != 39u) {
            if (err) {
                *err = "HQ-3 manifest violation: ram_4p5_priority[" + std::to_string(i) +
                       "] has L=" + std::to_string(layer) +
                       " (first 512 entries must all belong to exit boundary layers L38-L39)";
            }
            return Q4Status::INVALID_ARGUMENT;
        }
    }

    return Q4Status::OK;
}

Q4Status load_ert_manifest_json(const std::string& path,
                                Q4ErtManifest* out,
                                std::string* err) {
    if (path.empty() || out == nullptr) {
        if (err) *err = "load_ert_manifest_json: empty path or null output";
        return Q4Status::INVALID_ARGUMENT;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open ERT manifest file: " + path;
        return Q4Status::IO_OPEN_FAILED;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) {
        if (err) *err = "Failed reading ERT manifest file: " + path;
        return Q4Status::IO_READ_FAILED;
    }
    return parse_ert_manifest_json(oss.str(), out, err);
}

} // namespace qwen4::runtime
