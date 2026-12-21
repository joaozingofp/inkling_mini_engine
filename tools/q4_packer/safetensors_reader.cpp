#include "safetensors_reader.h"

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>

namespace qwen4::packer {

size_t safedtype_elem_bytes(SafeDType dt) noexcept {
    switch (dt) {
        case SafeDType::F32:
        case SafeDType::I32:
            return 4;
        case SafeDType::F16:
        case SafeDType::BF16:
            return 2;
        case SafeDType::F8_E4M3:
        case SafeDType::I8:
        case SafeDType::U8:
            return 1;
        case SafeDType::I64:
            return 8;
        default:
            return 0;
    }
}

const char* safedtype_name(SafeDType dt) noexcept {
    switch (dt) {
        case SafeDType::F32:     return "F32";
        case SafeDType::F16:     return "F16";
        case SafeDType::BF16:    return "BF16";
        case SafeDType::F8_E4M3: return "F8_E4M3";
        case SafeDType::I64:     return "I64";
        case SafeDType::I32:     return "I32";
        case SafeDType::I8:      return "I8";
        case SafeDType::U8:      return "U8";
        default:                 return "UNKNOWN";
    }
}

uint64_t SafeTensorMeta::num_elements() const noexcept {
    if (shape.empty()) return 1;
    uint64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) return 0;
        n *= static_cast<uint64_t>(d);
    }
    return n;
}

namespace {

SafeDType parse_dtype(const std::string& s) {
    if (s == "F32")     return SafeDType::F32;
    if (s == "F16")     return SafeDType::F16;
    if (s == "BF16")    return SafeDType::BF16;
    if (s == "F8_E4M3") return SafeDType::F8_E4M3;
    if (s == "I64")     return SafeDType::I64;
    if (s == "I32")     return SafeDType::I32;
    if (s == "I8")      return SafeDType::I8;
    if (s == "U8")      return SafeDType::U8;
    return SafeDType::UNKNOWN;
}

float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float fp16_to_f32(uint16_t h) noexcept {
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

float e4m3fn_signed_to_f32(uint8_t b) noexcept {
    uint8_t mag = b & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    int e = (mag >> 3) & 0xF;
    int m = mag & 0x7;
    float v = (e == 0)
        ? (static_cast<float>(m) * std::ldexp(1.0f, -9))
        : ((1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7));
    return (b & 0x80u) ? -v : v;
}

// Minimal strict JSON cursor for safetensors headers and index files.
class JsonCursor {
public:
    explicit JsonCursor(const std::string& s) : s_(s), pos_(0) {}

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool consume(char c) {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return (pos_ < s_.size()) ? s_[pos_] : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_int64(int64_t& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        bool neg = false;
        if (s_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            return false;
        }
        uint64_t acc = 0;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            acc = acc * 10ULL + static_cast<uint64_t>(s_[pos_] - '0');
            ++pos_;
        }
        out = neg ? -static_cast<int64_t>(acc) : static_cast<int64_t>(acc);
        return true;
    }

    bool skip_value() {
        char c = peek();
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            consume('{');
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value()) return false;
                if (consume(',')) continue;
                return consume('}');
            }
        }
        if (c == '[') {
            consume('[');
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(',')) continue;
                return consume(']');
            }
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return true;
        }
        // Number
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            while (pos_ < s_.size()) {
                char nc = s_[pos_];
                if (std::isdigit(static_cast<unsigned char>(nc)) ||
                    nc == '-' || nc == '+' || nc == '.' || nc == 'e' || nc == 'E') {
                    ++pos_;
                } else {
                    break;
                }
            }
            return true;
        }
        return false;
    }

private:
    const std::string& s_;
    size_t pos_;
};

bool pread_all_fd(int fd, uint64_t offset, void* dst, size_t len, std::string* err) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t rem = len;
    uint64_t cur = offset;
    while (rem > 0) {
        ssize_t n = ::pread(fd, p, rem, static_cast<off_t>(cur));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            if (err) *err = "pread unexpected EOF";
            return false;
        }
        p += n;
        cur += static_cast<uint64_t>(n);
        rem -= static_cast<size_t>(n);
    }
    return true;
}

}  // namespace

SafeTensorsReader::~SafeTensorsReader() {
    close();
}

void SafeTensorsReader::close() noexcept {
    for (auto& kv : fd_cache_) {
        if (kv.second >= 0) {
            (void)::posix_fadvise(kv.second, 0, 0, POSIX_FADV_DONTNEED);
            ::close(kv.second);
        }
    }
    fd_cache_.clear();
    tensors_.clear();
}

int SafeTensorsReader::get_or_open_fd(const std::string& file_path, std::string* err) const {
    std::lock_guard<std::mutex> lk(fd_mu_);
    auto it = fd_cache_.find(file_path);
    if (it != fd_cache_.end()) return it->second;

    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "Failed to open safetensors shard '" + file_path + "': " + std::strerror(errno);
        return -1;
    }
    fd_cache_[file_path] = fd;
    return fd;
}

bool SafeTensorsReader::index_single_file(const std::string& file_path, std::string* err) {
    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "Failed to open '" + file_path + "': " + std::strerror(errno);
        return false;
    }

    uint64_t header_len = 0;
    if (!pread_all_fd(fd, 0, &header_len, 8, err)) {
        ::close(fd);
        return false;
    }
    if (header_len == 0 || header_len > (256ULL * 1024ULL * 1024ULL)) {
        if (err) *err = "Invalid safetensors header_len in " + file_path;
        ::close(fd);
        return false;
    }

    std::string header_json(header_len, '\0');
    if (!pread_all_fd(fd, 8, header_json.data(), static_cast<size_t>(header_len), err)) {
        ::close(fd);
        return false;
    }
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(8 + header_len), POSIX_FADV_DONTNEED);
    ::close(fd);

    const uint64_t data_base = 8ULL + header_len;
    JsonCursor jc(header_json);
    if (!jc.consume('{')) {
        if (err) *err = "Malformed safetensors JSON header in " + file_path;
        return false;
    }
    if (jc.consume('}')) return true;

    while (true) {
        std::string key;
        if (!jc.parse_string(key) || !jc.consume(':')) {
            if (err) *err = "Malformed key in safetensors header: " + file_path;
            return false;
        }
        if (key == "__metadata__") {
            if (!jc.skip_value()) {
                if (err) *err = "Malformed __metadata__ in " + file_path;
                return false;
            }
        } else {
            if (!jc.consume('{')) {
                if (err) *err = "Expected object for tensor " + key;
                return false;
            }
            SafeTensorMeta meta;
            meta.name = key;
            meta.file_path = file_path;
            int64_t off_start = -1;
            int64_t off_end   = -1;
            if (!jc.consume('}')) {
                while (true) {
                    std::string field;
                    if (!jc.parse_string(field) || !jc.consume(':')) {
                        if (err) *err = "Malformed field for tensor " + key;
                        return false;
                    }
                    if (field == "dtype") {
                        std::string dt_s;
                        if (!jc.parse_string(dt_s)) return false;
                        meta.dtype = parse_dtype(dt_s);
                    } else if (field == "shape") {
                        if (!jc.consume('[')) return false;
                        if (!jc.consume(']')) {
                            while (true) {
                                int64_t d = 0;
                                if (!jc.parse_int64(d)) return false;
                                meta.shape.push_back(d);
                                if (jc.consume(',')) continue;
                                if (!jc.consume(']')) return false;
                                break;
                            }
                        }
                    } else if (field == "data_offsets") {
                        if (!jc.consume('[')) return false;
                        if (!jc.parse_int64(off_start) || !jc.consume(',') ||
                            !jc.parse_int64(off_end) || !jc.consume(']')) {
                            return false;
                        }
                    } else {
                        if (!jc.skip_value()) return false;
                    }
                    if (jc.consume(',')) continue;
                    if (!jc.consume('}')) return false;
                    break;
                }
            }
            if (off_start < 0 || off_end < off_start) {
                if (err) *err = "Invalid data_offsets for tensor " + key;
                return false;
            }
            meta.data_offset = data_base + static_cast<uint64_t>(off_start);
            meta.byte_size   = static_cast<uint64_t>(off_end - off_start);
            tensors_[meta.name] = std::move(meta);
        }

        if (jc.consume(',')) continue;
        if (!jc.consume('}')) {
            if (err) *err = "Expected closing brace in safetensors header: " + file_path;
            return false;
        }
        break;
    }
    return true;
}

bool SafeTensorsReader::open(const std::string& path, std::string* err, bool allow_partial_shards) {
    close();
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        if (err) *err = "Cannot stat '" + path + "': " + std::strerror(errno);
        return false;
    }

    if (S_ISREG(st.st_mode)) {
        return index_single_file(path, err);
    }

    if (!S_ISDIR(st.st_mode)) {
        if (err) *err = "Path is neither regular file nor directory: " + path;
        return false;
    }

    // Check for model.safetensors.index.json first.
    std::string index_path = path + "/model.safetensors.index.json";
    struct stat idx_st{};
    if (::stat(index_path.c_str(), &idx_st) == 0 && S_ISREG(idx_st.st_mode)) {
        std::ifstream ifs(index_path);
        if (!ifs) {
            if (err) *err = "Cannot open " + index_path;
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string content = oss.str();

        JsonCursor jc(content);
        if (!jc.consume('{')) {
            if (err) *err = "Malformed JSON in " + index_path;
            return false;
        }
        std::set<std::string> shard_files;
        if (!jc.consume('}')) {
            while (true) {
                std::string top_k;
                if (!jc.parse_string(top_k) || !jc.consume(':')) {
                    if (err) *err = "Malformed top-level key in " + index_path;
                    return false;
                }
                if (top_k == "weight_map") {
                    if (!jc.consume('{')) return false;
                    if (!jc.consume('}')) {
                        while (true) {
                            std::string tname, shard;
                            if (!jc.parse_string(tname) || !jc.consume(':') || !jc.parse_string(shard)) {
                                if (err) *err = "Malformed weight_map entry in " + index_path;
                                return false;
                            }
                            shard_files.insert(shard);
                            if (jc.consume(',')) continue;
                            if (!jc.consume('}')) return false;
                            break;
                        }
                    }
                } else {
                    if (!jc.skip_value()) return false;
                }
                if (jc.consume(',')) continue;
                if (!jc.consume('}')) return false;
                break;
            }
        }
        if (shard_files.empty()) {
            if (err) *err = "Empty weight_map in " + index_path;
            return false;
        }
        size_t indexed_shards = 0;
        for (const std::string& shard : shard_files) {
            std::string full_shard = path + "/" + shard;
            if (allow_partial_shards) {
                struct stat sh_st{};
                if (::stat(full_shard.c_str(), &sh_st) != 0) continue;
            }
            if (!index_single_file(full_shard, err)) return false;
            ++indexed_shards;
        }
        if (indexed_shards == 0) {
            if (err) *err = "No safetensors shards found in " + path;
            return false;
        }
        return true;
    }

    // Fallback: single model.safetensors inside directory.
    std::string single_path = path + "/model.safetensors";
    if (::stat(single_path.c_str(), &idx_st) == 0 && S_ISREG(idx_st.st_mode)) {
        return index_single_file(single_path, err);
    }

    if (err) *err = "No model.safetensors.index.json or model.safetensors found in " + path;
    return false;
}

bool SafeTensorsReader::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const SafeTensorMeta* SafeTensorsReader::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

std::vector<std::string> SafeTensorsReader::tensor_names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& kv : tensors_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

bool SafeTensorsReader::read_raw_slice(const SafeTensorMeta& meta,
                                       uint64_t rel_offset,
                                       void* dst,
                                       size_t len,
                                       std::string* err) const {
    if (rel_offset + len > meta.byte_size) {
        if (err) *err = "read_raw_slice out of bounds for " + meta.name;
        return false;
    }
    int fd = get_or_open_fd(meta.file_path, err);
    if (fd < 0) return false;

    uint64_t abs_off = meta.data_offset + rel_offset;
    if (!pread_all_fd(fd, abs_off, dst, len, err)) return false;

    // Immediately evict read pages from OS page cache to keep RSS & Cached flat.
    (void)::posix_fadvise(fd, static_cast<off_t>(abs_off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
    return true;
}

bool SafeTensorsReader::read_tensor_raw(const std::string& name,
                                        std::vector<uint8_t>& out,
                                        std::string* err) const {
    const SafeTensorMeta* meta = find_tensor(name);
    if (!meta) {
        if (err) *err = "Missing tensor: " + name;
        return false;
    }
    out.resize(static_cast<size_t>(meta->byte_size));
    return read_raw_slice(*meta, 0, out.data(), out.size(), err);
}

bool SafeTensorsReader::read_tensor_f32(const std::string& name,
                                        std::vector<float>& out,
                                        std::string* err) const {
    const SafeTensorMeta* meta = find_tensor(name);
    if (!meta) {
        if (err) *err = "Missing tensor: " + name;
        return false;
    }
    const uint64_t n = meta->num_elements();
    out.resize(static_cast<size_t>(n));
    if (meta->dtype == SafeDType::F32) {
        return read_raw_slice(*meta, 0, out.data(), static_cast<size_t>(n * 4), err);
    }

    std::vector<uint8_t> raw;
    if (!read_tensor_raw(name, raw, err)) return false;

    if (meta->dtype == SafeDType::BF16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + i * 2, 2);
            out[i] = bf16_to_f32(b);
        }
        return true;
    }
    if (meta->dtype == SafeDType::F16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw.data() + i * 2, 2);
            out[i] = fp16_to_f32(h);
        }
        return true;
    }
    if (meta->dtype == SafeDType::F8_E4M3) {
        for (size_t i = 0; i < n; ++i) {
            out[i] = e4m3fn_signed_to_f32(raw[i]);
        }
        return true;
    }

    if (err) *err = "Unsupported dtype for read_tensor_f32 on " + name;
    return false;
}

bool SafeTensorsReader::read_tensor_i64(const std::string& name,
                                        std::vector<int64_t>& out,
                                        std::string* err) const {
    const SafeTensorMeta* meta = find_tensor(name);
    if (!meta) {
        if (err) *err = "Missing tensor: " + name;
        return false;
    }
    const uint64_t n = meta->num_elements();
    out.resize(static_cast<size_t>(n));
    if (meta->dtype == SafeDType::I64) {
        return read_raw_slice(*meta, 0, out.data(), static_cast<size_t>(n * 8), err);
    }
    if (meta->dtype == SafeDType::I32) {
        std::vector<int32_t> tmp(static_cast<size_t>(n));
        if (!read_raw_slice(*meta, 0, tmp.data(), static_cast<size_t>(n * 4), err)) return false;
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(tmp[i]);
        return true;
    }
    if (err) *err = "Unsupported dtype for read_tensor_i64 on " + name;
    return false;
}

}  // namespace qwen4::packer
