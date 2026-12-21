#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4::packer {

enum class SafeDType : uint8_t {
    UNKNOWN = 0,
    F32,
    F16,
    BF16,
    F8_E4M3,
    I64,
    I32,
    I8,
    U8,
};

size_t safedtype_elem_bytes(SafeDType dt) noexcept;
const char* safedtype_name(SafeDType dt) noexcept;

struct SafeTensorMeta {
    std::string          name;
    std::string          file_path;
    SafeDType            dtype       = SafeDType::UNKNOWN;
    std::vector<int64_t> shape;
    uint64_t             data_offset = 0;  // absolute byte offset in file_path
    uint64_t             byte_size   = 0;

    uint64_t num_elements() const noexcept;
};

// Zero-dependency streaming HF Safetensors reader (single file or sharded index directory).
// Evicts OS page cache via posix_fadvise(POSIX_FADV_DONTNEED) after every read.
class SafeTensorsReader {
public:
    SafeTensorsReader() = default;
    ~SafeTensorsReader();

    SafeTensorsReader(const SafeTensorsReader&) = delete;
    SafeTensorsReader& operator=(const SafeTensorsReader&) = delete;

    // Opens a directory (with model.safetensors.index.json or model.safetensors)
    // or a single .safetensors file. When allow_partial_shards is true, shards listed
    // in model.safetensors.index.json that are absent on disk are skipped (for MTP-only grafts).
    bool open(const std::string& path, std::string* err, bool allow_partial_shards = false);
    void close() noexcept;

    bool has_tensor(const std::string& name) const;
    const SafeTensorMeta* find_tensor(const std::string& name) const;
    std::vector<std::string> tensor_names() const;
    size_t tensor_count() const noexcept { return tensors_.size(); }

    // Reads raw bytes [rel_offset, rel_offset + len) of tensor into dst, then calls fadvise DONTNEED.
    bool read_raw_slice(const SafeTensorMeta& meta,
                        uint64_t rel_offset,
                        void* dst,
                        size_t len,
                        std::string* err) const;

    // Reads entire tensor as FP32 (supports F32, BF16, F16, F8_E4M3 raw).
    bool read_tensor_f32(const std::string& name,
                         std::vector<float>& out,
                         std::string* err) const;

    // Reads raw bytes of entire tensor.
    bool read_tensor_raw(const std::string& name,
                         std::vector<uint8_t>& out,
                         std::string* err) const;

    // Reads integer tensor (I64 or I32) into int64_t vector.
    bool read_tensor_i64(const std::string& name,
                         std::vector<int64_t>& out,
                         std::string* err) const;

private:
    bool index_single_file(const std::string& file_path, std::string* err);
    int  get_or_open_fd(const std::string& file_path, std::string* err) const;

    std::unordered_map<std::string, SafeTensorMeta> tensors_;
    mutable std::mutex                              fd_mu_;
    mutable std::unordered_map<std::string, int>    fd_cache_;
};

}  // namespace qwen4::packer
