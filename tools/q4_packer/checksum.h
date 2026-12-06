#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace qwen4::packer {

// Hardware SSE4.2 Castagnoli CRC32C (init = 0xFFFFFFFF, final XOR = 0xFFFFFFFF).
uint32_t crc32c_init() noexcept;
uint32_t crc32c_update(uint32_t state, const void* data, size_t len) noexcept;
uint32_t crc32c_final(uint32_t state) noexcept;
uint32_t crc32c_bytes(const void* data, size_t len) noexcept;

// Streaming FIPS 180-4 SHA-256.
class Sha256Hasher {
public:
    Sha256Hasher() noexcept;

    void reset() noexcept;
    void update(const void* data, size_t len) noexcept;
    void finalize(uint8_t out[32]) noexcept;
    std::array<uint8_t, 32> finalize() noexcept;

private:
    void process_block(const uint8_t block[64]) noexcept;

    uint32_t state_[8];
    uint64_t total_bits_;
    uint8_t  buf_[64];
    size_t   buf_len_;
};

std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept;
std::string sha256_to_hex(const uint8_t digest[32]);

}  // namespace qwen4::packer
