#include "checksum.h"

#include <nmmintrin.h>

#include <cstdio>
#include <cstring>

namespace qwen4::packer {

uint32_t crc32c_init() noexcept {
    return 0xFFFFFFFFu;
}

uint32_t crc32c_update(uint32_t state, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t crc = state;

    // Align to 8 bytes for optimal _mm_crc32_u64 throughput.
    while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0) {
        crc = _mm_crc32_u8(static_cast<uint32_t>(crc), *p);
        ++p;
        --len;
    }

    while (len >= 8) {
        uint64_t word = 0;
        std::memcpy(&word, p, sizeof(word));
        crc = _mm_crc32_u64(crc, word);
        p += 8;
        len -= 8;
    }

    while (len > 0) {
        crc = _mm_crc32_u8(static_cast<uint32_t>(crc), *p);
        ++p;
        --len;
    }

    return static_cast<uint32_t>(crc);
}

uint32_t crc32c_final(uint32_t state) noexcept {
    return state ^ 0xFFFFFFFFu;
}

uint32_t crc32c_bytes(const void* data, size_t len) noexcept {
    return crc32c_final(crc32c_update(crc32c_init(), data, len));
}

namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline void store_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void store_be64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 7; i >= 0; --i) {
        p[7 - i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

}  // namespace

Sha256Hasher::Sha256Hasher() noexcept {
    reset();
}

void Sha256Hasher::reset() noexcept {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
    total_bits_ = 0;
    buf_len_ = 0;
}

void Sha256Hasher::process_block(const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = load_be32(block + i * 4);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256Hasher::update(const void* data, size_t len) noexcept {
    if (len == 0) return;
    const auto* p = static_cast<const uint8_t*>(data);
    total_bits_ += static_cast<uint64_t>(len) * 8ULL;

    if (buf_len_ > 0) {
        size_t take = 64 - buf_len_;
        if (len < take) {
            std::memcpy(buf_ + buf_len_, p, len);
            buf_len_ += len;
            return;
        }
        std::memcpy(buf_ + buf_len_, p, take);
        process_block(buf_);
        p += take;
        len -= take;
        buf_len_ = 0;
    }

    while (len >= 64) {
        process_block(p);
        p += 64;
        len -= 64;
    }

    if (len > 0) {
        std::memcpy(buf_, p, len);
        buf_len_ = len;
    }
}

void Sha256Hasher::finalize(uint8_t out[32]) noexcept {
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
        std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
        process_block(buf_);
        buf_len_ = 0;
    }
    std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
    store_be64(buf_ + 56, total_bits_);
    process_block(buf_);
    buf_len_ = 0;

    for (int i = 0; i < 8; ++i) {
        store_be32(out + i * 4, state_[i]);
    }
}

std::array<uint8_t, 32> Sha256Hasher::finalize() noexcept {
    std::array<uint8_t, 32> out{};
    finalize(out.data());
    return out;
}

std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept {
    Sha256Hasher h;
    h.update(data, len);
    return h.finalize();
}

std::string sha256_to_hex(const uint8_t digest[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[i * 2]     = kHex[(digest[i] >> 4) & 0x0Fu];
        out[i * 2 + 1] = kHex[digest[i] & 0x0Fu];
    }
    return out;
}

}  // namespace qwen4::packer
