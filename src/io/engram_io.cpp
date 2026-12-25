#include "engram_io.h"
#include "q4k_reader.h"

#include <fcntl.h>
#include <immintrin.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace qwen4::io {

namespace {

bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2ULL) return false;
    if ((n & 1ULL) == 0ULL) return n == 2ULL;
    if (n % 3ULL == 0ULL) return n == 3ULL;
    for (uint64_t d = 5ULL; d * d <= n; d += 6ULL) {
        if (n % d == 0ULL || n % (d + 2ULL) == 0ULL) return false;
    }
    return true;
}

uint64_t find_nth_prime_after(uint64_t start, int nth) noexcept {
    uint64_t cand = start + 1ULL;
    int found = 0;
    while (true) {
        if (is_prime_u64(cand)) {
            ++found;
            if (found == nth) return cand;
        }
        ++cand;
    }
}

uint64_t splitmix64_upstream(uint64_t v) noexcept {
    constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ULL;
    constexpr uint64_t kM1    = 0xBF58476D1CE4E5B9ULL;
    constexpr uint64_t kM2    = 0x94D049BB133111EBULL;
    v += kGamma;
    v = (v ^ (v >> 30)) * kM1;
    v = (v ^ (v >> 27)) * kM2;
    return v ^ (v >> 31);
}

void* alloc_aligned_64(size_t bytes) noexcept {
    void* p = nullptr;
    const size_t rounded = static_cast<size_t>(align_up(bytes, 64ULL));
    if (posix_memalign(&p, 64u, rounded == 0 ? 64u : rounded) != 0) {
        return nullptr;
    }
    return p;
}

} // namespace

void engram_shift_right_ignore_eos(const uint32_t* token_ids,
                                   size_t seq_len,
                                   uint32_t shift,
                                   uint32_t* out_shifted,
                                   uint32_t eos_token_id) noexcept {
    if (seq_len == 0u) return;
    if (shift == 0u) {
        if (out_shifted != token_ids) {
            std::memcpy(out_shifted, token_ids, seq_len * sizeof(uint32_t));
        }
        return;
    }
    int64_t prev_eos = -1;
    for (size_t pos = 0; pos < seq_len; ++pos) {
        const int64_t seg_start = prev_eos + 1;
        const int64_t pos_in_seg = static_cast<int64_t>(pos) - seg_start;
        const int64_t src_pos = static_cast<int64_t>(pos) - static_cast<int64_t>(shift);
        if (pos_in_seg >= static_cast<int64_t>(shift) && src_pos >= 0) {
            out_shifted[pos] = token_ids[static_cast<size_t>(src_pos)];
        } else {
            out_shifted[pos] = eos_token_id;
        }
        if (token_ids[pos] == eos_token_id) {
            prev_eos = static_cast<int64_t>(pos);
        }
    }
}

EngramHashTables EngramHashTables::make_upstream_default(uint64_t num_rows_override) noexcept {
    EngramHashTables t{};
    t.eos_token_id = kEosTokenId;
    t.num_rows = num_rows_override;

    // Exact match to modeling_qwen4_moe.py:_build_layer_multipliers(vocab=248320, ngram_size=3, layer=0, seed=0)
    constexpr uint64_t kMaxLong = (1ULL << 63) - 1ULL;
    constexpr uint64_t kMultMax = kMaxLong / kVocabSize;
    constexpr uint64_t kHalfBound = kMultMax / 2ULL;
    constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ULL;

    uint64_t mult[3];
    for (uint64_t idx = 0; idx < 3ULL; ++idx) {
        const uint64_t seed_v = kGamma * (idx + 1ULL);
        mult[idx] = 2ULL * (splitmix64_upstream(seed_v) % kHalfBound) + 1ULL;
    }

    if (num_rows_override == kEngramDefaultNumRows) {
        uint64_t acc = 0ULL;
        for (int h = 0; h < 16; ++h) {
            const uint64_t p = find_nth_prime_after(9999999ULL, h + 1);
            t.hash_base[h] = acc;
            t.hash_size[h] = p;
            acc += p;
        }
    } else {
        const uint64_t chunk = num_rows_override / 16ULL;
        uint64_t acc = 0ULL;
        for (int h = 0; h < 16; ++h) {
            t.hash_base[h] = acc;
            t.hash_size[h] = (h == 15) ? (num_rows_override - acc) : chunk;
            acc += t.hash_size[h];
        }
    }

    for (int h = 0; h < 16; ++h) {
        t.hash_p1[h]   = mult[0];
        t.hash_p2[h]   = mult[1];
        t.hash_salt[h] = 0ULL;
        if (h < 8) {
            t.hash_p3[h] = mult[2];
        }
    }
    return t;
}

EngramHashTables EngramHashTables::from_header(const EngramFileHeader& hdr) noexcept {
    EngramHashTables t{};
    std::memcpy(t.hash_base, hdr.hash_base, sizeof(t.hash_base));
    std::memcpy(t.hash_size, hdr.hash_size, sizeof(t.hash_size));
    std::memcpy(t.hash_p1,   hdr.hash_p1,   sizeof(t.hash_p1));
    std::memcpy(t.hash_p2,   hdr.hash_p2,   sizeof(t.hash_p2));
    std::memcpy(t.hash_p3,   hdr.hash_p3,   sizeof(t.hash_p3));
    std::memcpy(t.hash_salt, hdr.hash_salt, sizeof(t.hash_salt));
    t.eos_token_id = hdr.eos_token_id;
    t.num_rows     = hdr.num_rows;
    return t;
}

void EngramHashTables::hash_single(uint32_t t_m2, uint32_t t_m1, uint32_t t_0, uint64_t out_rows[16]) const noexcept {
    const uint64_t v0 = static_cast<uint64_t>(t_0);
    const uint64_t v1 = static_cast<uint64_t>(t_m1);
    const uint64_t v2 = static_cast<uint64_t>(t_m2);

    for (int h = 0; h < 8; ++h) {
        const uint64_t mixed = (v0 * hash_p1[h]) ^ (v1 * hash_p2[h]) ^ hash_salt[h];
        out_rows[h] = hash_base[h] + (mixed % hash_size[h]);
    }
    for (int h = 0; h < 8; ++h) {
        const uint64_t mixed = (v0 * hash_p1[8 + h]) ^
                               (v1 * hash_p2[8 + h]) ^
                               (v2 * hash_p3[h]) ^
                               hash_salt[8 + h];
        out_rows[8 + h] = hash_base[8 + h] + (mixed % hash_size[8 + h]);
    }
}

void EngramHashTables::hash_sequence(const uint32_t* input_ids,
                                     size_t seq_len,
                                     const uint32_t* prev_ctx,
                                     uint64_t* out_rows_flat,
                                     uint32_t* out_next_ctx) const noexcept {
    if (seq_len == 0u) return;

    const size_t hist_len = seq_len + 2u;
    std::vector<uint32_t> history(hist_len);
    history[0] = (prev_ctx != nullptr) ? prev_ctx[0] : eos_token_id;
    history[1] = (prev_ctx != nullptr) ? prev_ctx[1] : eos_token_id;
    std::memcpy(history.data() + 2u, input_ids, seq_len * sizeof(uint32_t));

    if (out_next_ctx != nullptr) {
        out_next_ctx[0] = history[hist_len - 2u];
        out_next_ctx[1] = history[hist_len - 1u];
    }

    std::vector<uint32_t> s1(hist_len);
    std::vector<uint32_t> s2(hist_len);
    engram_shift_right_ignore_eos(history.data(), hist_len, 1u, s1.data(), eos_token_id);
    engram_shift_right_ignore_eos(history.data(), hist_len, 2u, s2.data(), eos_token_id);

    for (size_t i = 0; i < seq_len; ++i) {
        const size_t hi = i + 2u;
        hash_single(s2[hi], s1[hi], history[hi], out_rows_flat + i * 16u);
    }
}

void unpack_q8_0_blk32_row(const uint8_t src136[kEngramQ8RowStride], float dst128[kEngramRowWidth]) noexcept {
    const int8_t* q = reinterpret_cast<const int8_t*>(src136);
    uint16_t scl_h[4];
    std::memcpy(scl_h, src136 + 128u, 8u);
    const __m128i h4 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(scl_h));
    alignas(16) float scl_f[4];
    _mm_store_ps(scl_f, _mm_cvtph_ps(h4));

    for (int blk = 0; blk < 4; ++blk) {
        const __m256 sc = _mm256_broadcast_ss(&scl_f[blk]);
        const int8_t* qb = q + blk * 32;
        float* db = dst128 + blk * 32;
        for (int c = 0; c < 4; ++c) {
            const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qb + c * 8));
            const __m256  f8 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
            _mm256_storeu_ps(db + c * 8, _mm256_mul_ps(f8, sc));
        }
    }
}

// ============================================================================
// EngramRowCache (8-Way Set-Associative AVX2 CLOCK Row Cache)
// ============================================================================

EngramRowCache::~EngramRowCache() {
    shutdown();
}

void EngramRowCache::shutdown() noexcept {
    if (tags_) {
        std::free(tags_);
        tags_ = nullptr;
    }
    if (clock_meta_) {
        std::free(clock_meta_);
        clock_meta_ = nullptr;
    }
    if (row_data_) {
        std::free(row_data_);
        row_data_ = nullptr;
    }
    sets_log2_ = 0u;
    num_sets_  = 0u;
    hits_      = 0u;
    misses_    = 0u;
    evictions_ = 0u;
}

bool EngramRowCache::init(uint32_t sets_log2) {
    shutdown();
    if (sets_log2 == 0u || sets_log2 > 20u) {
        return false;
    }
    const uint32_t s = 1u << sets_log2;
    tags_       = static_cast<uint32_t*>(alloc_aligned_64(static_cast<size_t>(s) * kWays * sizeof(uint32_t)));
    clock_meta_ = static_cast<uint16_t*>(alloc_aligned_64(static_cast<size_t>(s) * sizeof(uint16_t)));
    row_data_   = static_cast<uint8_t*>(alloc_aligned_64(static_cast<size_t>(s) * kWays * kEngramQ8RowStride));

    if (!tags_ || !clock_meta_ || !row_data_) {
        shutdown();
        return false;
    }
    sets_log2_ = sets_log2;
    num_sets_  = s;
    clear();
    return true;
}

void EngramRowCache::clear() noexcept {
    if (!is_initialized()) return;
    std::memset(tags_, 0xFF, static_cast<size_t>(num_sets_) * kWays * sizeof(uint32_t));
    std::memset(clock_meta_, 0, static_cast<size_t>(num_sets_) * sizeof(uint16_t));
    hits_      = 0u;
    misses_    = 0u;
    evictions_ = 0u;
}

const uint8_t* EngramRowCache::lookup(uint32_t row_idx) noexcept {
    const uint32_t s = set_index(row_idx);
    const uint32_t* set_tags = tags_ + static_cast<size_t>(s) * kWays;

    // 1-instruction AVX2 8-way parallel tag comparison
    const __m256i v_tags = _mm256_load_si256(reinterpret_cast<const __m256i*>(set_tags));
    const __m256i v_key  = _mm256_set1_epi32(static_cast<int>(row_idx));
    const __m256i v_cmp  = _mm256_cmpeq_epi32(v_tags, v_key);
    const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(v_cmp));
    if (mask != 0) {
        const uint32_t way = static_cast<uint32_t>(__builtin_ctz(static_cast<unsigned>(mask)));
        clock_meta_[s] = static_cast<uint16_t>(clock_meta_[s] | (1u << way));
        ++hits_;
        return row_data_ + (static_cast<size_t>(s) * kWays + way) * kEngramQ8RowStride;
    }
    ++misses_;
    return nullptr;
}

uint8_t* EngramRowCache::insert(uint32_t row_idx, const uint8_t src136[kEngramQ8RowStride]) noexcept {
    const uint32_t s = set_index(row_idx);
    uint32_t* set_tags = tags_ + static_cast<size_t>(s) * kWays;

    // Check if already present (overwrite in place)
    const __m256i v_tags = _mm256_load_si256(reinterpret_cast<const __m256i*>(set_tags));
    const __m256i v_key  = _mm256_set1_epi32(static_cast<int>(row_idx));
    const int hit_mask   = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_tags, v_key)));
    uint32_t victim_way = 0u;

    if (hit_mask != 0) {
        victim_way = static_cast<uint32_t>(__builtin_ctz(static_cast<unsigned>(hit_mask)));
        clock_meta_[s] = static_cast<uint16_t>(clock_meta_[s] | (1u << victim_way));
    } else {
        // Check for an empty way first
        const __m256i v_empty = _mm256_set1_epi32(static_cast<int>(kEmptyTag));
        const int empty_mask  = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_tags, v_empty)));
        if (empty_mask != 0) {
            victim_way = static_cast<uint32_t>(__builtin_ctz(static_cast<unsigned>(empty_mask)));
            clock_meta_[s] = static_cast<uint16_t>(clock_meta_[s] | (1u << victim_way));
        } else {
            // CLOCK sweep
            uint16_t meta = clock_meta_[s];
            uint32_t ref  = meta & 0xFFu;
            uint32_t hand = (meta >> 8u) & 0x7u;
            while ((ref & (1u << hand)) != 0u) {
                ref &= ~(1u << hand);
                hand = (hand + 1u) & 7u;
            }
            victim_way = hand;
            ref |= (1u << victim_way);
            hand = (victim_way + 1u) & 7u;
            clock_meta_[s] = static_cast<uint16_t>((hand << 8u) | ref);
            ++evictions_;
        }
        set_tags[victim_way] = row_idx;
    }

    uint8_t* dst = row_data_ + (static_cast<size_t>(s) * kWays + victim_way) * kEngramQ8RowStride;
    std::memcpy(dst, src136, kEngramQ8RowStride);
    return dst;
}

// ============================================================================
// EngramReader
// ============================================================================

EngramReader::~EngramReader() {
    close();
}

void EngramReader::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    std::memset(&header_, 0, sizeof(header_));
    cache_.shutdown();
}

Q4Status EngramReader::open(const std::string& path,
                            uint32_t cache_sets_log2,
                            bool allow_cow_dev,
                            std::string* err) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) {
        if (err) *err = std::string("open(O_DIRECT) failed for ") + path + ": " + std::strerror(errno);
        return Q4Status::IO_OPEN_FAILED;
    }

    const Q4Status nocow_st = verify_fd_nocow(fd_, allow_cow_dev, err);
    if (!is_ok(nocow_st)) {
        close();
        return nocow_st;
    }

    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(kEngramHeaderSize)) {
        if (err) *err = "fstat failed or .engram file smaller than 4096 B header";
        close();
        return Q4Status::IO_ENOSPC_OR_TRUNCATED;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);

    void* hdr_buf = nullptr;
    if (posix_memalign(&hdr_buf, kPageAlignBytes, kEngramHeaderSize) != 0 || !hdr_buf) {
        close();
        return Q4Status::OUT_OF_MEMORY;
    }
    const ssize_t n = ::pread(fd_, hdr_buf, kEngramHeaderSize, 0);
    if (n != static_cast<ssize_t>(kEngramHeaderSize)) {
        std::free(hdr_buf);
        if (err) *err = "Failed to read .engram 4 KiB header via O_DIRECT";
        close();
        return Q4Status::IO_READ_FAILED;
    }
    std::memcpy(&header_, hdr_buf, sizeof(EngramFileHeader));
    std::free(hdr_buf);

    if (!has_valid_engram_magic(header_)) {
        if (err) *err = "Invalid .engram magic";
        close();
        return Q4Status::IO_MAGIC_MISMATCH;
    }
    if (header_.version != kEngramVersion || header_.header_size != kEngramHeaderSize) {
        if (err) *err = "Unsupported .engram version or header_size";
        close();
        return Q4Status::IO_VERSION_MISMATCH;
    }
    const uint32_t expected_crc = crc32c_hw(&header_, offsetof(EngramFileHeader, header_crc32c));
    if (expected_crc != header_.header_crc32c) {
        if (err) *err = "Header CRC32C mismatch in .engram";
        close();
        return Q4Status::IO_CRC_MISMATCH;
    }

    tables_ = EngramHashTables::from_header(header_);
    if (!cache_.init(cache_sets_log2)) {
        if (err) *err = "Failed to initialize EngramRowCache";
        close();
        return Q4Status::OUT_OF_MEMORY;
    }
    return Q4Status::OK;
}

Q4Status EngramReader::fetch_batch(UringPool& pool,
                                   const uint32_t* token_ids,
                                   uint32_t batch_m,
                                   const uint32_t prev_ctx[2],
                                   float out_rows[kRebarMaxM][16u][128u],
                                   uint32_t out_next_ctx[2],
                                   EngramFetchStats* out_stats,
                                   std::string* err) {
    if (!is_open() || !token_ids || batch_m == 0u || batch_m > kRebarMaxM) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (header_.row_dtype != static_cast<uint32_t>(EngramRowDtype::Q8_0_BLK32)) {
        if (err) *err = "EngramReader::fetch_batch requires Q8_0_BLK32 (default) dtype";
        return Q4Status::INVALID_FORMAT_ID;
    }

    uint64_t row_ids[kRebarMaxM * 16u];
    tables_.hash_sequence(token_ids, batch_m, prev_ctx, row_ids, out_next_ctx);

    struct MissRef {
        uint8_t  m;
        uint8_t  h;
        uint8_t  unique_page_slot;
        uint8_t  in_page_row_idx;
        uint32_t row_idx;
    };

    uint64_t unique_page_offsets[64];
    uint32_t num_unique_pages = 0u;
    MissRef  misses[64];
    uint32_t num_misses = 0u;
    uint32_t cache_hits = 0u;

    const uint32_t rpp = header_.rows_per_4k_page;
    for (uint32_t m = 0; m < batch_m; ++m) {
        for (uint32_t h = 0; h < 16u; ++h) {
            const uint32_t r_idx = static_cast<uint32_t>(row_ids[m * 16u + h]);
            const uint8_t* cached = cache_.lookup(r_idx);
            if (cached != nullptr) {
                unpack_q8_0_blk32_row(cached, out_rows[m][h]);
                ++cache_hits;
            } else {
                const uint64_t f_off = engram_page_file_offset(r_idx, rpp);
                uint32_t found = num_unique_pages;
                for (uint32_t u = 0; u < num_unique_pages; ++u) {
                    if (unique_page_offsets[u] == f_off) {
                        found = u;
                        break;
                    }
                }
                if (found == num_unique_pages) {
                    unique_page_offsets[num_unique_pages++] = f_off;
                }
                misses[num_misses++] = MissRef{
                    static_cast<uint8_t>(m),
                    static_cast<uint8_t>(h),
                    static_cast<uint8_t>(found),
                    static_cast<uint8_t>(r_idx % rpp),
                    r_idx
                };
            }
        }
    }

    if (num_unique_pages > 0u) {
        const Q4Status rd = pool.read_fixed_engram_pages(fd_, unique_page_offsets, num_unique_pages, err);
        if (!is_ok(rd)) {
            return rd;
        }
        const auto* base = static_cast<const uint8_t*>(pool.engram_buf_ptr());
        for (uint32_t i = 0; i < num_misses; ++i) {
            const MissRef& mr = misses[i];
            const uint8_t* page_ptr = base + static_cast<size_t>(mr.unique_page_slot) * kPageAlignBytes;
            const uint8_t* row_ptr  = page_ptr + static_cast<size_t>(mr.in_page_row_idx) * kEngramQ8RowStride;
            cache_.insert(mr.row_idx, row_ptr);
            unpack_q8_0_blk32_row(row_ptr, out_rows[mr.m][mr.h]);
        }
    }

    if (out_stats) {
        out_stats->total_rows_requested = batch_m * 16u;
        out_stats->cache_hits           = cache_hits;
        out_stats->cache_misses         = num_misses;
        out_stats->unique_pages_read    = num_unique_pages;
    }
    return Q4Status::OK;
}

Q4Status EngramReader::begin_fetch_batch(UringPool& pool,
                                         const uint32_t* token_ids,
                                         uint32_t batch_m,
                                         const uint32_t prev_ctx[2],
                                         float out_rows[kRebarMaxM][16u][128u],
                                         EngramAsyncFetchState* state,
                                         uint32_t out_next_ctx[2],
                                         EngramFetchStats* out_stats,
                                         std::string* err) {
    if (!is_open() || !token_ids || batch_m == 0u || batch_m > kRebarMaxM || state == nullptr) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (header_.row_dtype != static_cast<uint32_t>(EngramRowDtype::Q8_0_BLK32)) {
        if (err) *err = "EngramReader::begin_fetch_batch requires Q8_0_BLK32 (default) dtype";
        return Q4Status::INVALID_FORMAT_ID;
    }

    *state = {};
    state->batch_m  = batch_m;
    state->out_rows = out_rows;

    uint64_t row_ids[kRebarMaxM * 16u];
    tables_.hash_sequence(token_ids, batch_m, prev_ctx, row_ids, out_next_ctx);

    uint64_t unique_page_offsets[64];
    uint32_t num_unique_pages = 0u;
    uint32_t num_misses       = 0u;
    uint32_t cache_hits       = 0u;

    const uint32_t rpp = header_.rows_per_4k_page;
    for (uint32_t m = 0u; m < batch_m; ++m) {
        for (uint32_t h = 0u; h < 16u; ++h) {
            const uint32_t r_idx = static_cast<uint32_t>(row_ids[m * 16u + h]);
            const uint8_t* cached = cache_.lookup(r_idx);
            if (cached != nullptr) {
                unpack_q8_0_blk32_row(cached, out_rows[m][h]);
                ++cache_hits;
            } else {
                const uint64_t f_off = engram_page_file_offset(r_idx, rpp);
                uint32_t found = num_unique_pages;
                for (uint32_t u = 0u; u < num_unique_pages; ++u) {
                    if (unique_page_offsets[u] == f_off) {
                        found = u;
                        break;
                    }
                }
                if (found == num_unique_pages) {
                    unique_page_offsets[num_unique_pages++] = f_off;
                }
                state->misses[num_misses++] = EngramAsyncFetchState::MissRef{
                    static_cast<uint8_t>(m),
                    static_cast<uint8_t>(h),
                    static_cast<uint8_t>(found),
                    static_cast<uint8_t>(r_idx % rpp),
                    r_idx
                };
            }
        }
    }

    state->num_misses       = num_misses;
    state->num_unique_pages = num_unique_pages;
    state->pages_completed  = 0u;
    state->cache_hits       = cache_hits;

    if (out_stats) {
        out_stats->total_rows_requested = batch_m * 16u;
        out_stats->cache_hits           = cache_hits;
        out_stats->cache_misses         = num_misses;
        out_stats->unique_pages_read    = num_unique_pages;
    }

    if (num_unique_pages > 0u) {
        const Q4Status st = pool.submit_engram_pages_async(fd_, unique_page_offsets, num_unique_pages, err);
        if (!is_ok(st)) {
            return st;
        }
        state->in_flight = true;
    } else {
        state->in_flight = false;
    }
    return Q4Status::OK;
}

Q4Status EngramReader::poll_fetch_batch(UringPool& pool,
                                        EngramAsyncFetchState* state,
                                        bool* out_done,
                                        EngramFetchStats* out_stats,
                                        std::string* err) {
    if (state == nullptr || out_done == nullptr) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (!state->in_flight) {
        *out_done = true;
        return Q4Status::OK;
    }

    bool all_done = false;
    const Q4Status st = pool.poll_engram_pages_async(
        state->num_unique_pages, &state->pages_completed, &all_done, err);
    if (!is_ok(st)) {
        if (all_done) {
            state->in_flight = false;
            *out_done = true;
        } else {
            *out_done = false;
        }
        return st;
    }

    if (!all_done) {
        *out_done = false;
        return Q4Status::OK;
    }

    const auto* base = static_cast<const uint8_t*>(pool.engram_buf_ptr());
    for (uint32_t i = 0u; i < state->num_misses; ++i) {
        const auto& mr = state->misses[i];
        const uint8_t* page_ptr = base + static_cast<size_t>(mr.unique_page_slot) * kPageAlignBytes;
        const uint8_t* row_ptr  = page_ptr + static_cast<size_t>(mr.in_page_row_idx) * kEngramQ8RowStride;
        cache_.insert(mr.row_idx, row_ptr);
        unpack_q8_0_blk32_row(row_ptr, state->out_rows[mr.m][mr.h]);
    }

    state->in_flight = false;
    *out_done = true;
    if (out_stats) {
        out_stats->total_rows_requested = state->batch_m * 16u;
        out_stats->cache_hits           = state->cache_hits;
        out_stats->cache_misses         = state->num_misses;
        out_stats->unique_pages_read    = state->num_unique_pages;
    }
    return Q4Status::OK;
}

Q4Status EngramReader::fetch_chunk(UringPool& pool,
                                   const uint32_t* token_ids,
                                   uint32_t count,
                                   const uint32_t prev_ctx[2],
                                   float* out_rows_f32,
                                   uint32_t out_next_ctx[2],
                                   EngramFetchStats* out_stats,
                                   std::string* err) {
    if (!is_open() || !token_ids || count == 0u || !out_rows_f32) {
        return Q4Status::INVALID_ARGUMENT;
    }
    if (header_.row_dtype != static_cast<uint32_t>(EngramRowDtype::Q8_0_BLK32)) {
        if (err) *err = "EngramReader::fetch_chunk requires Q8_0_BLK32 dtype";
        return Q4Status::INVALID_FORMAT_ID;
    }

    std::vector<uint64_t> row_ids(static_cast<size_t>(count) * 16u);
    tables_.hash_sequence(token_ids, count, prev_ctx, row_ids.data(), out_next_ctx);

    struct ChunkMissRef {
        uint32_t token_idx;
        uint32_t head_idx;
        uint32_t unique_page_idx;
        uint32_t in_page_row_idx;
        uint32_t row_idx;
    };

    std::vector<uint64_t> unique_page_offsets;
    std::unordered_map<uint64_t, uint32_t> page_to_slot;
    std::vector<ChunkMissRef> misses;
    unique_page_offsets.reserve(std::min<size_t>(static_cast<size_t>(count) * 16u, 32768u));
    page_to_slot.reserve(std::min<size_t>(static_cast<size_t>(count) * 16u, 32768u));
    misses.reserve(std::min<size_t>(static_cast<size_t>(count) * 16u, 32768u));

    uint32_t cache_hits = 0u;
    const uint32_t rpp = header_.rows_per_4k_page;

    for (uint32_t t = 0u; t < count; ++t) {
        for (uint32_t h = 0u; h < 16u; ++h) {
            const uint32_t r_idx = static_cast<uint32_t>(row_ids[static_cast<size_t>(t) * 16u + h]);
            const uint8_t* cached = cache_.lookup(r_idx);
            if (cached != nullptr) {
                unpack_q8_0_blk32_row(cached, out_rows_f32 + (static_cast<size_t>(t) * 16u + h) * 128u);
                ++cache_hits;
            } else {
                const uint64_t f_off = engram_page_file_offset(r_idx, rpp);
                auto it = page_to_slot.find(f_off);
                uint32_t pidx = 0u;
                if (it == page_to_slot.end()) {
                    pidx = static_cast<uint32_t>(unique_page_offsets.size());
                    unique_page_offsets.push_back(f_off);
                    page_to_slot.emplace(f_off, pidx);
                } else {
                    pidx = it->second;
                }
                misses.push_back(ChunkMissRef{t, h, pidx, r_idx % rpp, r_idx});
            }
        }
    }

    const uint32_t total_pages = static_cast<uint32_t>(unique_page_offsets.size());
    if (total_pages > 0u) {
        // Group misses by unique_page_idx so each 64-page READ_FIXED batch immediately unpacks its rows
        std::vector<uint32_t> head_of_page(total_pages, UINT32_MAX);
        std::vector<uint32_t> next_of_miss(misses.size(), UINT32_MAX);
        for (uint32_t i = 0u; i < static_cast<uint32_t>(misses.size()); ++i) {
            const uint32_t p = misses[i].unique_page_idx;
            next_of_miss[i] = head_of_page[p];
            head_of_page[p] = i;
        }

        constexpr uint32_t kMaxBatch = 64u;
        const bool can_use_pool_uring = pool.is_initialized() && pool.engram_buf_ptr() != nullptr;

        // Phase 2A Slice 4B: When called from an async background thread without main-thread UringPool,
        // create a lightweight thread-local QD=64 io_uring (SINGLE_ISSUER | COOP_TASKRUN, 0 B mlock)
        // so background Chunk c+1 Engram prefetch runs at full NVMe QD=64 (~100 ms vs ~1,500 ms pread)!
        io_uring local_ring{};
        bool local_ring_ok = false;
        void* local_batch_buf = nullptr;
        if (!can_use_pool_uring && total_pages >= 4u) {
            if (posix_memalign(&local_batch_buf, kPageAlignBytes, static_cast<size_t>(kMaxBatch) * kPageAlignBytes) == 0 &&
                local_batch_buf != nullptr) {
                io_uring_params p{};
                p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
                if (io_uring_queue_init_params(kMaxBatch, &local_ring, &p) == 0) {
                    local_ring_ok = true;
                } else {
                    io_uring_params p0{};
                    if (io_uring_queue_init_params(kMaxBatch, &local_ring, &p0) == 0) {
                        local_ring_ok = true;
                    }
                }
            }
        }

        void* fallback_page = nullptr;
        auto cleanup_io = [&]() {
            if (local_ring_ok) {
                io_uring_queue_exit(&local_ring);
                local_ring_ok = false;
            }
            if (local_batch_buf) {
                std::free(local_batch_buf);
                local_batch_buf = nullptr;
            }
            if (fallback_page) {
                std::free(fallback_page);
                fallback_page = nullptr;
            }
        };

        auto unpack_batch_pages = [&](const uint8_t* base, uint32_t p0, uint32_t bn) {
            for (uint32_t j = 0u; j < bn; ++j) {
                const uint32_t p = p0 + j;
                const uint8_t* page_ptr = base + static_cast<size_t>(j) * kPageAlignBytes;
                for (uint32_t mi = head_of_page[p]; mi != UINT32_MAX; mi = next_of_miss[mi]) {
                    const ChunkMissRef& mr = misses[mi];
                    const uint8_t* row_ptr = page_ptr + static_cast<size_t>(mr.in_page_row_idx) * kEngramQ8RowStride;
                    cache_.insert(mr.row_idx, row_ptr);
                    unpack_q8_0_blk32_row(row_ptr, out_rows_f32 + (static_cast<size_t>(mr.token_idx) * 16u + mr.head_idx) * 128u);
                }
            }
        };

        for (uint32_t p0 = 0u; p0 < total_pages; p0 += kMaxBatch) {
            const uint32_t bn = std::min(kMaxBatch, total_pages - p0);
            bool used_pool_uring = false;
            if (can_use_pool_uring) {
                const Q4Status rd = pool.read_fixed_engram_pages(fd_, unique_page_offsets.data() + p0, bn, err);
                if (is_ok(rd)) {
                    used_pool_uring = true;
                } else if (rd != Q4Status::IO_URING_INIT_FAILED) {
                    cleanup_io();
                    return rd;
                }
            }

            if (used_pool_uring) {
                unpack_batch_pages(static_cast<const uint8_t*>(pool.engram_buf_ptr()), p0, bn);
            } else if (local_ring_ok) {
                auto* dst_base = static_cast<uint8_t*>(local_batch_buf);
                for (uint32_t j = 0u; j < bn; ++j) {
                    io_uring_sqe* sqe = io_uring_get_sqe(&local_ring);
                    if (!sqe) {
                        cleanup_io();
                        if (err) *err = "EngramReader::fetch_chunk: local io_uring_get_sqe returned null";
                        return Q4Status::IO_READ_FAILED;
                    }
                    io_uring_prep_read(sqe, fd_, dst_base + static_cast<size_t>(j) * kPageAlignBytes,
                                       kPageAlignBytes, unique_page_offsets[p0 + j]);
                }
                const int sub_rc = io_uring_submit_and_wait(&local_ring, bn);
                if (sub_rc < 0) {
                    cleanup_io();
                    if (err) *err = "EngramReader::fetch_chunk: local io_uring_submit_and_wait failed";
                    return Q4Status::IO_READ_FAILED;
                }
                uint32_t completed = 0u;
                while (completed < bn) {
                    io_uring_cqe* cqe = nullptr;
                    const int wrc = io_uring_wait_cqe(&local_ring, &cqe);
                    if (wrc < 0 || !cqe) {
                        cleanup_io();
                        if (err) *err = "EngramReader::fetch_chunk: local io_uring_wait_cqe failed";
                        return Q4Status::IO_READ_FAILED;
                    }
                    const int res = cqe->res;
                    io_uring_cqe_seen(&local_ring, cqe);
                    if (res != static_cast<int>(kPageAlignBytes)) {
                        cleanup_io();
                        if (err) *err = "EngramReader::fetch_chunk: local io_uring short/error read";
                        return Q4Status::IO_READ_FAILED;
                    }
                    ++completed;
                }
                unpack_batch_pages(dst_base, p0, bn);
            } else {
                if (!fallback_page) {
                    if (posix_memalign(&fallback_page, kPageAlignBytes, kPageAlignBytes) != 0 || !fallback_page) {
                        cleanup_io();
                        if (err) *err = "EngramReader::fetch_chunk: OOM allocating 4 KiB fallback page";
                        return Q4Status::OUT_OF_MEMORY;
                    }
                }
                for (uint32_t j = 0u; j < bn; ++j) {
                    const uint32_t p = p0 + j;
                    const ssize_t n = ::pread(fd_, fallback_page, kPageAlignBytes,
                                              static_cast<off_t>(unique_page_offsets[p]));
                    if (n != static_cast<ssize_t>(kPageAlignBytes)) {
                        cleanup_io();
                        if (err) *err = "EngramReader::fetch_chunk: pread fallback failed";
                        return Q4Status::IO_READ_FAILED;
                    }
                    const auto* page_ptr = static_cast<const uint8_t*>(fallback_page);
                    for (uint32_t mi = head_of_page[p]; mi != UINT32_MAX; mi = next_of_miss[mi]) {
                        const ChunkMissRef& mr = misses[mi];
                        const uint8_t* row_ptr = page_ptr + static_cast<size_t>(mr.in_page_row_idx) * kEngramQ8RowStride;
                        cache_.insert(mr.row_idx, row_ptr);
                        unpack_q8_0_blk32_row(row_ptr, out_rows_f32 + (static_cast<size_t>(mr.token_idx) * 16u + mr.head_idx) * 128u);
                    }
                }
            }
        }
        cleanup_io();
    }

    if (out_stats) {
        out_stats->total_rows_requested = count * 16u;
        out_stats->cache_hits           = cache_hits;
        out_stats->cache_misses         = static_cast<uint32_t>(misses.size());
        out_stats->unique_pages_read    = total_pages;
    }
    return Q4Status::OK;
}

} // namespace qwen4::io
