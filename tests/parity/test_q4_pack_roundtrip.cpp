#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "io/q4k_reader.h"
#include "io/uring_pool.h"
#include "parity_common.hpp"
#include "qwen4/error.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/q4k_format.h"

using namespace qwen4;
using namespace qwen4::io;
using namespace qwen4::parity;

namespace fs = std::filesystem;

namespace {

int run_cmd(const std::string& cmd) {
    const int rc = std::system(cmd.c_str());
    if (rc == -1) {
        return -1;
    }
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
}

bool read_file_slice(const std::string& path, uint64_t offset, void* dst, size_t len) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(len));
    return ifs.good();
}

}  // namespace

int main() {
    const std::string scratch_dir =
        std::string(QWEN4_SOURCE_DIR) + "/phase0_scratch_q4/test_q4_pack_roundtrip_" +
        std::to_string(static_cast<unsigned long>(::getpid()));
    std::error_code ec;
    fs::create_directories(scratch_dir, ec);
    Q4_EXPECT(!ec);

    const std::string q4k_path = scratch_dir + "/syn_40l_roundtrip.q4k";
    const std::string engr_path = scratch_dir + "/syn_40l_roundtrip.engram";

    // 1. Pack 40-layer synthetic dual-slab .q4k v1.2 (2 experts/layer -> 80 total, 72 interior 3.5-bpw)
    const std::string pack_cmd =
        std::string(QWEN4_PACKER_BIN) +
        " --synthetic --num-layers 40 --experts-per-layer 2"
        " --engram-rows 512 --engram-dtype q8_0"
        " --output " + q4k_path +
        " --engram-output " + engr_path;
    Q4_EXPECT(run_cmd(pack_cmd) == 0);

    // 2. Open with O_DIRECT Q4kReader (strict FS_NOCOW_FL check: allow_cow_dev = false)
    Q4kReader reader;
    std::string err;
    const Q4Status open_st = reader.open(q4k_path, /*allow_cow_dev=*/false, &err);
    Q4_EXPECT_MSG(is_ok(open_st), "Q4kReader::open failed: %s (%s)",
                  q4_status_name(open_st), err.c_str());

    if (is_ok(open_st)) {
        const Q4kFileHeader& hdr = reader.header();
        Q4_EXPECT(has_valid_q4k_magic(hdr));
        Q4_EXPECT(hdr.version_major == kQ4kVersionMajor);
        Q4_EXPECT(hdr.version_minor == kQ4kVersionMinor);
        Q4_EXPECT(hdr.header_size == kQ4kHeaderSize);
        Q4_EXPECT(hdr.num_layers == 40u);
        Q4_EXPECT(hdr.experts_per_layer == 2u);
        Q4_EXPECT(hdr.total_routed_experts == 80u);
        Q4_EXPECT(hdr.slab_3p5_expert_count == 72u);
        Q4_EXPECT(hdr.layer_types_mask == kLayerTypesMask40);
        Q4_EXPECT(hdr.ple_layer_mask == kPleLayerMask40);
        Q4_EXPECT(hdr.eos_token_id == kEosTokenId);
        Q4_EXPECT(hdr.qsa_rotary_dim == kQsaRotaryDim);
        Q4_EXPECT(hdr.hc_lowrank == kHcLowRank);
        Q4_EXPECT(hdr.ple_conv_dilation == kPleConvDilation);
        Q4_EXPECT(hdr.slot_4p5_bytes == kSlot4p5Bytes);
        Q4_EXPECT(hdr.slot_3p5_bytes == kSlot3p5Bytes);

        // 0-bit diff on header
        Q4kFileHeader raw_hdr{};
        Q4_EXPECT(read_file_slice(q4k_path, 0ULL, &raw_hdr, sizeof(raw_hdr)));
        Q4_EXPECT(std::memcmp(&hdr, &raw_hdr, sizeof(hdr)) == 0);
        Q4_EXPECT(ref_crc32c(&hdr, offsetof(Q4kFileHeader, header_crc32c)) == hdr.header_crc32c);

        // 0-bit diff on slot_index
        Q4_EXPECT(reader.slot_index().size() == hdr.total_routed_experts);
        std::vector<Q4kExpertSlotEntry> raw_slots(hdr.total_routed_experts);
        Q4_EXPECT(read_file_slice(q4k_path, hdr.slot_index_offset,
                                  raw_slots.data(), raw_slots.size() * sizeof(Q4kExpertSlotEntry)));
        Q4_EXPECT(std::memcmp(reader.slot_index().data(), raw_slots.data(),
                              raw_slots.size() * sizeof(Q4kExpertSlotEntry)) == 0);

        // 0-bit diff on PINNED_STATIC, MTP_HEAD, HOST_RAM_EMBED via O_DIRECT
        if (hdr.pinned_static_bytes > 0ULL) {
            AlignedBuffer<uint8_t> direct_buf(hdr.pinned_static_bytes, kPageAlignBytes);
            std::vector<uint8_t> raw_buf(hdr.pinned_static_bytes);
            Q4_EXPECT(is_ok(reader.read_pinned_static(direct_buf.data(), direct_buf.size_bytes(), &err)));
            Q4_EXPECT(read_file_slice(q4k_path, hdr.pinned_static_offset, raw_buf.data(), raw_buf.size()));
            Q4_EXPECT(std::memcmp(direct_buf.data(), raw_buf.data(), raw_buf.size()) == 0);
        }

        if (hdr.mtp_head_bytes > 0ULL) {
            AlignedBuffer<uint8_t> direct_buf(hdr.mtp_head_bytes, kPageAlignBytes);
            std::vector<uint8_t> raw_buf(hdr.mtp_head_bytes);
            Q4_EXPECT(is_ok(reader.read_mtp_head(direct_buf.data(), direct_buf.size_bytes(), &err)));
            Q4_EXPECT(read_file_slice(q4k_path, hdr.mtp_head_offset, raw_buf.data(), raw_buf.size()));
            Q4_EXPECT(std::memcmp(direct_buf.data(), raw_buf.data(), raw_buf.size()) == 0);
        }

        if (hdr.embed_table_bytes > 0ULL) {
            AlignedBuffer<uint8_t> direct_buf(hdr.embed_table_bytes, kPageAlignBytes);
            std::vector<uint8_t> raw_buf(hdr.embed_table_bytes);
            Q4_EXPECT(is_ok(reader.read_embed_table(direct_buf.data(), direct_buf.size_bytes(), &err)));
            Q4_EXPECT(read_file_slice(q4k_path, hdr.embed_table_offset, raw_buf.data(), raw_buf.size()));
            Q4_EXPECT(std::memcmp(direct_buf.data(), raw_buf.data(), raw_buf.size()) == 0);
        }

        // Verify individual dense tensor reads + CRC32C
        for (size_t i = 0; i < reader.dense_manifest().size(); ++i) {
            const auto& desc = reader.dense_manifest()[i];
            std::vector<uint8_t> t_buf(desc.byte_size);
            Q4_EXPECT(is_ok(reader.read_dense_tensor(desc, t_buf.data(), t_buf.size(), true, &err)));
            Q4_EXPECT(ref_crc32c(t_buf.data(), t_buf.size()) == desc.crc32c);
        }

        // 0-bit diff on expert slots (boundary L0,L1,L38,L39 + representative interior L2,L15,L37)
        AlignedBuffer<Q4Nvfp4ExpertSlot> slot4p5_direct(1, kPageAlignBytes);
        AlignedBuffer<Q4Nvfp4ExpertSlot> slot4p5_raw(1, kPageAlignBytes);
        AlignedBuffer<Q4Cold3p5ExpertSlot> slot3p5_direct(1, kPageAlignBytes);
        AlignedBuffer<Q4Cold3p5ExpertSlot> slot3p5_raw(1, kPageAlignBytes);

        const uint32_t test_layers[] = {0u, 1u, 2u, 15u, 37u, 38u, 39u};
        for (uint32_t layer : test_layers) {
            for (uint32_t eid = 0; eid < hdr.experts_per_layer; ++eid) {
                const uint32_t flat_idx = layer * hdr.experts_per_layer + eid;
                const auto& entry = reader.slot_index()[flat_idx];

                // 4.5-bpw slot must exist for ALL layers (0-bit diff)
                Q4_EXPECT(is_ok(reader.read_slot_4p5(flat_idx, slot4p5_direct.data(), true, &err)));
                Q4_EXPECT(read_file_slice(q4k_path, entry.file_offset_4p5,
                                          slot4p5_raw.data(), sizeof(Q4Nvfp4ExpertSlot)));
                Q4_EXPECT(std::memcmp(slot4p5_direct.data(), slot4p5_raw.data(),
                                      sizeof(Q4Nvfp4ExpertSlot)) == 0);

                if (is_boundary_layer(layer, hdr.num_layers)) {
                    // HQ-1/HQ-3: boundary layers MUST reject 3.5-bpw read
                    Q4_EXPECT((entry.flags & Q4K_SLOT_BOUNDARY_4P5_SEALED) != 0u);
                    Q4_EXPECT(entry.file_offset_3p5 == 0ULL);
                    Q4_EXPECT(reader.read_slot_3p5(flat_idx, slot3p5_direct.data(), true, &err) ==
                              Q4Status::BOUNDARY_FORMAT_VIOLATION);
                } else {
                    // Interior layers MUST have 0-bit diff 3.5-bpw slot + valid Q3 codebook
                    Q4_EXPECT(is_ok(reader.read_slot_3p5(flat_idx, slot3p5_direct.data(), true, &err)));
                    Q4_EXPECT(read_file_slice(q4k_path, entry.file_offset_3p5,
                                              slot3p5_raw.data(), sizeof(Q4Cold3p5ExpertSlot)));
                    Q4_EXPECT(std::memcmp(slot3p5_direct.data(), slot3p5_raw.data(),
                                          sizeof(Q4Cold3p5ExpertSlot)) == 0);
                    Q4_EXPECT(validate_q3_mag_lut(slot3p5_direct[0].meta_tail.mag_lut) == Q4Error::OK);
                }
            }
        }

        // 3. Also verify io_uring READ_FIXED bulk read matches Q4kReader 0-bit diff
        UringPool pool;
        UringPoolConfig pcfg{};
        pcfg.num_slices = 1u;
        pcfg.slice_bytes = 8ULL * 1024ULL * 1024ULL;
        pcfg.slot_format = Q4ExpertFormatId::Q3_SYM_E4M3;
        pcfg.prefer_hugetlb = false;
        pcfg.init_rings = true;
        const Q4Status pst = pool.init(pcfg, &err);
        Q4_EXPECT_MSG(is_ok(pst), "UringPool::init failed: %s (%s)",
                      q4_status_name(pst), err.c_str());
        if (is_ok(pst)) {
            Q4_EXPECT(!pool.sqpoll_enabled());
            // Read interior L2 E0 3.5-bpw slot via IORING_OP_READ_FIXED (1,384,448 B <= 2 MiB stock stage)
            const uint32_t idx_l2_e0 = 2u * hdr.experts_per_layer + 0u;
            const auto& e_l2 = reader.slot_index()[idx_l2_e0];
            Q4_EXPECT(is_ok(pool.read_fixed_bulk(reader.fd(), e_l2.file_offset_3p5,
                                                 sizeof(Q4Cold3p5ExpertSlot), 0u, &err)));
            Q4_EXPECT(is_ok(reader.read_slot_3p5(idx_l2_e0, slot3p5_direct.data(), true, &err)));
            Q4_EXPECT(std::memcmp(pool.bulk_stage_ptr(0u), slot3p5_direct.data(),
                                  sizeof(Q4Cold3p5ExpertSlot)) == 0);

            // Read L0 E0 4.5-bpw slot via IORING_OP_READ_FIXED (1,773,568 B <= 2 MiB stock stage)
            const auto& e_l0 = reader.slot_index()[0u];
            Q4_EXPECT(is_ok(pool.read_fixed_bulk(reader.fd(), e_l0.file_offset_4p5,
                                                 sizeof(Q4Nvfp4ExpertSlot), 1u, &err)));
            Q4_EXPECT(is_ok(reader.read_slot_4p5(0u, slot4p5_direct.data(), true, &err)));
            Q4_EXPECT(std::memcmp(pool.bulk_stage_ptr(1u), slot4p5_direct.data(),
                                  sizeof(Q4Nvfp4ExpertSlot)) == 0);
            pool.shutdown();
        }

        reader.close();
    }

    // 4. Negative Btrfs COW rejection test: create a normal file WITHOUT FS_NOCOW_FL
    //    (phase0_scratch_q4 has +C set and inherits FS_NOCOW_FL; place COW copy under build/)
    const std::string cow_path =
        std::string(QWEN4_SOURCE_DIR) + "/build/test_q4_pack_roundtrip_cow_" +
        std::to_string(static_cast<unsigned long>(::getpid())) + ".q4k";
    {
        fs::copy_file(q4k_path, cow_path, fs::copy_options::overwrite_existing, ec);
        Q4_EXPECT(!ec);
        Q4kReader cow_reader;
        const Q4Status cow_st = cow_reader.open(cow_path, /*allow_cow_dev=*/false, &err);
        Q4_EXPECT_MSG(cow_st == Q4Status::BTRFS_COW_FORBIDDEN,
                      "Expected BTRFS_COW_FORBIDDEN on COW file, got %s (%s)",
                      q4_status_name(cow_st), err.c_str());
        // With allow_cow_dev=true, opening the same copy should succeed
        const Q4Status dev_st = cow_reader.open(cow_path, /*allow_cow_dev=*/true, &err);
        Q4_EXPECT(is_ok(dev_st));
        cow_reader.close();
    }

    // 5. Negative CRC tamper test: corrupt 1 byte in header -> IO_CRC_MISMATCH
    {
        const int fd = ::open(cow_path.c_str(), O_RDWR);
        Q4_EXPECT(fd >= 0);
        if (fd >= 0) {
            uint8_t b = 0;
            Q4_EXPECT(::pread(fd, &b, 1, 0x20) == 1);
            b ^= 0xFFu;
            Q4_EXPECT(::pwrite(fd, &b, 1, 0x20) == 1);
            ::fsync(fd);
            ::close(fd);
        }
        Q4kReader bad_reader;
        const Q4Status bad_st = bad_reader.open(cow_path, /*allow_cow_dev=*/true, &err);
        Q4_EXPECT_MSG(bad_st == Q4Status::IO_CRC_MISMATCH,
                      "Expected IO_CRC_MISMATCH on tampered header, got %s",
                      q4_status_name(bad_st));
    }

    fs::remove(cow_path, ec);
    fs::remove_all(scratch_dir, ec);

    if (g_failures == 0) {
        std::printf("[PASS] test_q4_pack_roundtrip (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_q4_pack_roundtrip (%d/%d checks failed)\n",
                 g_failures, g_checks);
    return 1;
}
