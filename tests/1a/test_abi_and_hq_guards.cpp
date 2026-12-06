#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "qwen4/engram_format.h"
#include "qwen4/hybrid_quant_guard.h"
#include "qwen4/oracle_abi.h"
#include "qwen4/q4k_format.h"

using namespace qwen4;

namespace {

void test_q4k_header_and_slots() {
    Q4kFileHeader hdr{};
    std::memcpy(hdr.magic, kQ4kMagic, sizeof(kQ4kMagic));
    hdr.version_major = kQ4kVersionMajor;
    hdr.version_minor = kQ4kVersionMinor;
    hdr.header_size = kQ4kHeaderSize;
    hdr.vocab_size = kVocabSize;
    hdr.eos_token_id = kEosTokenId;
    hdr.qsa_rotary_dim = kQsaRotaryDim;
    hdr.hc_lowrank = kHcLowRank;
    hdr.ple_conv_dilation = kPleConvDilation;
    hdr.slot_4p5_bytes = kSlot4p5Bytes;
    hdr.slot_3p5_bytes = kSlot3p5Bytes;
    hdr.total_routed_experts = kTotalRoutedExperts;
    hdr.slab_3p5_expert_count = kInteriorExpertCount;
    hdr.layer_types_mask = kLayerTypesMask40;
    hdr.ple_layer_mask = kPleLayerMask40;

    assert(has_valid_q4k_magic(hdr));
    assert(hdr.version_major == 1u && hdr.version_minor == 2u);
    assert(hdr.eos_token_id == 248044u);
    assert(hdr.qsa_rotary_dim == 64u);
    assert(hdr.hc_lowrank == 256u);
    assert(hdr.ple_conv_dilation == 3u);
    assert(hdr.slab_3p5_expert_count == 9216u);
    assert(hdr.layer_types_mask == 0x0000008888888888ULL);
    assert(hdr.ple_layer_mask == 0x0000000000000002ULL);

    // Verify 10 main QSA layers set in layer_types_mask (L % 4 == 3)
    uint32_t qsa_count = 0u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const bool is_qsa = ((hdr.layer_types_mask >> l) & 1ULL) != 0ULL;
        assert(is_qsa == ((l % 4u) == 3u));
        if (is_qsa) {
            ++qsa_count;
        }
    }
    assert(qsa_count == kNumMainQsaLayers);
    assert(qsa_count + 1u == kNumTotalQsaLayers); // +1 MTP QSA layer 10

    // Verify slot entry HQ-1 boundary sealing checks
    Q4kExpertSlotEntry bnd_ok{};
    bnd_ok.layer_id = 0u;
    bnd_ok.expert_id = 7u;
    bnd_ok.file_offset_4p5 = 4096ULL;
    bnd_ok.file_offset_3p5 = 0ULL;
    bnd_ok.crc32c_3p5 = 0u;
    bnd_ok.flags = Q4K_SLOT_BOUNDARY_4P5_SEALED;
    bnd_ok.sealed_format_id = static_cast<uint8_t>(Q4ExpertFormatId::NVFP4_4_5BPW);
    assert(validate_q4k_slot_entry(bnd_ok) == Q4Error::OK);

    // Negative: boundary layer L39 with Q3_SYM_E4M3 must fail
    Q4kExpertSlotEntry bnd_bad = bnd_ok;
    bnd_bad.layer_id = 39u;
    bnd_bad.sealed_format_id = static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3);
    assert(validate_q4k_slot_entry(bnd_bad) == Q4Error::BOUNDARY_FORMAT_VIOLATION);

    // Negative: boundary layer with non-zero 3.5 offset must fail
    Q4kExpertSlotEntry bnd_bad_off = bnd_ok;
    bnd_bad_off.layer_id = 1u;
    bnd_bad_off.file_offset_3p5 = 8192ULL;
    assert(validate_q4k_slot_entry(bnd_bad_off) == Q4Error::BOUNDARY_FORMAT_VIOLATION);

    // Interior layer L2..L37 eligible for Q3_SYM_E4M3
    Q4kExpertSlotEntry int_ok{};
    int_ok.layer_id = 15u;
    int_ok.expert_id = 42u;
    int_ok.file_offset_4p5 = 4096ULL;
    int_ok.file_offset_3p5 = 8192ULL;
    int_ok.flags = Q4K_SLOT_IS_QSA_LAYER;
    int_ok.sealed_format_id = static_cast<uint8_t>(Q4ExpertFormatId::Q3_SYM_E4M3);
    assert(validate_q4k_slot_entry(int_ok) == Q4Error::OK);
}

void test_engram_format() {
    EngramFileHeader hdr{};
    std::memcpy(hdr.magic, kEngramMagic, sizeof(kEngramMagic));
    hdr.version = kEngramVersion;
    hdr.header_size = kEngramHeaderSize;
    hdr.num_rows = kEngramDefaultNumRows;
    hdr.row_width = kEngramRowWidth;
    hdr.layer_id = kEngramLayerId;
    hdr.num_bigram_hashes = kEngramNumBigramHashes;
    hdr.num_trigram_hashes = kEngramNumTrigramHashes;
    hdr.vocab_size = kVocabSize;
    hdr.row_dtype = static_cast<uint32_t>(EngramRowDtype::Q8_0_BLK32);
    hdr.row_stride_bytes = engram_row_stride(EngramRowDtype::Q8_0_BLK32);
    hdr.rows_per_4k_page = engram_rows_per_page(EngramRowDtype::Q8_0_BLK32);
    hdr.num_4k_pages = kEngramQ8DefaultPages;
    hdr.eos_token_id = kEosTokenId;
    hdr.ple_conv_dilation = kPleConvDilation;

    assert(has_valid_engram_magic(hdr));
    assert(hdr.row_stride_bytes == 136u);
    assert(hdr.rows_per_4k_page == 30u);
    assert(hdr.eos_token_id == 248044u);
    assert(hdr.ple_conv_dilation == 3u);
    assert(engram_page_idx(0ULL, 30u) == 0ULL);
    assert(engram_page_file_offset(0ULL, 30u) == 4096ULL);
    assert(engram_byte_in_page(0ULL, 30u, 136u) == 0u);
    assert(engram_page_idx(30ULL, 30u) == 1ULL);
    assert(engram_page_file_offset(30ULL, 30u) == 8192ULL);
    assert(engram_byte_in_page(29ULL, 30u, 136u) == 29u * 136u);
    assert(engram_byte_in_page(29ULL, 30u, 136u) + 136u == 4080u);
}

void test_oracle_abi() {
    Q4fxHeader fx{};
    std::memcpy(fx.magic, kQ4fxMagic, sizeof(kQ4fxMagic));
    fx.version = kQ4fxVersion;
    fx.manifest_offset = kQ4fxHeaderBytes;
    assert(has_valid_q4fx_magic(fx));

    Q4rtrHeader rtr{};
    std::memcpy(rtr.magic, kQ4rtrMagic, sizeof(kQ4rtrMagic));
    rtr.version = kQ4rtrVersion;
    rtr.record_bytes = sizeof(Q4rtrLayerRecord);
    rtr.token_meta_bytes = sizeof(Q4rtrTokenMeta);
    rtr.records_offset = kQ4rtrHeaderBytes;
    rtr.engram_num_rows = kEngramDefaultNumRows;
    assert(has_valid_q4rtr_magic(rtr));
    assert(rtr.record_bytes == 32u);
    assert(rtr.token_meta_bytes == 80u);
}

void test_hq1_through_hq5_guards() {
    // HQ-1: boundary sealing
    assert(validate_hq1_seal(0u, 0u, true) == Q4Error::OK);
    assert(validate_hq1_seal(1u, 0u, true) == Q4Error::OK);
    assert(validate_hq1_seal(38u, 0u, true) == Q4Error::OK);
    assert(validate_hq1_seal(39u, 0u, true) == Q4Error::OK);
    assert(validate_hq1_seal(0u, 1u, true) == Q4Error::BOUNDARY_FORMAT_VIOLATION);
    assert(validate_hq1_seal(38u, 0u, false) == Q4Error::BOUNDARY_FORMAT_VIOLATION);
    assert(validate_hq1_seal(2u, 1u, false) == Q4Error::OK);
    assert(validate_hq1_seal(2u, 2u, false) == Q4Error::INVALID_FORMAT_ID);

    // HQ-2: Q3_SYM_E4M3 -> VRAM hard-forbidden
    assert(validate_hq2_vram_residency(Q4ExpertTier::LOC_VRAM_SLOT, 0u) == Q4Error::OK);
    assert(validate_hq2_vram_residency(Q4ExpertTier::LOC_VRAM_SLOT, 1u) == Q4Error::INVALID_PROMO_FORMAT);
    assert(validate_hq2_vram_residency(Q4ExpertTier::LOC_RAM_SLOT, 1u) == Q4Error::OK);
    assert(validate_hq2_vram_promotion(0u) == Q4Error::OK);
    assert(validate_hq2_vram_promotion(1u) == Q4Error::INVALID_PROMO_FORMAT);

    // HQ-3: Boundary layers must be LOC_VRAM_SLOT + NVFP4_4_5BPW
    assert(validate_hq3_boundary_residency(0u, Q4ExpertTier::LOC_VRAM_SLOT, 0u) == Q4Error::OK);
    assert(validate_hq3_boundary_residency(1u, Q4ExpertTier::LOC_RAM_SLOT, 0u) == Q4Error::BOUNDARY_RESIDENCY_VIOLATION);
    assert(validate_hq3_boundary_residency(38u, Q4ExpertTier::LOC_DISK_ONLY, 0u) == Q4Error::BOUNDARY_RESIDENCY_VIOLATION);
    assert(validate_hq3_boundary_residency(39u, Q4ExpertTier::LOC_VRAM_SLOT, 1u) == Q4Error::INVALID_PROMO_FORMAT);
    assert(validate_hq3_boundary_residency(10u, Q4ExpertTier::LOC_RAM_SLOT, 1u) == Q4Error::OK);

    // HQ-4: 4-slice KLD/OOD ceilings (<= 0.055 in-dist, <= 0.072 OOD)
    assert(validate_hq4_kld(0.055, 0.072) == Q4Error::OK);
    assert(validate_hq4_kld(0.020, 0.040) == Q4Error::OK);
    assert(validate_hq4_kld(0.056, 0.040) == Q4Error::KLD_INDIST_EXCEEDED);
    assert(validate_hq4_kld(0.020, 0.073) == Q4Error::KLD_OOD_EXCEEDED);
    assert(validate_hq4_kld(std::numeric_limits<double>::quiet_NaN(), 0.01) == Q4Error::KLD_INDIST_EXCEEDED);
    assert(validate_hq4_kld(0.01, std::numeric_limits<double>::infinity()) == Q4Error::KLD_OOD_EXCEEDED);

    // HQ-5: No silent re-quantization
    assert(validate_hq5_no_silent_requant(0u, 0u) == Q4Error::OK);
    assert(validate_hq5_no_silent_requant(1u, 1u) == Q4Error::OK);
    assert(validate_hq5_no_silent_requant(0u, 1u) == Q4Error::SILENT_REQUANT_FORBIDDEN);

    // DEAD_ENDS #66: Zero-preserving Q3 codebook check
    const float good_lut[4] = {0.0f, 0.25f, 0.5625f, 1.0f};
    const float bad_lut[4]  = {0.125f, 0.375f, 0.625f, 1.0f};
    assert(validate_q3_mag_lut(good_lut) == Q4Error::OK);
    assert(validate_q3_mag_lut(bad_lut) == Q4Error::INVALID_Q3_CODEBOOK);
}

} // namespace

int main() {
    test_q4k_header_and_slots();
    test_engram_format();
    test_oracle_abi();
    test_hq1_through_hq5_guards();
    std::printf("[PASS] test_1a_abi_hq_guards: all ABI static_asserts and HQ-1..HQ-5 runtime guards passed.\n");
    return 0;
}
