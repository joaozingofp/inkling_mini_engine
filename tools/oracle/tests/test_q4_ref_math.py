"""Unit & Parity Tests for tools/oracle/q4_ref_math.py (Milestone 1A)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from tools.oracle import hf_qwen4_loader as loader
from tools.oracle import q4_ref_math as ref


class TestQuantizationReferenceMath(unittest.TestCase):
    def test_all_4096_nvfp4_pairs_zero_nan_inf_and_gpu_split_scale_parity(self) -> None:
        for nib in range(16):
            for scl in range(256):
                lut_val = float(ref.E2M1_LUT[nib]) * float(ref.E4M3FN_UNSIGNED_LUT[scl])
                gpu_val = ref.gpu_split_scale_unpack_nvfp4_pair(nib, scl)
                self.assertTrue(math.isfinite(lut_val), f"Non-finite LUT at nib={nib}, scl={scl}")
                self.assertTrue(math.isfinite(gpu_val), f"Non-finite GPU unpack at nib={nib}, scl={scl}")
                if (scl & 0x7F) == 0x7F:
                    self.assertEqual(lut_val, 0.0)
                    self.assertEqual(gpu_val, 0.0)
                else:
                    self.assertAlmostEqual(
                        gpu_val, lut_val, places=5,
                        msg=f"Split-scale mismatch at nib={nib}, scl=0x{scl:02x}",
                    )

    def test_nvfp4_e2m1_midpoint_tiebreak_matches_cpp_ge(self) -> None:
        # With scale=1.0 (amax=6.0, use_tensor_scale=False), exact E2M1 midpoints [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
        # must round UP (>=) to [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], matching C++ quant_packer.cpp.
        row = np.array(
            [6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0],
            dtype=np.float32,
        ).reshape(1, 16)
        nib, scl, ts = ref.quantize_nvfp4_block16(row, use_tensor_scale=False)
        deq = ref.dequantize_nvfp4_block16(nib, scl, ts)[0]
        expected = np.array(
            [6.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(deq, expected)

    def test_all_2048_q3_e4m3_pairs_zero_nan_inf(self) -> None:
        for sign in range(2):
            for mag_idx in range(4):
                for scl in range(256):
                    mag = float(ref.Q3_MAG_LUT[mag_idx])
                    val = ((-mag if sign else mag) if mag_idx != 0 else 0.0) * float(
                        ref.E4M3FN_UNSIGNED_LUT[scl]
                    )
                    self.assertTrue(math.isfinite(val))
                    if (scl & 0x7F) == 0x7F:
                        self.assertEqual(val, 0.0)

    def test_q3_sym_e4m3_bias_silu_cos_and_zero_preservation(self) -> None:
        rng = np.random.default_rng(777)
        w_gauss = rng.normal(0.0, 0.15, size=(512, 256)).astype(np.float32)
        # Gate 0.8D-CPU / §3.3 check: native NVFP4-source weights -> Q3_SYM_E4M3 down_proj over SiLU activations
        n4, s4, ts4 = ref.quantize_nvfp4_block16(w_gauss)
        w = ref.dequantize_nvfp4_block16(n4, s4, ts4)
        ql, qh, scl, ts = ref.quantize_q3_sym_e4m3_block16(w)
        w_hat = ref.dequantize_q3_sym_e4m3_block16(ql, qh, scl, ts)

        mean_bias = float(np.mean(w_hat - w))
        self.assertLess(abs(mean_bias), 1e-3)

        h = ref.silu(rng.normal(0.0, 1.0, size=(16, 256)).astype(np.float32))
        y_ref = h @ w.T
        y_hat = h @ w_hat.T
        cos = float(np.dot(y_ref.ravel(), y_hat.ravel()) / (np.linalg.norm(y_ref) * np.linalg.norm(y_hat)))
        self.assertGreaterEqual(cos, 0.985)

        # Zero-preservation check on exact zero block
        w_zero = np.zeros((4, 32), dtype=np.float32)
        ql0, qh0, s0, ts0 = ref.quantize_q3_sym_e4m3_block16(w_zero)
        self.assertTrue(np.all(ql0 == 0))
        self.assertTrue(np.all(qh0 == 0))
        self.assertTrue(np.all(ref.dequantize_q3_sym_e4m3_block16(ql0, qh0, s0, ts0) == 0.0))

    def test_q8_0_blk32_and_fp8_block128_roundtrip(self) -> None:
        rng = np.random.default_rng(101)
        rows = rng.normal(0.0, 0.5, size=(32, 128)).astype(np.float32)
        packed = ref.quantize_q8_0_blk32_rows(rows)
        self.assertEqual(packed.shape, (32, 136))
        unpacked = ref.dequantize_q8_0_blk32_rows(packed)
        self.assertLess(float(np.max(np.abs(unpacked - rows))), 0.03)

        # 128x128 block-FP8 dequantization
        w_fp8 = np.full((256, 256), 0x38, dtype=np.uint8)  # 0x38 = 1.0 in E4M3FN
        scales = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
        deq = ref.dequantize_fp8_block128(w_fp8, scales)
        self.assertEqual(float(deq[0, 0]), 2.0)
        self.assertEqual(float(deq[0, 200]), 3.0)
        self.assertEqual(float(deq[200, 0]), 4.0)
        self.assertEqual(float(deq[200, 200]), 5.0)

    def test_hybrid_quant_invariants_hq1_hq2_hq3(self) -> None:
        # Valid boundary layer in VRAM
        ref.validate_hybrid_quant_invariants(0, ref.FORMAT_NVFP4_4_5BPW, is_vram=True)
        ref.validate_hybrid_quant_invariants(39, ref.FORMAT_NVFP4_4_5BPW, is_vram=True)
        # Valid interior layer in cold RAM
        ref.validate_hybrid_quant_invariants(15, ref.FORMAT_Q3_SYM_E4M3, is_vram=False)
        # HQ-2: Q3_SYM_E4M3 in VRAM is hard-forbidden
        with self.assertRaises(ValueError):
            ref.validate_hybrid_quant_invariants(15, ref.FORMAT_Q3_SYM_E4M3, is_vram=True)
        # HQ-1/HQ-3: Boundary layer cannot use Q3_SYM_E4M3
        for bnd in (0, 1, 38, 39):
            with self.assertRaises(ValueError):
                ref.validate_hybrid_quant_invariants(bnd, ref.FORMAT_Q3_SYM_E4M3, is_vram=False)


class TestUpstreamModelingMathParity(unittest.TestCase):
    def test_rmsnorm_plus1_vs_rmsnorm_gated_plain_weight_sigmoid(self) -> None:
        x = np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32)
        w_zero = np.zeros((4,), dtype=np.float32)
        # Qwen4MoeTextRMSNorm (+1.0): w=0 -> identity scale 1.0
        out_p1 = ref.rmsnorm_qwen4(x, w_zero, eps=1e-6)
        rms = math.sqrt((9.0 + 16.0) / 4.0 + 1e-6)
        np.testing.assert_allclose(out_p1, x / rms, atol=1e-6)

        # Group RMSNorm (group_size=2)
        x_grp = np.array([[3.0, 4.0, 6.0, 8.0]], dtype=np.float32)
        out_grp = ref.rmsnorm_qwen4(x_grp, w_zero, eps=1e-6, group_size=2)
        np.testing.assert_allclose(out_grp[0, :2], out_grp[0, 2:], atol=1e-6)

        # Qwen4MoeTextRMSNormGated (NO +1.0, sigmoid(z_t))
        z = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)  # sigmoid(0) = 0.5
        out_gated_w0 = ref.rmsnorm_gated_qwen4(x, w_zero, z, eps=1e-6, activation="sigmoid")
        np.testing.assert_allclose(out_gated_w0, np.zeros_like(x), atol=1e-7)
        w_one = np.ones((4,), dtype=np.float32)
        out_gated_w1 = ref.rmsnorm_gated_qwen4(x, w_one, z, eps=1e-6, activation="sigmoid")
        np.testing.assert_allclose(out_gated_w1, 0.5 * (x / rms), atol=1e-6)

    def test_hyper_connections_gated_residual_and_final_mixer(self) -> None:
        cfg = loader.SyntheticConfig(num_layers=1)
        hc_sub = loader.build_synthetic_hc_weights(cfg, "hc_sub", use_combine=True)
        hc_fin = loader.build_synthetic_hc_weights(cfg, "hc_fin", use_combine=False)
        rng = np.random.default_rng(11)
        emb = rng.normal(0.0, 1.0, size=(cfg.hidden_dim,)).astype(np.float32)
        X0 = ref.hc_expand_input(emb, hc_count=cfg.hc_count)
        self.assertEqual(X0.shape, (cfg.hc_count * cfg.hidden_dim,))

        mixed, x_res, inj = ref.hc_gated_residual(
            X0, hc_sub["hc_norm"], hc_sub["input_mix_weight_down"], hc_sub["input_mix_weight_up"],
            hc_sub["block_inject_weight"], hc_count=cfg.hc_count,
        )
        self.assertEqual(mixed.shape, (cfg.hidden_dim,))
        self.assertEqual(inj.shape, (cfg.hc_count,))
        self.assertTrue(np.all((inj > 0.0) & (inj < 2.0)))

        X1 = ref.hc_inject(x_res, mixed, inj, hc_count=cfg.hc_count)
        h_final = ref.hc_gated_residual(
            X1, hc_fin["hc_norm"], hc_fin["input_mix_weight_down"], hc_fin["input_mix_weight_up"],
            None, hc_count=cfg.hc_count,
        )
        self.assertEqual(h_final.shape, (cfg.hidden_dim,))
        self.assertTrue(np.all(np.isfinite(h_final)))

    def test_gated_deltanet_0ulp_rollback_parity(self) -> None:
        cfg = loader.SyntheticConfig(num_layers=1)
        w = loader.build_synthetic_gdn_weights(cfg, 0)
        rng = np.random.default_rng(22)
        tokens = rng.normal(0.0, 0.5, size=(6, cfg.hidden_dim)).astype(np.float32)

        # Reference M=1 up to 4 tokens
        st_ref = ref.GatedDeltaNetState.zeros(cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_head_dim, cfg.gdn_head_dim)
        out_ref = [ref.gdn_step(tokens[t], w, st_ref, num_k_heads=cfg.gdn_k_heads, num_v_heads=cfg.gdn_v_heads,
                                head_k_dim=cfg.gdn_head_dim, head_v_dim=cfg.gdn_head_dim) for t in range(4)]

        # Speculative M=4 from t=2, reject after a=2 (tokens 2, 3 accepted, 4, 5 rejected)
        st_spec = ref.GatedDeltaNetState.zeros(cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_head_dim, cfg.gdn_head_dim)
        for t in range(2):
            ref.gdn_step(tokens[t], w, st_spec, num_k_heads=cfg.gdn_k_heads, num_v_heads=cfg.gdn_v_heads,
                         head_k_dim=cfg.gdn_head_dim, head_v_dim=cfg.gdn_head_dim)
        snap = st_spec.snapshot()
        for t in range(2, 6):
            ref.gdn_step(tokens[t], w, st_spec, num_k_heads=cfg.gdn_k_heads, num_v_heads=cfg.gdn_v_heads,
                         head_k_dim=cfg.gdn_head_dim, head_v_dim=cfg.gdn_head_dim)
        # Rollback & replay only accepted tokens 2, 3
        st_spec.restore(snap)
        out_replay = [ref.gdn_step(tokens[t], w, st_spec, num_k_heads=cfg.gdn_k_heads, num_v_heads=cfg.gdn_v_heads,
                                   head_k_dim=cfg.gdn_head_dim, head_v_dim=cfg.gdn_head_dim) for t in range(2, 4)]

        # Bit-exact 0-ULP match!
        self.assertEqual(st_spec.S.tobytes(), st_ref.S.tobytes())
        self.assertEqual(st_spec.conv_state.tobytes(), st_ref.conv_state.tobytes())
        self.assertEqual(out_replay[0].tobytes(), out_ref[2].tobytes())
        self.assertEqual(out_replay[1].tobytes(), out_ref[3].tobytes())

    def test_qsa_partial_rope_264k_ties_and_partial_block_rollback(self) -> None:
        # 1. Partial M-RoPE at q_pos=264,191: [64..255] MUST be 0-ULP passthrough
        rng = np.random.default_rng(33)
        q = rng.normal(0.0, 1.0, size=(ref.QSA_Q_HEADS, ref.QSA_HEAD_DIM)).astype(np.float32)
        cos, sin = ref.compute_rope_cos_sin(264_191, rotary_dim=64, rope_theta=10_000_000.0)
        q_rot = ref.apply_partial_rope(q, cos, sin)
        self.assertTrue(np.all(np.isfinite(q_rot)))
        self.assertEqual(q_rot[:, 64:].tobytes(), q[:, 64:].tobytes())
        self.assertFalse(np.array_equal(q_rot[:, :64], q[:, :64]))

        # 2. QSA deterministic tie-break: lowest block_id wins ties & -0.0 canonicalized
        scores = np.array([0.0, 2.0, -0.0, 2.0, 5.0, 2.0, 0.0, 5.0], dtype=np.float32)
        top4 = ref.qsa_select_top_blocks(scores, budget_blocks=4)
        # Blocks 4 and 7 have score 5.0; blocks 1 and 3 win the 2.0 tie over block 5
        np.testing.assert_array_equal(top4, np.array([1, 3, 4, 7], dtype=np.int32))

        # 3. Partial-block QSA rollback at pos_base % 4 != 0 (pos_base = 5)
        cfg = loader.SyntheticConfig(num_layers=4)
        wq = loader.build_synthetic_qsa_weights(cfg, 3)
        u_seq = rng.normal(0.0, 0.5, size=(10, cfg.hidden_dim)).astype(np.float32)

        qsa_ref = ref.QSAState(k_idx_tail=np.zeros((cfg.compress_ratio, cfg.idx_head_dim), dtype=np.float32))
        qsa_kw = dict(
            num_q_heads=cfg.qsa_q_heads, num_kv_heads=cfg.qsa_kv_heads, head_dim=cfg.qsa_head_dim,
            rotary_dim=cfg.qsa_rotary_dim, idx_n_heads=cfg.idx_n_heads, idx_head_dim=cfg.idx_head_dim,
            indexer_budget=cfg.indexer_budget, compress_ratio=cfg.compress_ratio,
        )
        for p in range(7):
            ref.qsa_step(u_seq[p], p, wq, qsa_ref, **qsa_kw)

        qsa_spec = ref.QSAState(k_idx_tail=np.zeros((cfg.compress_ratio, cfg.idx_head_dim), dtype=np.float32))
        for p in range(5):
            ref.qsa_step(u_seq[p], p, wq, qsa_spec, **qsa_kw)
        self.assertEqual(qsa_spec.tail_len, 1)  # pos_base=5 -> 5 % 4 == 1
        snap = qsa_spec.snapshot()
        for p in range(5, 9):
            ref.qsa_step(u_seq[p], p, wq, qsa_spec, **qsa_kw)
        qsa_spec.restore(snap)
        for p in range(5, 7):
            ref.qsa_step(u_seq[p], p, wq, qsa_spec, **qsa_kw)

        self.assertEqual(qsa_spec.seq_len, qsa_ref.seq_len)
        self.assertEqual(qsa_spec.tail_len, qsa_ref.tail_len)
        self.assertEqual(qsa_spec.k_idx_tail.tobytes(), qsa_ref.k_idx_tail.tobytes())
        self.assertEqual(len(qsa_spec.k_idx_blocks), len(qsa_ref.k_idx_blocks))
        for a, b in zip(qsa_spec.k_idx_blocks, qsa_ref.k_idx_blocks):
            self.assertEqual(a.tobytes(), b.tobytes())

    def test_engram_hash_primes_eos_248044_reset_and_dilated_conv_rollback(self) -> None:
        v_sizes, v_offs, padded = ref.build_ple_head_layout()
        self.assertEqual(len(v_sizes), 16)
        self.assertEqual(padded, ref.ENGRAM_NUM_ROWS)
        self.assertEqual(padded % 512, 0)

        mult = ref.build_ple_layer_multipliers()
        # Segment reset test: sequence [10, 20, EOS, 10, 20] must produce IDENTICAL hashes for the two [10, 20] pairs!
        seq = np.array([10, 20, ref.EOS_TOKEN_ID, 10, 20], dtype=np.int64)
        rows, _ = ref.engram_hash_sequence(seq, mult, v_sizes, v_offs)
        np.testing.assert_array_equal(rows[0], rows[3])
        np.testing.assert_array_equal(rows[1], rows[4])

        # Dilated Conv1D (K=4, dilation=3, short_conv_state_len=9) + 0-ULP rollback
        cfg = loader.SyntheticConfig(num_layers=2)
        wp = loader.build_synthetic_ple_weights(cfg)
        rng = np.random.default_rng(44)
        hc_h = cfg.hc_count * cfg.hidden_dim
        X_seq = rng.normal(0.0, 0.5, size=(12, hc_h)).astype(np.float32)
        E_seq = rng.normal(0.0, 0.5, size=(12, cfg.ple_embed_dim)).astype(np.float32)

        st_ref = ref.PLEState.zeros(hc_hidden=hc_h)
        for t in range(11):
            ref.ple_step(X_seq[t], 100 + t, E_seq[t], wp, st_ref, hc_count=cfg.hc_count, hidden_size=cfg.hidden_dim)

        st_spec = ref.PLEState.zeros(hc_hidden=hc_h)
        for t in range(9):
            ref.ple_step(X_seq[t], 100 + t, E_seq[t], wp, st_spec, hc_count=cfg.hc_count, hidden_size=cfg.hidden_dim)
        snap = st_spec.snapshot()
        for t in range(9, 12):
            ref.ple_step(X_seq[t], 100 + t, E_seq[t], wp, st_spec, hc_count=cfg.hc_count, hidden_size=cfg.hidden_dim)
        st_spec.restore(snap)
        for t in range(9, 11):
            ref.ple_step(X_seq[t], 100 + t, E_seq[t], wp, st_spec, hc_count=cfg.hc_count, hidden_size=cfg.hidden_dim)

        self.assertEqual(st_spec.conv_state.shape, (hc_h, 9))
        self.assertEqual(st_spec.conv_state.tobytes(), st_ref.conv_state.tobytes())
        self.assertEqual(st_spec.prev_context.tobytes(), st_ref.prev_context.tobytes())

    def test_mtp_layer0_and_philox_determinism(self) -> None:
        model = loader.build_synthetic_model(num_layers=1)
        cfg = model["config"]
        mtp_qsa = ref.QSAState(k_idx_tail=np.zeros((cfg.compress_ratio, cfg.idx_head_dim), dtype=np.float32))
        emb = model["embed_tokens"][5]
        h_prev = model["embed_tokens"][6]
        h_mtp, r_logits, topk = ref.mtp_layer0_step(
            emb, h_prev, pos=0, mtp_weights=model["mtp"], mtp_qsa_state=mtp_qsa,
            hc_count=cfg.hc_count, num_q_heads=cfg.qsa_q_heads, num_kv_heads=cfg.qsa_kv_heads,
            head_dim=cfg.qsa_head_dim, rotary_dim=cfg.qsa_rotary_dim, idx_n_heads=cfg.idx_n_heads,
            idx_head_dim=cfg.idx_head_dim, indexer_budget=cfg.indexer_budget, compress_ratio=cfg.compress_ratio,
        )
        self.assertEqual(h_mtp.shape, (cfg.hidden_dim,))
        self.assertEqual(topk.shape, (cfg.top_k,))
        self.assertTrue(np.all(np.isfinite(h_mtp)))
        self.assertTrue(np.all(np.isfinite(r_logits)))

        u1 = ref.philox_uniform_f32(123, 0xCAFEBABE)
        u2 = ref.philox_uniform_f32(123, 0xCAFEBABE)
        self.assertEqual(u1, u2)
        self.assertTrue(0.0 <= u1 < 1.0)


if __name__ == "__main__":
    unittest.main()
