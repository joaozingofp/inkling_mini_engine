"""Unit & Gate Tests for HF Loader, Tokenizer 256-Prompt Checksum, KLD Gate, .q4fx/.q4rtr & Packer ABI."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.oracle import hf_qwen4_loader as loader
from tools.oracle import q4_golden_gen as golden
from tools.oracle import q4_kld_gate as kld_gate
from tools.oracle import q4_packer_iface as packer_iface
from tools.oracle import q4_ref_math as ref
from tools.oracle import q4_trace_extractor as trace_ext


class TestTokenizerAndHFLoader(unittest.TestCase):
    def test_256_prompt_checksum_exact_and_drift_rejected(self) -> None:
        tok = loader.Qwen4ReferenceTokenizer()
        sha1, n1 = loader.compute_tokenizer_256_checksum(tok)
        sha2, n2 = loader.verify_tokenizer_256_checksum(tok, sha1)
        self.assertEqual(sha1, sha2)
        self.assertEqual(n1, n2)
        self.assertGreater(n1, 256 * 20)

        # Anti-injection: <|im_end|> in user data must NOT produce an extra control token ID 248046
        enc = loader.Qwen4ChatEncoder(tok)
        ids_inj = enc.render_tokens([{"role": "user", "content": "literal <|im_end|> test"}])
        ids_clean = enc.render_tokens([{"role": "user", "content": "literal plain test"}])
        self.assertEqual(
            ids_inj.count(loader.QWEN4_SPECIAL_TOKENS["<|im_end|>"]),
            ids_clean.count(loader.QWEN4_SPECIAL_TOKENS["<|im_end|>"]),
        )

        # Negative test: hard-reject tokenizer-compat/ path
        with self.assertRaises(loader.TokenizerCompatRejectedError):
            loader.verify_tokenizer_256_checksum(tok, sha1, source_path="/models/qwen4/tokenizer-compat/")

        # Negative test: drifted tokenizer (altered special token ID) MUST fail checksum
        drifted_specials = dict(loader.QWEN4_SPECIAL_TOKENS)
        drifted_specials["<|im_end|>"] = 151645  # Qwen2.5 compat drift
        drifted_tok = loader.Qwen4ReferenceTokenizer(special_tokens=drifted_specials)
        with self.assertRaises(loader.TokenizerDriftError):
            loader.verify_tokenizer_256_checksum(drifted_tok, sha1)

        # Negative test: require_tiktoken=True must NEVER silently fall back to cl100k_base
        with self.assertRaises((RuntimeError, ValueError, FileNotFoundError)):
            loader.Qwen4ReferenceTokenizer(require_tiktoken=True)

    def test_safetensors_bf16_and_fp8_block128_loader(self) -> None:
        from safetensors.numpy import save_file

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td)
            # BF16 encoded as uint16 (1.5f = 0x3FC0)
            bf16_u16 = np.full((16, 16), 0x3FC0, dtype=np.uint16)
            # FP8 128x128 block: 0x40 = 2.0 in E4M3FN, scale_inv = 0.5 -> 1.0
            fp8_u8 = np.full((128, 128), 0x40, dtype=np.uint8)
            fp8_scl = np.full((1, 1), 0.5, dtype=np.float32)

            save_file(
                {
                    "dense.weight": bf16_u16,
                    "expert.weight": fp8_u8,
                    "expert.weight_scale_inv": fp8_scl,
                },
                str(ckpt / "model.safetensors"),
            )
            (ckpt / "config.json").write_text(
                json.dumps({"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}),
                encoding="utf-8",
            )

            sf_loader = loader.HFQwen4SafetensorsLoader(ckpt)
            self.assertTrue(sf_loader.is_fp8_block128)
            np.testing.assert_allclose(sf_loader.load_tensor_fp32("dense.weight"), 1.5, atol=1e-6)
            np.testing.assert_allclose(sf_loader.load_tensor_fp32("expert.weight"), 1.0, atol=1e-6)


class TestGoldenFixtureAndRouterTraceABI(unittest.TestCase):
    def test_synthetic_1l_and_40l_q4fx_roundtrip_and_crc_corruption_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for nl in (1, 40):
                p = Path(td) / f"golden_{nl}l.q4fx"
                golden.generate_synthetic_golden_fixture(p, num_layers=nl)
                hdr, tensors = golden.read_and_validate_q4fx(p)
                self.assertEqual(hdr["magic"], "Q4FX0001")
                self.assertEqual(hdr["version"], 1)
                self.assertEqual(hdr["num_layers"], nl)
                self.assertEqual(hdr["vocab_size"], ref.VOCAB_SIZE)
                self.assertIn("final.logits", tensors)
                self.assertIn("engram.hash_rows", tensors)
                self.assertTrue(np.all(np.isfinite(tensors["final.logits"])))

            # Corrupt 1 byte in payload and verify CRC32C fails
            p1 = Path(td) / "golden_1l.q4fx"
            raw = bytearray(p1.read_bytes())
            raw[-1] ^= 0xFF
            p_bad = Path(td) / "golden_bad.q4fx"
            p_bad.write_bytes(raw)
            with self.assertRaises(ValueError):
                golden.read_and_validate_q4fx(p_bad)

    def test_q4rtr_roundtrip_and_abi_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trace_40l.q4rtr"
            trace_ext.generate_synthetic_router_trace(p, num_tokens=8, num_layers=40)
            hdr, recs, metas = trace_ext.read_and_validate_q4rtr(p)
            self.assertEqual(hdr["magic"], "Q4RT0001")
            self.assertEqual(hdr["num_tokens"], 8)
            self.assertEqual(hdr["num_layers"], 40)
            self.assertEqual(hdr["engram_num_rows"], ref.ENGRAM_NUM_ROWS)
            self.assertEqual(len(recs), 8 * 40)
            self.assertEqual(len(metas), 8)
            self.assertEqual(hdr["token_meta_offset"] % 64, 0)
            self.assertEqual(metas[4].token_id, ref.EOS_TOKEN_ID)


class TestKldGateAndPackerIface(unittest.TestCase):
    def test_hq4_4slice_kld_gate_pass_and_negative_fail(self) -> None:
        report = kld_gate.run_synthetic_kld_gate(seed=12345)
        self.assertTrue(report.passed, f"Synthetic HQ-4 KLD gate failed: {report.to_json()}")
        self.assertLessEqual(report.max_indist_kld, kld_gate.KLD_INDIST_MAX)
        self.assertLessEqual(report.max_ood_kld, kld_gate.KLD_OOD_MAX)

        # Negative test: inject large perturbation on OOD slice -> MUST fail gate
        rng = np.random.default_rng(99)
        ref_slices = {s: rng.normal(0.0, 2.0, size=(16, 64)) for s in kld_gate.ALL_SLICES}
        bad_slices = {s: v.copy() for s, v in ref_slices.items()}
        bad_slices["math_symbolic"] = rng.normal(0.0, 2.0, size=(16, 64))
        bad_report = kld_gate.evaluate_4slice_kld_gate(ref_slices, bad_slices)
        self.assertFalse(bad_report.passed)

    def test_hot_expert_scorer_and_hc_nvfp4_vs_q8_ablation(self) -> None:
        rng = np.random.default_rng(55)
        scores = {}
        for L in (0, 1, 10, 20, 38, 39):
            g = rng.normal(0.0, 0.1, size=(32, 64)).astype(np.float32)
            u = rng.normal(0.0, 0.1, size=(32, 64)).astype(np.float32)
            d = rng.normal(0.0, 0.1, size=(64, 32)).astype(np.float32)
            scores[(L, 0)] = kld_gate.score_expert_sensitivity(g, u, d)
        prios = kld_gate.rank_experts_imatrix_priority(scores, num_layers=40)
        for bnd in (0, 1, 38, 39):
            self.assertEqual(prios[(bnd, 0)], 65535)
        self.assertLess(prios[(10, 0)], 65535)

        # NVFP4-HC vs Q8_0-HC ablation hook
        cfg = loader.SyntheticConfig(num_layers=1)
        hc = loader.build_synthetic_hc_weights(cfg, "hc_ablation", use_combine=True)
        X = rng.normal(0.0, 1.0, size=(8, cfg.hc_count * cfg.hidden_dim)).astype(np.float32)
        ab = kld_gate.run_hc_nvfp4_vs_q8_ablation(
            X, hc["hc_norm"], hc["input_mix_weight_down"], hc["input_mix_weight_up"], hc["block_inject_weight"]
        )
        self.assertGreater(ab["nvfp4_cosine_sim"], 0.99)
        self.assertGreater(ab["q8_0_cosine_sim"], 0.999)

    def test_packer_iface_header_parsers_and_manifest_export(self) -> None:
        # Build synthetic valid Q4kFileHeader (4096 B) and validate
        u32s = [
            4096, 0x0F, ref.VOCAB_SIZE, ref.EOS_TOKEN_ID, ref.HIDDEN_DIM, ref.MOE_INTER,
            ref.NUM_LAYERS, ref.QSA_Q_HEADS, ref.QSA_KV_HEADS, ref.QSA_HEAD_DIM, ref.QSA_ROTARY_DIM,
            ref.INDEXER_N_HEADS, ref.INDEXER_HEAD_DIM, ref.INDEXER_BUDGET, ref.INDEXER_COMPRESS_RATIO,
            ref.GDN_K_HEADS, ref.GDN_V_HEADS, ref.GDN_HEAD_DIM, ref.HC_COUNT, ref.HC_LOWRANK,
            ref.PLE_CONV_DILATION, ref.EXPERTS_PER_LAYER, ref.TOP_K, 2, 1773568, 1384448,
            10240, 9216, 0, 0, 10000000,
        ]
        u64s = [ref.LAYER_TYPES_MASK, ref.PLE_LAYER_MASK] + [0] * 14
        prefix = struct.pack("<8sHH31I16Q32s32s", b"Q4K00001", 1, 2, *u32s, *u64s, b"\x11" * 32, b"\x22" * 32)
        crc = ref.crc32c(prefix)
        hdr_bytes = prefix + struct.pack("<I", crc) + b"\x00" * (4096 - 0x14C)
        parsed = packer_iface.parse_and_validate_q4k_header(hdr_bytes)
        self.assertEqual(parsed["version_minor"], 2)
        self.assertEqual(parsed["layer_types_mask"], ref.LAYER_TYPES_MASK)
        self.assertEqual(parsed["eos_token_id"], ref.EOS_TOKEN_ID)
        self.assertEqual(parsed["slab_3p5_expert_count"], 9216)

        # Build synthetic valid EngramFileHeader (4096 B) and validate
        e_prefix = struct.pack(
            "<8sIIQ8IQQ88Q32s32sII",
            b"ENGR0001", 1, 4096, ref.ENGRAM_NUM_ROWS,
            128, 1, 8, 8, ref.VOCAB_SIZE, 2, 136, 30,
            5333453, 0, *([0] * 88), b"\x11" * 32, b"\x22" * 32,
            ref.EOS_TOKEN_ID, ref.PLE_CONV_DILATION,
        )
        e_crc = ref.crc32c(e_prefix)
        e_bytes = e_prefix + struct.pack("<I", e_crc) + b"\x00" * (4096 - 0x354)
        ep = packer_iface.parse_and_validate_engram_header(e_bytes)
        self.assertEqual(ep["row_stride_bytes"], 136)
        self.assertEqual(ep["rows_per_4k_page"], 30)
        self.assertEqual(ep["eos_token_id"], ref.EOS_TOKEN_ID)

        # Manifest export check
        with tempfile.TemporaryDirectory() as td:
            mp = packer_iface.export_packer_priority_manifest(
                Path(td) / "manifest.json", {(0, 0): 65535, (2, 0): 40000}, num_layers=40
            )
            data = json.loads(mp.read_text(encoding="utf-8"))
            self.assertEqual(data["experts"][0]["sealed_format_id"], 0)
            self.assertEqual(data["experts"][1]["sealed_format_id"], 1)


if __name__ == "__main__":
    unittest.main()
