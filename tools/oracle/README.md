# Qwen4-35B-A3B Milestone 1A Reference Oracle (`tools/oracle/`)

Pure Python + NumPy (+ `safetensors`, plus `tiktoken` for real HF checkpoints) reference oracle,
HQ-4/HQ-5 4-slice KLD gate, binary `.q4fx`/`.q4rtr` fixture generators, and `q4_packer` ABI bridge.

## Modules
- `q4_ref_math.py`: Exact `refs/qwen4_meta/modeling_qwen4_moe.py` parity (RMSNorm `+1.0`,
  GDN `RMSNormGated` plain-weight + `sigmoid(z_t)`, 4-stream `Qwen4MoeTextGatedResidual` HC +
  `hyper_connection_mixer` with NO extra final RMSNorm, Gated DeltaNet FP32 recurrence & 0-ULP
  rollback, QSA 2x gated `q_proj` + partial M-RoPE `64/256` + `index_qk_proj` block-4 compression
  + Top-512 selection + 11 QSA layers rollback, `layers.1` entry PLE/Engram with `eos_token_id=248044`
  reset + signed-sqrt gate + `K=4, d=3` dilated conv1d, MTP Layer 0, NVFP4 4.5-bpw & zero-preserving
  `Q3_SYM_E4M3` 3.5-bpw & `Q8_0_BLK32` 136 B/row & 128x128 block-FP8 quant/dequant, HQ-1..HQ-5 guards).
- `hf_qwen4_loader.py`: BF16 + 128x128 block-FP8 safetensors loader, `refs/qwen4_meta/encoding_qwen4.py`
  chat encoder integration, 256-prompt deterministic tokenizer checksum (hard-rejecting `tokenizer-compat/`),
  and `--synthetic` 1L/40L stress fixture generator.
- `q4_golden_gen.py`: `.q4fx` v1 binary golden fixture writer & validator (`include/qwen4/oracle_abi.h`).
- `q4_trace_extractor.py`: `.q4rtr` v1 binary router trace writer & validator (`include/qwen4/oracle_abi.h`).
- `q4_packer_iface.py`: `Q4kFileHeader` / `EngramFileHeader` binary ABI parsers & `q4_packer`/`q4_inspect` bridge.
- `q4_kld_gate.py`: HQ-4 4-slice KLD/OOD shift gate (`in-dist <= 0.055`, `OOD <= 0.072`),
  sensitivity/spectral-tail hot-expert scorer, and NVFP4-HC vs Q8_0-HC ablation hook.

## Running Milestone 1A Oracle Tests
```bash
python3 -m unittest discover -s tools/oracle/tests -v
```
Or via CTest:
```bash
ctest --test-dir build --output-on-failure -L 1A
```
