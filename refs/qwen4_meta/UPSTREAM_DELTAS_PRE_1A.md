# Upstream Qwen4-35B-A3B-FP8 Verified Math & Pre-1A Patch Spec

> **Sources Verified On Disk:**
> - `refs/qwen4_meta/config.json` (`Qwen/Qwen4-35B-A3B-FP8`)
> - `refs/qwen4_meta/model.safetensors.index.json` (`64,361` keys)
> - `refs/qwen4_meta/encoding_qwen4.py`
> - `refs/qwen4_meta/modeling_qwen4_moe.py` (`huggingface/transformers` `main`)
> - `refs/qwen4_meta/configuration_qwen4_moe.py`

---

## 1. `-FP8` Checkpoint Precision Bonus (`config.json` `quantization_config`)

Every dense weight in `Qwen/Qwen4-35B-A3B-FP8` (`56.63 GiB`) is **native BF16** (`modules_to_not_convert`):
- `lm_head`, `embed_tokens`
- `hyper_connection_mixer`, all `layers.*.attn_hyper_connection.*`, all `layers.*.mlp_hyper_connection.*`
- all `linear_attn.*` and `self_attn.*` (incl. `indexer.index_qk_proj`)
- all `mlp.gate`, `mlp.shared_expert.*`, `mlp.shared_expert_gate`
- `layers.1.ple.{conv1d, key_proj, value_proj}`
- all dense `mtp.*` weights

Only **routed MoE experts** (`layers.*.mlp.experts.*` + `mtp.layers.0.mlp.experts.*`, `weight_scale_inv` `128×128` block-FP8) and **`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`** (with `ngram_embedding.weight_scale`) require FP8 dequantization in `q4_packer` / `engram_packer`.

---

## 2. Exact Upstream Formulas & Six Pre-1A Patches for `IMPLEMENTATION_PLAN_QWEN4.md` (v1.2)

### Patch 1 — RMSNorm (`+1.0`) vs. Gated DeltaNet `sigmoid(z_t)` Output Gate
- **`Qwen4MoeTextRMSNorm` (`modeling_qwen4_moe.py:76-96`):** Zero-centered RMSNorm: `out = rsqrt(mean(x^2) + 1e-6) * x * (1.0 + weight)` (with optional `group_size = 2048` across 4-stream `[8192]` HC/PLE norms).
- **`Qwen4MoeTextRMSNormGated` (`modeling_qwen4_moe.py:104-120`, `line 496`):** Standard RMSNorm (**NO `+1.0` offset**, `weight` initialized to `1.0`) followed by **`sigmoid(z_t)`** (`config.output_gate_type = "sigmoid"` overrides `hidden_act = "silu"`):
  `y_t = (weight * RMSNorm(o_t)) * sigmoid(z_t)`.

### Patch 2 — QSA `2×` Gated `q_proj` + Exact `PINNED_STATIC` VRAM Recount
- **`Qwen4MoeTextAttention` (`modeling_qwen4_moe.py:1411-1488`):**
  - `q_proj` projects `[2048 → 16 × 256 × 2 = 8,192]`; split per head via `chunk(2, dim=-1)` into `query_states [16, 256]` and `gate [16, 256]`.
  - Apply `q_norm` and `k_norm` (`Qwen4MoeTextRMSNorm`, `+1.0`, `head_dim = 256`) BEFORE partial M-RoPE (`64` dims rotated, `[64..255]` untouched).
  - After sparse attention: `attn_output = attn_output.reshape(..., 4096) * sigmoid(gate)` → `o_proj`.
- **Exact `PINNED_STATIC` Recount (from `model.safetensors.index.json`):**
  - `lm_head` (`Q8_0` block-32, `248,320 × 2048`): `515.3 MiB`
  - `30 ×` Gated DeltaNet dense (NVFP4 + FP16/FP32 scalars/conv/norms): `552.0 MiB`
  - `10 ×` QSA dense incl. `2× q_proj` (`+45 MiB`) & `index_qk_proj` (NVFP4): `153.3 MiB`
  - `40 ×` Shared Expert (NVFP4) + Router + `shared_expert_gate` (FP16): `107.9 MiB`
  - `81 ×` HyperConnection mixers (`input_mix_weight_{down,up}` `[256, 8192] + [8192, 256]` = `339.7M` params → **`182.3 MiB` NVFP4** — MUST be NVFP4, not `685 MiB` BF16! + `80 × block_inject_weight` FP16 `5.0 MiB` + `hc_norm` `1.3 MiB`): `188.6 MiB`
  - `layers.1` PLE (`key_proj`, `value_proj` NVFP4 + `conv1d`/norms): `11.6 MiB`
  - **Total `PINNED_STATIC` = `1,528.7 MiB` → lock ceiling at `1,560 MiB`** (`+180 MiB` vs v1.1 `1,380 MiB`).
  - **Headless 264k MTP Impact:** Still **0 disk experts** under both actual `36 KiB`-page KV (`~2,208` hot / `8,032` cold = `10.36 GiB` RAM, `>= 2.72 GiB` free DDR4 even with `256 MiB` Engram LRU) and conservative `2,048 MiB` KV (`1,970` hot / `8,270` cold = `10.66 GiB` RAM, `>= 2.42 GiB` free DDR4 with `256 MiB` Engram LRU; `1,970 >= 1,024` boundary-pinned `L0/L1/L38/L39` experts).

### Patch 3 — MTP Layer 0 Architecture (`full_attention` QSA + `256` Routed Experts + HC)
- `config.json` & `model.safetensors.index.json` confirm:
  - `mtp.layer_types = ["full_attention"]` (QSA — drop any GDN MTP branch!).
  - `mtp_use_dedicated_embeddings = false`; fusion uses `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden`, `mtp.fc_embedding` (`[2048, 2048]`), `mtp.fc_hidden` (`[2048, 2048]`).
  - `mtp.layers.0` has full QSA (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`, `indexer.*`), `attn_hyper_connection`, `mlp_hyper_connection`, `mtp.hyper_connection_mixer`, `mlp.gate`, `mlp.shared_expert.*`, `shared_expert_gate`, AND **`256` routed experts** (`mtp.layers.0.mlp.experts.0..255`).
  - **Size:** `256 × 1.691 MiB = 433.0 MiB` (NVFP4) + `~42 MiB` dense = **`~475 MiB <= 650 MiB` `MTP_HEAD`**.
  - Size QSA page tables & `qsa_idx_tail_buf` for **11 QSA layers** (`0..9` main + `10` MTP); point rollback WG `41` strictly to MTP's QSA indexer tail (`layer 10`).

### Patch 4 — Exact 4-Stream HyperConnections (`Qwen4MoeTextGatedResidual`, NOT Sinkhorn-Knopp)
- **`modeling_qwen4_moe.py:1491-1520, 1547-1572, 1662-1676`:**
  - Input expansion: `X_0 = embed_tokens(tok).repeat(1, 1, 4)` (`[4, 2048]`).
  - Each `Qwen4MoeTextGatedResidual` (`hc_lowrank = 256`):
    1. `h_norm = hc_norm(X)` (group RMSNorm `+1.0`, `group_size = 2048`)
    2. `w = sigmoid(W_up @ silu((W_down @ h_norm) / 4.0))` (`[8192] → [256] → [8192]`, reshaped `[4, 2048]`)
    3. `mixed_input = mean_{s=0..3}(w[s] ⊙ h_norm[s])` (`[2048]`)
    4. For sublayers (`use_combine = True`): `inj = 2.0 * sigmoid((W_inj @ h_norm) / 4.0)` (`[4]` scalars), post-sublayer update: `X_next[s] = X[s] + inj[s] * sublayer_out`.
  - **Final Readout (`hyper_connection_mixer`, `use_combine = False`, `line 1675`):** Replaces static `0.25 * sum(X_40)` with `hyper_connection_mixer(X_40)` (steps 1–3 above; **NO extra final RMSNorm** after `hyper_connection_mixer` before `lm_head`!).

### Patch 5 — Exact `layers.1` PLE / Engram (`Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer`)
- **`modeling_qwen4_moe.py:750-990, 1547-1550`:**
  - **Placement:** Runs at the **ENTRY of 0-indexed `layers.1`** (BEFORE `layers.1.attn_hyper_connection` & `layers.1` DeltaNet!) → `X = X + ple(X, ple_input_ids, cache)`. Engram I/O hides behind **Layer 0 ONLY**.
  - **Hashing (`lines 750-794, 809-902`):**
    - Pad / segment-reset token = **`eos_token_id = 248044`** (NOT `0`!). `_shift_right_ignore_eos` resets n-gram history at any `248044`.
    - `16` head primes = `_find_nth_prime_after(9_999_999, 1..16)` (`padded_vocab_size = 160,003,584`, divisible by `512`); `layer_multipliers` from `_build_layer_multipliers(248320, 3, 0, seed)` (also stored verbatim as checkpoint buffers `layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`).
    - Bigram (`h ∈ 0..7`): `((t_0 * m_0) ^ (t_{-1} * m_1)) % V_h + offset_h`; Trigram (`h ∈ 8..15`): `((t_0 * m_0) ^ (t_{-1} * m_1) ^ (t_{-2} * m_2)) % V_h + offset_h`.
  - **Sharding:** `engram_packer` concatenates `ngram_embedding.shard_0..127` in order and applies `ngram_embedding.weight_scale` before `Q8_0_BLK32` packing.
  - **Gating & Dilated Conv1D (`lines 928-990`):**
    - `conv_kernel_size = 4`, **`conv_dilation = ngram_size = 3`** → **`short_conv_state_len = (4 - 1) * 3 = 9` tokens** (`9 × 8,192 × 2 B = 144 KiB` FP16 or `288 KiB` FP32 — update `engram_conv_buf`, rollback snapshot, and `.kvc` v2 `engram_conv1d_bytes`!).
    - `key_normed = norm_key(key_proj(E))` (`[4, 2048]`, `+1.0`), `value = value_proj(E)` (`[2048]`), `query_normed = norm_query(X)` (`[4, 2048]`, `+1.0`).
    - `g = (key_normed * query_normed).sum(-1, keepdim=True) / sqrt(2048)` → **signed-sqrt compression**: `g = sqrt(max(|g|, 1e-6)) * sign(g)` → `gated_val = sigmoid(g) * value.unsqueeze(-2)`.
    - `out = gated_val + causal_conv1d_silu(norm_conv(gated_val), K=4, dilation=3)`.

### Patch 6 — Exact QSA Partial M-RoPE & `index_qk_proj` Compression Order
- **`modeling_qwen4_moe.py:1292-1360` + `config.json`:**
  - `partial_rotary_factor = 0.25` (`64` dims of `256`), `rope_theta = 10_000_000`, `mrope_interleaved = true` (`mrope_section = [11, 11, 10]` = `32` pairs). For text-only Phase 1 (`pos_t == pos_h == pos_w`), interleaved M-RoPE collapses identically to 1D partial RoPE over dims `[0..63]` (`[64..255]` passthrough).
  - **`index_qk_proj` (`[2048 → 640]`):** Output slice order is **`[q_idx: 4 × 128 = 512, k_idx: 1 × 128 = 128]`**.
  - `q_idx`: `q_layernorm(q)` (`+1.0`) → `apply_rotary_pos_emb(q, cos, sin)` (`64` dims rotated of `128`).
  - `k_idx` block-4 compression (`indexer_compress_ratio = 4`): **mean-pool 4 raw `k` vectors in FP32 → `k_layernorm` (`+1.0`) → `apply_rotary_pos_emb` using the group-start token's `(cos_0, sin_0)`**!
  - **Indexer Score (`line 1356-1357`):** `scores = relu(q_idx @ k_idx^T).sum(head=0..3) / sqrt(128.0)`.
