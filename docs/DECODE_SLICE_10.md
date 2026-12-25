# Decode Slice 10 measurements and headless verification

## RX 7600 desktop parity runs

Representative synthetic cold-pool runs, in µs / GB/s per dispatch. The dense tests rotate through 160 MiB. Clocks were uncontrolled. Treat small differences as inconclusive.

| Kernel | M | Before | Candidate |
|---|---:|---:|---:|
| GDN in | 4 | 174.8 / 154.4 | 179.4 / 150.5 |
| QSA QKV + index | 4 | 148.7 / 144.2 | 146.4 / 146.5 |
| LM head | 4 | 2965.9 / 182.2 | 3094.0 / 174.7 |
| GDN out | 1 | 38.4 / 231.9 | 39.6 / 224.8 |
| GDN out | 2 | 54.2 / 164.6 | 45.9 / 194.1 |
| GDN out | 3 | 64.6 / 138.0 | 61.2 / 145.7 |
| GDN out | 4 | 69.7 / 127.8 | 73.2 / 121.8 |
| HC down | 1 | 12.2 / 183.2 | 12.6 / 176.8 |
| HC down | 2 | 13.8 / 161.0 | 13.6 / 164.3 |
| HC down | 3 | 16.0 / 139.3 | 17.4 / 128.1 |
| HC down | 4 | 18.9 / 118.0 | 19.6 / 113.7 |

The LM comparison uses packed vs padded input in one run. Production keeps packed LM input. Padding did not establish that L0 conflicts caused the slowdown. The paired M4 experiments failed speed, register or exactness gates. Dense FP32 shared unpack remains enabled only for the multi-row M2/M3 path. The M1 bitwise comparison passed, but the CPU reference difference reached 4.578e-5 in GDN out, also seen before the changes.

## MoE down projection

40 layers × 6 experts from 256 planes (144 MiB pool). Times are ms per sweep. The 4-row variant uses grid.x = 512 in direct and indirect dispatches. All 15 masks matched bitwise.

| M | 16 rows ms / GB/s | 8 rows ms | 4 rows ms / GB/s |
|---|---:|---:|---:|
| 1 | 0.823 / 172.1 | 0.903 | 0.690 / 205.2 |
| 2 | 0.876 / 161.6 | 0.945 | 0.758 / 186.8 |
| 3 | 0.946 / 149.6 | 1.016 | 0.814 / 173.9 |
| 4 | 1.136 / 124.6 | 1.145 | 0.863 / 164.1 |

| ACO family, M1–4 | Wave | VGPR | Waves/SIMD | Spills | Scratch | Cycle reads |
|---|---:|---:|---:|---:|---:|---:|
| GDN in, QSA QKV, LM Q8 | 32 | 64 | 16 | 0/0 | 0 B | 0 |
| Dense Q8 | 32 | 64 | 16 | 0/0 | 0 B | 0 |
| MoE NVFP4 down | 32 | 64 | 16 | 0/0 | 0 B | 0 |

## Headless TTY only

Log out of the graphical desktop first. Switching consoles alone leaves desktop memory allocated. The shell guard checks only the current terminal. The original Slice 9 prompt text was unavailable. Set SPSC_PROMPT and RDNA_PROMPT to the originals for exact comparisons. Token counts are generation limits. Each depth gets a separate fresh ERT file, then reuses it.

```bash
(
set -euo pipefail
[[ -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} && $(tty) =~ ^/dev/tty[0-9]+$ ]] || exit 1
cd /home/marcos/Downloads/inkling_mini_engine
store_root=/home/marcos/Downloads/qwen4_store
state_dir=$(mktemp -d)
echo "Logs and ERT files in $state_dir"
common=(--mode headless-264k --model "$store_root/qwen4_35b_a3b_dense8_4o6.q4k"
        --engram "$store_root/qwen4_35b_a3b_q8_0.engram"
        --ert-manifest "$store_root/ert_manifest_option_c_hq3.json"
        --enable-headless-lfu --ram-4p5-budget 2000 --pld --cpu-moe-int8)
decode=(./build/qwen4_decode "${common[@]}")
SPSC_PROMPT=${SPSC_PROMPT:-"Implement a bounded lock-free SPSC ring buffer in C++20. Explain the acquire and release memory orders and show a usage example."}
RDNA_PROMPT=${RDNA_PROMPT:-"Explain how RDNA3 Wave32 occupancy and VGPR pressure affect memory bandwidth."}
profile=("${decode[@]}" --mtp-depth 3 --profile-kernels --prompt "$RDNA_PROMPT")
"${profile[@]}" --profile-seq-len 0 >"$state_dir/warmup.log" 2>&1
for pos in 0 110000; do
    "${profile[@]}" --profile-seq-len "$pos" 2>&1 | tee "$state_dir/profile-$pos.log"
done
for depth in 2 3; do
    for turn in cold warm; do
        "${decode[@]}" --mtp-depth "$depth" --ert-state "$state_dir/m$depth.ert" \
            --prompt "$SPSC_PROMPT" --greedy --max-new-tokens 512 2>&1 | tee "$state_dir/m$depth-$turn.log"
    done
done
rdna=("${decode[@]}" --mtp-depth 3 --prompt "$RDNA_PROMPT" --max-new-tokens 128)
"${rdna[@]}" --greedy 2>&1 | tee "$state_dir/greedy.log"
"${rdna[@]}" --temperature 1.0 --top-k 20 --top-p 0.95 2>&1 | tee "$state_dir/stochastic.log"
./build/qwen4_serve "${common[@]}" --mtp-depth 3 --turn-boundary-nvme-promo 48 \
    --host 127.0.0.1 --port 8080 --ert-state "$state_dir/m3.ert"
)
```

Compare M1–4 WHOLE-CB pure_gpu_ms, MoE bandwidth, QSA indexer times and engram_l1_poll, engram_l1_kv_gemv and engram_l1_gate_conv. Synthetic sequence lengths measure cost only. They cannot establish long-context retrieval accuracy or KLD.
