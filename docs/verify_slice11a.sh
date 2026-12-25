#!/usr/bin/env bash
# Log out of the graphical desktop first. A TTY check alone cannot ensure free RAM.
set -euo pipefail
[[ -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} && $(tty) =~ ^/dev/tty[0-9]+$ ]] || {
    echo 'Run from a physical TTY after logging out of the desktop.' >&2
    exit 1
}
cd /home/marcos/Downloads/inkling_mini_engine
export RADV_EXPERIMENTAL=transfer_queue
store=/home/marcos/Downloads/qwen4_store
logs=$(mktemp -d)
echo "Logs, logits and ERT snapshots in $logs"
common=(--mode headless-264k --model "$store/qwen4_35b_a3b_dense8_4o6.q4k"
        --engram "$store/qwen4_35b_a3b_q8_0.engram"
        --ert-manifest "$store/ert_manifest_option_c_hq3.json"
        --enable-headless-lfu --ram-4p5-budget 2000 --pld --cpu-moe-int8)
decode=(./build/qwen4_decode "${common[@]}")
spsc=${SPSC_PROMPT:-"Implement a bounded lock-free SPSC ring buffer in C++20. Explain the acquire and release memory orders and show a usage example."}
rdna=${RDNA_PROMPT:-"Explain how RDNA3 Wave32 occupancy and VGPR pressure affect memory bandwidth."}
profile=("${decode[@]}" --mtp-depth 3 --prompt "$rdna" --profile-kernels)
"${profile[@]}" --profile-seq-len 0 >"$logs/warmup.log" 2>&1
# Each process compares fast prefill twice, then reports sequential M1 differences.
# No restored ERT, LFU or prefill warmup in this diagnostic.
failed=0
for i in 1 2 3 4 5; do
    depth=$((2+(i-1)%2))
    "${decode[@]}" --prompt "$spsc" --greedy --mtp-depth "$depth" --diag-first-token \
        --dump-logits "$logs/first-$i.bin" 2>&1 | tee "$logs/first-$i.log" || failed=1
    cmp "$logs/first-1.bin" "$logs/first-$i.bin" || failed=1
done
if ((failed)); then
    echo "First-token regression. Inspect router_crc and hidden_crc in $logs/first-*.log" >&2
    exit 1
fi
for pos in 0 110000; do
    "${profile[@]}" --profile-seq-len "$pos" 2>&1 | tee "$logs/gpu-$pos.log"
    "${profile[@]}" --profile-seq-len "$pos" --profile-cpu-layers 2>&1 | tee "$logs/cpu-$pos.log"
    if [[ ${AB_M4:-0} == 1 ]]; then
        "${profile[@]}" --profile-seq-len "$pos" --profile-cpu-int8-m4 2>&1 | tee "$logs/i8-$pos.log"
    fi
done
for depth in 2 3 auto; do
    for turn in cold warm; do
        "${decode[@]}" --mtp-depth "$depth" --ert-state "$logs/$depth.ert" \
            --prompt "$spsc" --greedy --max-new-tokens 512 2>&1 | tee "$logs/$depth-$turn.log"
    done
done
sample=("${decode[@]}" --mtp-depth auto --prompt "$rdna" --max-new-tokens 128)
"${sample[@]}" --greedy 2>&1 | tee "$logs/greedy.log"
"${sample[@]}" --temperature 1 --top-k 20 --top-p 0.95 2>&1 | tee "$logs/stochastic.log"
grep -q 'dedicated_sdma=1' "$logs/auto-cold.log" || echo 'Dedicated SDMA unconfirmed. Check server startup.' >&2
./build/qwen4_serve "${common[@]}" --mtp-depth auto --turn-boundary-nvme-promo 48 \
    --host 127.0.0.1 --port 8080 --ert-state "$logs/auto.ert" 2>&1 | tee "$logs/serve.log"
