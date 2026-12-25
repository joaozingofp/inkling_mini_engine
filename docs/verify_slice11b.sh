#!/usr/bin/env bash
# Log out of Wayland first. Run from a local Linux virtual console.
set -euo pipefail
umask 077
if [[ ! -t 0 || ! -t 1 || ! $(tty) =~ ^/dev/tty[0-9]+$ ||
      -n ${DISPLAY:-} || -n ${WAYLAND_DISPLAY:-} || ${XDG_SESSION_TYPE:-tty} != tty ]] ||
   pgrep -u "$UID" -x 'kwin_wayland|gnome-shell|sway|Hyprland' >/dev/null; then
    echo 'Log out of Wayland and the graphical desktop first, then run on a physical TTY.' >&2
    exit 1
fi
cd /home/marcos/Downloads/inkling_mini_engine
export RADV_EXPERIMENTAL=transfer_queue
store=/home/marcos/Downloads/qwen4_store
primary=${SLICE11B_BUDGET:-1024}
case "$primary" in
    1024) checks=(2000 1024); tails=(512 1024) ;;
    512) checks=(512); tails=(512)
        [[ ${REFERENCE_BUDGET:-0} != 1 ]] || { echo 'Reference matrix requires the full verification mode.' >&2; exit 1; } ;;
    *) echo 'SLICE11B_BUDGET must be 512 or 1024' >&2; exit 1 ;;
esac
logs=$(mktemp -d)
echo "Primary RAM 4.5-bpw budget $primary" | tee "$logs/summary.txt"
if [[ $primary == 512 ]]; then
    echo 'Reduced run only. Skipping reference CRC, 1024 lifecycle and cross-budget checks.' | tee -a "$logs/summary.txt"
fi
echo "Private logs and ERT snapshots in $logs"
model=$store/qwen4_35b_a3b_dense8_4o6.q4k
engram=$store/qwen4_35b_a3b_q8_0.engram
manifest=$store/ert_manifest_option_c_hq3.json
for file in "$model" "$engram" "$manifest"; do [[ -r $file ]] || exit 1; done
common=(--mode headless-264k --model "$model" --engram "$engram" --ert-manifest "$manifest"
        --enable-headless-lfu --cpu-moe-int8 --pld --elastic-vram --draft-shortlist 49152)
spsc=${SPSC_PROMPT:-"Implement a bounded lock-free SPSC ring buffer in C++20. Explain the acquire and release memory orders and show a usage example."}
rdna=${RDNA_PROMPT:-"Explain how RDNA3 Wave32 occupancy and VGPR pressure affect memory bandwidth."}
run_decode() {
    local name=$1 budget=$2 log=$logs/$1.log
    shift 2
    [[ ! -e $log ]]
    echo "Running $name at budget $budget"
    ./build/qwen4_decode "${common[@]}" --ram-4p5-budget "$budget" "$@" >"$log" 2>&1 ||
        { tail -20 "$log"; exit 1; }
    grep -q 'sdma=dedicated' "$log" || { echo "Dedicated SDMA missing in $log"; exit 1; }
    grep -qw "ram_4p5_budget_effective=$budget" "$log" || {
        echo "Budget clamped in $log" >&2
        grep 'oom_guard' "$log" >&2 || true
        echo 'For a separate reduced run use SLICE11B_BUDGET=512 bash docs/verify_slice11b.sh' >&2
        exit 1
    }
    if grep -Eq '(disk_misses|hq2_promo_violations)=[1-9]' "$log"; then
        echo "Residency failure in $log"; exit 1
    fi
    if [[ $name == *-warm ]]; then grep -q 'loaded warm ERT state' "$log"; fi
    printf '%s ' "$log" | tee -a "$logs/summary.txt"
    (grep -E 'committed_tok_s=|\[replay\]|pass=1 |WHOLE-CB pure_gpu_ms' "$log" || true) |
        tail -1 | tee -a "$logs/summary.txt"
}
profile=(--mtp-depth 3 --prompt "$rdna" --profile-kernels)
run_decode warmup "$primary" "${profile[@]}" --profile-seq-len 0
if [[ $primary == 1024 ]]; then echo 'Reference fast prefill logits CRC32C 65479f2c'; fi
for budget in "${checks[@]}"; do
    for i in 1 2; do
        name=first-$budget-$i
        run_decode "$name" "$budget" --prompt "$spsc" --greedy --mtp-depth "$((i+1))" \
            --diag-first-token --dump-logits "$logs/$name.bin"
        [[ -s $logs/$name.bin ]]
        [[ $(grep -Ec 'pass=[01] .*changed=0 max_abs=0 ' "$logs/$name.log") == 2 ]]
        if [[ $budget == 2000 ]]; then
            [[ $(grep -Ec 'pass=[01] .*logits_crc=65479f2c ' "$logs/$name.log") == 2 ]]
        fi
    done
    cmp "$logs/first-$budget-1.bin" "$logs/first-$budget-2.bin"
done
if [[ $primary == 1024 ]]; then
    cmp -s "$logs/first-2000-1.bin" "$logs/first-1024-1.bin" ||
        echo 'Cross-budget logits differ. Compare active precision and router CRCs.'
fi
for pos in 0 110000; do
    run_decode gpu-$pos "$primary" "${profile[@]}" --profile-seq-len "$pos"
    run_decode cpu-$pos "$primary" "${profile[@]}" --profile-seq-len "$pos" --profile-cpu-layers
done
if [[ $primary == 1024 ]]; then
    ./build/test_elastic_vram_arena --tty-live-reset "$model" "$engram" "$manifest" \
        >"$logs/live-reset.log" 2>&1 || { tail -20 "$logs/live-reset.log"; exit 1; }
    grep 'live reset PASS' "$logs/live-reset.log" | tee -a "$logs/summary.txt"
fi
for budget in "${tails[@]}"; do
    run_decode tail-$budget "$budget" --prompt "$spsc" --greedy --mtp-depth 2 --max-new-tokens 512
    grep -E 'ram_4p5_budget_requested|prefill_restore_|borrowable_ram4p5_slots' "$logs/tail-$budget.log"
done
if [[ $primary == 1024 ]]; then
    # Verify logical heat restoration under a different RAM layout, in a private copy.
    run_decode cross-budget-seed 1024 --ert-state "$logs/cross-seed.ert" --prompt "$spsc" --greedy --max-new-tokens 64
    cp "$logs/cross-seed.ert" "$logs/cross-512.ert"
    run_decode cross-budget-load 512 --ert-state "$logs/cross-512.ert" --prompt "$spsc" --greedy --max-new-tokens 64
    grep -q 'loaded warm ERT state' "$logs/cross-budget-load.log"
fi
tokens=$(sed -n 's/^GENERATED_TOKENS: //p' "$logs/tail-$primary.log")
[[ $tokens =~ ^[0-9]+(,[0-9]+)+$ ]]
for pos in 0 110000; do
    for m in 2 3; do
        for policy in legacy weighted; do
            flag=--no-stall-weighted-lfu
            if [[ $policy == weighted ]]; then flag=--stall-weighted-lfu; fi
            Q4_RESIDENCY_LAYERS=1 run_decode "replay-$pos-$m-$policy" "$primary" "$flag" --tokens "$tokens" \
                --replay-m "$m" --profile-seq-len "$pos" --mtp-depth 3
        done
    done
done
budgets=("$primary")
if [[ ${REFERENCE_BUDGET:-0} == 1 ]]; then budgets+=(2000); fi
for budget in "${budgets[@]}"; do
    for depth in 2 3 auto; do
        for policy in legacy weighted; do
            key=$depth-$policy
            if [[ $budget != 1024 ]]; then key=$key-$budget; fi
            flag=--no-stall-weighted-lfu
            if [[ $policy == weighted ]]; then flag=--stall-weighted-lfu; fi
            [[ ! -e $logs/$key.ert ]]
            for turn in cold warm; do
                run_decode "$key-$turn" "$budget" "$flag" --mtp-depth "$depth" --ert-state "$logs/$key.ert" \
                    --prompt "$spsc" --greedy --max-new-tokens 512
                [[ -s $logs/$key.ert ]]
            done
        done
        for turn in cold warm; do
            suffix=
            if [[ $budget != 1024 ]]; then suffix=-$budget; fi
            if ! diff -q <(grep '^GENERATED_TOKENS:' "$logs/$depth-legacy$suffix-$turn.log") \
                         <(grep '^GENERATED_TOKENS:' "$logs/$depth-weighted$suffix-$turn.log") >/dev/null; then
                echo "$depth $budget $turn greedy continuations differ" | tee -a "$logs/summary.txt"
            fi
        done
    done
done
sample=(--stall-weighted-lfu --mtp-depth auto --prompt "$rdna" --max-new-tokens 128)
run_decode greedy "$primary" "${sample[@]}" --greedy
run_decode stochastic "$primary" "${sample[@]}" --temperature 1.0 --top-k 20 --top-p 0.95
echo "Summary in $logs/summary.txt. Starting clean server with $logs/serve.ert"
[[ ! -e $logs/serve.ert ]]
./build/qwen4_serve "${common[@]}" --ram-4p5-budget "$primary" --stall-weighted-lfu \
    --mtp-depth auto --turn-boundary-nvme-promo 48 --host 127.0.0.1 --port 8080 \
    --ert-state "$logs/serve.ert" 2>&1 | tee "$logs/serve.log" |
    awk '{print; fflush()} /sdma=fallback/ {print "ERROR dedicated queue unavailable"; exit 1}'
