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
unset Q4_VERIFY_HEAD_DIR Q4_FORCE_FULL_LOGITS Q4_SINGLE_QUERY_INDEXER Q4_VERIFY_DIRECT_M1
store=/home/marcos/Downloads/qwen4_store
case "${1:-}" in
    --serve-only) primary=${SLICE12_BUDGET:-2000} ;;
    --replay-failure|--replay-split|--replay-lfu) primary=${SLICE12_BUDGET:-512} ;;
    '') primary=${SLICE12_BUDGET:-1024} ;;
    *) echo "Usage: $0 [--serve-only | --replay-failure BASE | --replay-split BASE COLD CACHED COLD_DIR | --replay-lfu BASE COLD CACHED [SPLIT_DIR]]" >&2; exit 1 ;;
esac
case "$primary" in
    1500|1800|2000)
        [[ ${1:-} == --replay-lfu || ${1:-} == --serve-only ]] ||
            { echo "$primary requires --replay-lfu or --serve-only" >&2; exit 1; } ;;
    1024) checks=(2000 1024); tails=(512 1024) ;;
    512) checks=(512); tails=(512)
        [[ ${REFERENCE_BUDGET:-0} != 1 ]] || { echo 'Reference matrix requires the full verification mode.' >&2; exit 1; } ;;
    *) echo 'SLICE12_BUDGET must be 512 or 1024 (also 1500, 1800 or 2000 for LFU replay or --serve-only)' >&2; exit 1 ;;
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
        --cpu-moe-int8 --pld --elastic-vram --draft-shortlist 49152)
if [[ ${1:-} == --replay-failure || ${1:-} == --replay-split || ${1:-} == --replay-lfu ]]; then
    base=${2:?Supply the capture prefix ending in failure-N or hit-N}
    [[ -s $base.prompt.u32 && -s $base.output.u32 ]]
    # Observe the actual console session before loading the model. No arguments or environment.
    {
        date -Is
        grep -E '^(MemAvailable|MemFree|Cached|SwapFree):' /proc/meminfo
        ps -eww -o pid,ppid,tty,stat,rss,comm,unit,uunit --sort=-rss
        echo 'Anonymous MiB by cgroup (parent totals include children)'
        find /sys/fs/cgroup/system.slice "/sys/fs/cgroup/user.slice/user-$UID.slice" \
            -name memory.stat -exec awk '$1 == "anon" && $2 >= 1048576 {
                printf "%.1f %s\n", $2 / 1048576, FILENAME
            }' {} + | sort -nr
    } >"$logs/headless-memory.txt" 2>&1 || echo 'Partial headless memory snapshot'
    export Q4_SINGLE_QUERY_INDEXER=1
    start=$(( ($(stat -c %s "$base.prompt.u32") + $(stat -c %s "$base.output.u32")) / 4 - 16 ))
    live=()
    if [[ -s $base.head.f32 && -r $(dirname "$base")/serve.log ]]; then
        name=$(basename "$base")
        id=${name##*-}
        tag=''
        if [[ $name == hit-* ]]; then tag='isolated '; fi
        onset=$(sed -n "s/^\[capture\] ${tag}id=$id .*onset=\([0-9]*\) .*/\1/p" "$(dirname "$base")/serve.log")
        [[ $onset =~ ^[0-9]+$ && onset -ge start && onset -lt start+16 ]] ||
            { echo 'Cannot align live head with replay window'; exit 1; }
        live=(--live-head "$base.head.f32" --live-pos "$onset")
    fi
    # All arms start from boot ERT without prefill warmup. Only --replay-lfu enables swaps.
    arms=(int8 repeat fp32)
    reference=$logs/fp32.bin
    split=()
    if [[ $1 != --replay-failure ]]; then
        [[ ( $# == 5 || ( $# == 4 && $1 == --replay-lfu ) ) && $3 =~ ^[1-9][0-9]{0,5}$ && $4 =~ ^[1-9][0-9]{0,5}$ ]] ||
            { echo 'Expected BASE COLD CACHED BASELINE_DIR'; exit 1; }
        (( $3 < $4 && $4 + 32 < $(stat -c %s "$base.prompt.u32") / 4 )) ||
            { echo 'Expected cold < cached and a suffix longer than 32 tokens'; exit 1; }
        baseline=int8
        arms=(split repeat)
        split=(--replay-split "$3" "$4")
        if [[ $# == 4 ]]; then
            # Establish a matched control when testing a new RAM budget.
            arms=(split repeat lfu lfu_repeat)
            reference=$logs/split.bin
        else
            if [[ $1 == --replay-lfu ]]; then
                baseline=split
                arms=(lfu lfu_repeat)
                suffix=$(( $(stat -c %s "$base.prompt.u32") / 4 - $4 ))
                grep -Fxq "[progress] Split cold=$3 cached=$4 suffix=$suffix" "$5/split.log" &&
                    grep -qw 'weighted_promos=0' "$5/split.log" &&
                    ! grep -Eq 'weighted_promos=[1-9]' "$5/split.log" ||
                    { echo 'Expected a matching split control without promotions'; exit 1; }
            fi
            reference=$5/$baseline.bin
            [[ -s $reference ]] && cmp "$reference" "$5/repeat.bin" &&
                grep -qw "ram_4p5_budget_effective=$primary" "$5/$baseline.log" &&
                grep -q "failure_replay.*start=$start rows=16" "$5/$baseline.log" ||
                { echo 'Replay baseline missing or incompatible'; exit 1; }
            boot=$(sed -n 's/^\[qwen4_ert\] Option C-HQ3 boot: \(.*\) elastic_dma=.*/\1/p' "$5/$baseline.log")
            [[ -n $boot ]] || exit 1
        fi
        echo "Split INT8 cold=$3 cached=$4 baseline=$reference mode=$1" | tee -a "$logs/summary.txt"
    fi
    pass=0
    echo "Replaying $(basename "$base") with $(($(stat -c %s "$base.prompt.u32") / 4)) prompt tokens and $(($(stat -c %s "$base.output.u32") / 4)) output tokens"
    for arm in "${arms[@]}"; do
        ((++pass))
        began=$SECONDS
        echo "[$pass/${#arms[@]}] $arm — loading model (log in $logs/$arm.log)"
        flags=("${split[@]}")
        if [[ $arm == lfu* ]]; then flags+=(--enable-headless-lfu --stall-weighted-lfu); fi
        if [[ $arm == fp32 ]]; then flags=(--cpu-moe-fp32); fi
        log=$logs/$arm.log
        Q4_REPLAY_PROGRESS=1 ./build/qwen4_decode "${common[@]}" "${flags[@]}" --mtp-depth 3 --no-prefill-warmup \
            --ram-4p5-budget "$primary" --tokens-in "$base.prompt.u32" \
            --replay-failure "$base.output.u32" --dump-logits "$logs/$arm.bin" 2>&1 |
            tee "$log" | sed -u -n '/^\[progress\]/p; /^\[failure_replay\]/p' ||
            { tail -20 "$log"; exit 1; }
        grep -q 'sdma=dedicated' "$log"
        grep -qw "ram_4p5_budget_effective=$primary" "$log"
        grep -q "failure_replay.*start=$start rows=16" "$log"
        if grep -Eq '(decode_disk_misses|hq2_promo_violations)=[1-9]' "$log"; then exit 1; fi
        layout=$(sed -n 's/^\[qwen4_ert\] Option C-HQ3 boot: \(.*\) elastic_dma=.*/\1/p' "$log")
        [[ -n $layout && $layout == "${boot:-$layout}" ]] || { echo 'Boot layout mismatch'; exit 1; }
        boot=$layout
        if [[ $arm == lfu* ]]; then
            echo "$arm $(grep 'weighted_promos=' "$log" | tail -1)" | tee -a "$logs/summary.txt"
            if ! grep -Eq 'weighted_promos=[1-9]' "$log" || grep -q 'execute_ram4p5_vram_swaps failed' "$log"; then
                echo 'LFU replay invalid. Check promotion counts and swap errors.'
                exit 1
            fi
        elif grep -Eq 'weighted_promos=[1-9]' "$log"; then
            echo 'Unexpected promotions in fixed replay'
            exit 1
        elif [[ $arm == repeat ]]; then
            echo "Checking INT8 determinism"
            cmp "$logs/${arms[0]}.bin" "$logs/repeat.bin" || { echo 'Fixed replay is nondeterministic'; exit 1; }
        fi
        echo "[$pass/${#arms[@]}] $arm completed in $((SECONDS - began))s"
    done
    echo "Comparing replay logits"
    if [[ $1 == --replay-lfu ]]; then
        # Stall weighting depends on measured waits. Keep both comparisons even if placement changes.
        echo 'Reference is split INT8 without swaps. Candidates enable stall-weighted LFU.' | tee -a "$logs/summary.txt"
        for arm in lfu lfu_repeat; do
            echo "Comparing $arm to control and live" | tee -a "$logs/summary.txt"
            python3 tools/compare_target_rows.py "$reference" "$logs/$arm.bin" --start "$start" --details "${live[@]}" |
                tee -a "$logs/summary.txt"
        done
        if cmp -s "$logs/lfu.bin" "$logs/lfu_repeat.bin"; then
            echo 'LFU rows are byte-identical.' | tee -a "$logs/summary.txt"
        else
            echo 'LFU rows differ. Comparing the two runs.' | tee -a "$logs/summary.txt"
            python3 tools/compare_target_rows.py "$logs/lfu.bin" "$logs/lfu_repeat.bin" --start "$start" --details |
                tee -a "$logs/summary.txt"
        fi
        echo "Replay complete in ${SECONDS}s. Summary in $logs/summary.txt"
        exit 0
    elif [[ $1 == --replay-split ]]; then
        echo 'Reference is cold INT8. Candidate is split INT8.' | tee -a "$logs/summary.txt"
    else
        echo 'Reference is CPU MoE FP32 activation arithmetic with quantized weights. Candidate uses CPU MoE INT8.' | tee -a "$logs/summary.txt"
    fi
    python3 tools/compare_target_rows.py "$reference" "$logs/${arms[0]}.bin" --start "$start" --details "${live[@]}" |
        tee -a "$logs/summary.txt"
    echo "Replay complete in ${SECONDS}s. Summary in $logs/summary.txt"
    exit 0
fi
run_server() {
    export Q4_VERIFY_REPETITION=1
    case "${SLICE12_DIAGNOSTIC:-normal}" in
        normal) ;;
        full) export Q4_FORCE_FULL_LOGITS=1 ;;
        single) export Q4_SINGLE_QUERY_INDEXER=1 ;;
        full-single) export Q4_FORCE_FULL_LOGITS=1 Q4_SINGLE_QUERY_INDEXER=1 ;;
        direct|head)
            export Q4_FORCE_FULL_LOGITS=1 Q4_SINGLE_QUERY_INDEXER=1 Q4_VERIFY_DIRECT_M1=1
            if [[ $SLICE12_DIAGNOSTIC == head ]]; then
                echo "Private diagnostic. Isolated hits and loops save recoverable prompt and output IDs in $logs."
                export Q4_VERIFY_HEAD_DIR="$logs"
            fi ;;
        *) echo 'SLICE12_DIAGNOSTIC must be normal, full, single, full-single, direct or head' >&2; return 1 ;;
    esac
    echo "Server diagnostic mode ${SLICE12_DIAGNOSTIC:-normal}" | tee -a "$logs/summary.txt"
    echo "Summary in $logs/summary.txt. Starting clean server with $logs/serve.ert"
    [[ ! -e $logs/serve.ert && ! -e $logs/live.q4rtr ]]
    echo "Run OpenCode turns at http://127.0.0.1:8080/v1 then press Ctrl+C once to finish trace collection."
    # The server handles SIGINT. Keep its log readers alive through the final flush.
    trap ':' INT
    ./build/qwen4_serve "${common[@]}" --enable-headless-lfu --trace-out "$logs/live.q4rtr" --ram-4p5-budget "$primary" --stall-weighted-lfu \
        --mtp-depth auto --turn-boundary-nvme-promo 48 --host 127.0.0.1 --port 8080 \
        --ert-state "$logs/serve.ert" 2>&1 | tee -i "$logs/serve.log" |
        (trap '' INT; awk '{print; fflush()} /sdma=dedicated/ {ok=1}
             /sdma=fallback|decode_disk_misses=[1-9]|hq2_promo_violations=[1-9]/ {exit 1}
             END {if (!ok) exit 1}')
    trap - INT
    if [[ ${SLICE12_DIAGNOSTIC:-normal} == head ]]; then
        for capture in "$logs"/failure-*.head.f32 "$logs"/hit-*.head.f32; do
            [[ -f $capture ]] || continue
            echo "Output-layer audit of $capture" | tee -a "$logs/summary.txt"
            python3 tools/audit_lm_head.py --store "$store" --capture "$capture" | tee -a "$logs/summary.txt"
        done
    fi
    if grep -q '^\[verify\] FAIL' "$logs/serve.log"; then
        echo "Failed quality verification. Preserving traces without building a manifest." | tee -a "$logs/summary.txt"
        return 1
    fi
    if grep -q '^\[trace\] disabled' "$logs/serve.log"; then
        echo "Trace writer failed. Inspect $logs/serve.log" >&2
        return 1
    fi
    if grep -q '^\[verify_hit\]' "$logs/serve.log"; then
        echo 'Watched tokens observed. Review before calibration. No manifest generated.' | tee -a "$logs/summary.txt"
        return 0
    fi
    if [[ ! -s $logs/live.q4rtr ]]; then
        echo 'No committed routing records. No manifest generated.'
        return 0
    fi
    for shard in "$logs"/live*.q4rtr; do
        [[ -s $shard.wait_us ]] || { echo "Missing wait data for $shard" >&2; return 1; }
    done
    python3 tools/build_opencode_ert_manifest.py --template "$manifest" \
        --output "$logs/ert_manifest_opencode_hq3.json" "$logs"/live*.q4rtr
}
if [[ ${1:-} == --serve-only ]]; then
    run_server
    exit 0
fi
spsc=${SPSC_PROMPT:-"Implement a bounded lock-free SPSC ring buffer in C++20. Explain the acquire and release memory orders and show a usage example."}
rdna=${RDNA_PROMPT:-"Explain how RDNA3 Wave32 occupancy and VGPR pressure affect memory bandwidth."}
run_decode() {
    local name=$1 budget=$2 log=$logs/$1.log
    shift 2
    [[ ! -e $log ]]
    echo "Running $name at budget $budget"
    local lfu=(--enable-headless-lfu)
    if [[ $name == fixed-* ]]; then lfu=(); fi
    # The live VRAM cap can change between launches. Reject unequal boot layouts
    # before treating a logits difference as a kernel failure.
    local layout attempt
    for attempt in 1 2 3; do
        ./build/qwen4_decode "${common[@]}" "${lfu[@]}" --ram-4p5-budget "$budget" "$@" >"$log" 2>&1 ||
        { tail -20 "$log"; exit 1; }
        layout=$(sed -n 's/^\[qwen4_ert\] Option C-HQ3 boot: \(.*\) elastic_dma=.*/\1/p' "$log")
        [[ -n $layout ]] || { echo "Missing ERT boot layout in $log"; exit 1; }
        if [[ ! -e $logs/layout.txt ]]; then echo "$layout" >"$logs/layout.txt"; fi
        if [[ $layout == "$(<"$logs/layout.txt")" ]]; then break; fi
        echo "Boot layout changed in $log. Expected $(<"$logs/layout.txt"), got $layout" | tee -a "$logs/summary.txt"
        # Only replay stateless checks. Never retry a mutated warm snapshot.
        if [[ $attempt == 3 || " $* " == *" --ert-state "* ]]; then exit 1; fi
        mv "$log" "$log.attempt-$attempt"
        sleep 2
    done
    grep -q 'sdma=dedicated' "$log" || { echo "Dedicated SDMA missing in $log"; exit 1; }
    grep -qw "ram_4p5_budget_effective=$budget" "$log" || {
        echo "Budget clamped in $log" >&2
        grep 'oom_guard' "$log" >&2 || true
        echo 'For a separate reduced run use SLICE12_BUDGET=512 bash docs/verify_slice12.sh' >&2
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
        if [[ $budget == 512 && -z ${SPSC_PROMPT:-} ]]; then
            [[ $(grep -Ec 'pass=[01] .*logits_crc=bf806b5d ' "$logs/$name.log") == 2 ]]
        fi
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
# Only synced execution passed the arithmetic gate. Profile indexer A/B.
for pos in 0 110000; do
    Q4_SINGLE_QUERY_INDEXER=1 run_decode single-$pos "$primary" "${profile[@]}" --profile-seq-len "$pos"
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
# Fixed placement and fully populated history. Also check GPU Top-64 on every row.
fixed=$(cut -d, -f1-24 <<<"$tokens")
for m in 3 4; do
    args=(--tokens "$fixed" --replay-m "$m" --mtp-depth 3)
    Q4_SINGLE_QUERY_INDEXER=1 run_decode "fixed-$m-single" "$primary" "${args[@]}" --dump-logits "$logs/single.bin"
    run_decode "fixed-$m-multi" "$primary" "${args[@]}" --dump-logits "$logs/multi.bin"
    [[ -s $logs/single.bin ]]
    cmp "$logs/single.bin" "$logs/multi.bin"
    mv "$logs/single.bin" "$logs/single-$m.bin"
    mv "$logs/multi.bin" "$logs/multi-$m.bin"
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
stoch=(--temperature 1.0 --top-k 20 --top-p 0.95)
Q4_FORCE_FULL_LOGITS=1 run_decode full "$primary" "${sample[@]}" "${stoch[@]}"
run_decode compact "$primary" "${sample[@]}" "${stoch[@]}"
grep -q 'gpu_top64=1' "$logs/compact.log"
grep -q 'gpu_top64=0' "$logs/full.log"
# Adaptive timing can change proposal schedules. Use fixed depth and residency for equality.
for variant in fixed-full fixed-compact; do
    args=("--prompt" "$rdna" --mtp-depth 2 --max-new-tokens 128 "${stoch[@]}")
    if [[ $variant == fixed-full ]]; then
        Q4_FORCE_FULL_LOGITS=1 run_decode "$variant" "$primary" "${args[@]}"
    else
        run_decode "$variant" "$primary" "${args[@]}"
    fi
    grep '^GENERATED_TOKENS:' "$logs/$variant.log" > "$logs/$variant.ids"
done
cmp "$logs/fixed-full.ids" "$logs/fixed-compact.ids"
run_server
