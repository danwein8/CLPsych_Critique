#!/usr/bin/env bash
# GPU-run orchestrator for the CLPsych_Critique cluster run (GPUs 4 and 5
# ONLY). One entry point; run inside tmux. Everything lands in
# outputs/gpu_run_<timestamp>/ (full run) or outputs/gpu_smoke_<timestamp>/
# (smoke run); existing outputs are never overwritten, and a re-invocation
# resumes without repeating finished jobs (per-job .done markers, written
# only after the expected output counts verify).
#
# Usage (from the repo root, after `GPU=4,5 source ~/dweiner/cluster_env.sh`):
#   bash scripts/run_all_gpu.sh --preflight     readiness checks, no GPU
#   bash scripts/run_all_gpu.sh --smoke         2 items per job, own directory
#   bash scripts/run_all_gpu.sh --only A,B      run only some jobs (A-F)
#   bash scripts/run_all_gpu.sh                 full run (A,B then C|D, F, E)
#
# Job failure handling: a failure in A stops everything. A digest/model
# failure for qwen2.5-14b stops B and C; for gpt-oss:20b stops D. All other
# failures are contained to their job. A clean exit (or Ctrl-C / tmux kill)
# stops ONLY the ollama servers this script started (by saved PID, verified
# against /proc cmdline), removes any staged gpr*_* submissions, and writes
# SUMMARY.md.
#
# DRY_RUN=1 (env) prints every command instead of executing it (testing only;
# no markers are written).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

CLUSTER_HOME="${CLUSTER_HOME:-/users/arozovskaya/dweiner}"
DATA_DIR="${DATA_DIR:-$CLUSTER_HOME/data/train-clpsych2025-v2}"
OLLAMA_BIN="${OLLAMA_BIN:-$CLUSTER_HOME/bin/ollama}"
OLLAMA_MODELS_DIR="${OLLAMA_MODELS:-$CLUSTER_HOME/ollama_models}"
HELPERS="$REPO_ROOT/scripts/gpu_run_helpers.py"
PY="${PY:-python}"   # env-overridable (testing); the cluster venv via cluster_env.sh

PORT_B=11435   # job B (check generation)  — never 11434 (shared server)
PORT_C=11436   # job C (8 conditions)
PORT_D=11437   # job D (20b judge)
PORT_SETUP=11439

DRY_RUN="${DRY_RUN:-0}"
ONLY=""
MODE="full"

for arg in "$@"; do
    case "$arg" in
        --preflight) MODE="preflight" ;;
        --smoke)     MODE="smoke" ;;
        --only)      : ;;   # value comes as the next argument
        *)           if [ "${PREV:-}" = "--only" ]; then ONLY="$arg";
                      else echo "unknown argument: $arg" >&2; exit 2; fi ;;
    esac
    PREV="$arg"
done

# ── run directory ────────────────────────────────────────────────────────────
if [ "$MODE" = "preflight" ]; then
    exec "$PY" "$HELPERS" preflight
fi

if [ "$MODE" = "smoke" ]; then
    WORKDIR="outputs/gpu_smoke_$(date +%Y%m%d-%H%M%S)"
    MARKER_SUFFIX=".smoke_done"     # never readable by a full run
else
    if [ "$DRY_RUN" = "1" ]; then
        WORKDIR="outputs/gpu_run_dryrun"
    else
        POINTER="outputs/gpu_run_current"
        if [ -f "$POINTER" ] && [ -n "$(cat "$POINTER")" ] && [ -d "$(cat "$POINTER")" ]; then
            WORKDIR="$(cat "$POINTER")"
            echo "resuming existing run dir: $WORKDIR"
        else
            WORKDIR="outputs/gpu_run_$(date +%Y%m%d-%H%M%S)"
            echo "$WORKDIR" > "$POINTER"
        fi
    fi
    MARKER_SUFFIX=".done"
fi
mkdir -p "$WORKDIR/logs" "$WORKDIR/pids"
MASTER_LOG="$WORKDIR/logs/run_all.log"

log() { echo "[$(date +%Y-%m-%d\ %H:%M:%S)] $*" | tee -a "$MASTER_LOG"; }

want() { [ -z "$ONLY" ] || [[ ",$ONLY," == *",$1,"* ]]; }
is_done() { [ -f "$WORKDIR/logs/$1${MARKER_SUFFIX}" ]; }
mark_done() { [ "$DRY_RUN" = "1" ] && return 0; touch "$WORKDIR/logs/$1${MARKER_SUFFIX}"; log "JOB $1 DONE"; }
is_smoke() { [ "$MODE" = "smoke" ]; }

# ── infrastructure helpers ───────────────────────────────────────────────────

source_env() {  # $1 = GPU value; sourced once per job, never inside loops
    if [ "$DRY_RUN" = "1" ]; then log "[dry-run] would source: GPU=$1 $CLUSTER_HOME/cluster_env.sh"; return 0; fi
    # shellcheck disable=SC1090
    GPU="$1" source "$CLUSTER_HOME/cluster_env.sh"
    cd "$REPO_ROOT"
}

gpu_used_mb() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' ' ; }

wait_gpu() {  # $1 = physical index, $2 = label; waits forever, never kills
    [ "$DRY_RUN" = "1" ] && return 0
    local fails=0 used
    while true; do
        used="$(gpu_used_mb "$1")"
        if [[ "$used" =~ ^[0-9]+$ ]]; then
            fails=0
            if [ "$used" -lt 1000 ]; then return 0; fi
            log "GPU $1 busy ($2: ${used} MB used) — waiting 60s (foreign jobs are never touched)"
        else
            fails=$((fails + 1))
            log "GPU $1 query failed ($2: '$used') — attempt $fails/5"
            if [ "$fails" -ge 5 ]; then
                log "ERROR: cannot query GPU $1 — giving up"
                return 1
            fi
        fi
        sleep 60
    done
}

start_ollama() {  # $1 = name, $2 = port, $3 = gpu; CUDA-only, never Vulkan/CPU, up to 3 tries
    local attempt
    for attempt in 1 2 3; do
        wait_gpu "$3" "ollama-$1"
        if [ "$DRY_RUN" = "1" ]; then log "[dry-run] would start ollama $1 on :$2 (GPU $3; CUDA-only, Vulkan disabled)"; return 0; fi
        # OLLAMA_VULKAN=0: ollama 0.40.26 boolean env (verified against the
        # binary's config dump) — Vulkan ignored CUDA_VISIBLE_DEVICES and saw
        # all 8 GPUs, so it is disabled here too. OLLAMA_NOPRUNE=1: the store
        # is hand-copied; the server must never prune blobs. OLLAMA_DEBUG=1 so
        # the library=CUDA device line is in the server log.
        OLLAMA_HOST="127.0.0.1:$2" OLLAMA_MODELS="$OLLAMA_MODELS_DIR" OLLAMA_KEEP_ALIVE=-1h \
            OLLAMA_VULKAN=0 OLLAMA_NOPRUNE=1 OLLAMA_DEBUG=1 \
            CUDA_VISIBLE_DEVICES="$3" nohup "$OLLAMA_BIN" serve \
            > "$WORKDIR/logs/ollama_$1.log" 2>&1 &
        local pid=$!
        echo "$pid" > "$WORKDIR/pids/ollama_$1.pid"
        local i up=0
        for i in $(seq 1 60); do
            curl -s "http://127.0.0.1:$2/" >/dev/null 2>&1 && { up=1; break; }
            sleep 2
        done
        if [ "$up" != "1" ]; then
            log "ERROR: ollama $1 did not come up on :$2 (attempt $attempt/3) — see $WORKDIR/logs/ollama_$1.log"
            stop_ollama "$1"; sleep 5; continue
        fi
        # CUDA discovery can lag behind the HTTP server (first start hit the
        # llama-server GPU-discovery watchdog timeout): wait up to 90 s for a
        # library=CUDA device in the server log, then restart if absent.
        for i in $(seq 1 45); do
            grep -Eqi "library=cuda" "$WORKDIR/logs/ollama_$1.log" && break
            sleep 2
        done
        if grep -Eqi "library=cuda" "$WORKDIR/logs/ollama_$1.log"; then
            log "ollama $1 up on :$2 (pid $pid; library=CUDA confirmed in the server log)"
            return 0
        fi
        log "ollama $1 up on :$2 but NO library=CUDA device in the server log (attempt $attempt/3)$(grep -Ei 'watchdog|timed out' "$WORKDIR/logs/ollama_$1.log" | head -1 | sed 's/^/; last error: /')"
        stop_ollama "$1"; sleep 5
    done
    log "ERROR: ollama $1 never started with a CUDA device after 3 attempts — refusing to run on CPU or Vulkan. See $WORKDIR/logs/ollama_$1.log"
    return 1
}

stop_ollama() {  # $1 = name; stops ONLY the PID we saved, after cmdline check
    local pidfile="$WORKDIR/pids/ollama_$1.pid"
    [ -f "$pidfile" ] || return 0
    local pid; pid="$(cat "$pidfile")"
    if [ "$DRY_RUN" = "1" ]; then log "[dry-run] would stop ollama $1 (pid $pid)"; rm -f "$pidfile"; return 0; fi
    if kill -0 "$pid" 2>/dev/null; then
        if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "ollama"; then
            kill "$pid" 2>/dev/null
            local i
            for i in $(seq 1 15); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
            kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
            log "ollama $1 stopped (pid $pid)"
        else
            log "WARNING: pid $pid (ollama $1) no longer looks like ollama — NOT killing"
        fi
    fi
    rm -f "$pidfile"
}

stop_all_ollama() {
    local f
    for f in "$WORKDIR"/pids/ollama_*.pid; do
        [ -e "$f" ] || continue
        stop_ollama "$(basename "$f" .pid | sed 's/^ollama_//')"
    done
}

xrun() {  # echo in DRY_RUN, execute otherwise
    if [ "$DRY_RUN" = "1" ]; then log "[dry-run] $*"; return 0; fi
    "$@"
}

# ── cleanup trap ─────────────────────────────────────────────────────────────
BG_PIDS=()
cleanup() {
    local code=$?
    trap - EXIT INT TERM
    log "cleanup: stopping background jobs, our ollama servers, staged submissions"
    local p
    for p in "${BG_PIDS[@]:-}"; do
        [ -n "$p" ] && kill "$p" 2>/dev/null
    done
    stop_all_ollama
    # staged submissions cleanup: bash-native (works even if python is not on
    # PATH yet); only files with OUR prefixes are ever removed
    local staged
    staged="$(ls clpsych2025/evaluation/submissions_dev/gprA_* \
                   clpsych2025/evaluation/submissions_dev/gprB_* \
                   clpsych2025/evaluation/submissions_dev/gprC_* \
                   clpsych2025/evaluation/submissions_dev/gprF_* 2>/dev/null || true)"
    if [ -n "$staged" ]; then
        rm -f clpsych2025/evaluation/submissions_dev/gprA_* \
              clpsych2025/evaluation/submissions_dev/gprB_* \
              clpsych2025/evaluation/submissions_dev/gprC_* \
              clpsych2025/evaluation/submissions_dev/gprF_*
        log "cleanup: removed staged submissions: $(echo "$staged" | tr '\n' ' ')"
    fi
    if [ -e "$WORKDIR/jobA_result.json" ] || [ -e "$WORKDIR/jobB_result.json" ] \
       || [ -e "$WORKDIR/jobF_result.json" ] || [ -d "$WORKDIR/scoring_c" ] \
       || [ -d "$WORKDIR/judge20b" ] \
       || [ -d "$WORKDIR/llm_judge_gptoss120b_seed0" ]; then
        "$PY" "$HELPERS" summary --run_dir "$WORKDIR" \
            --marker_suffix "$MARKER_SUFFIX" >> "$MASTER_LOG" 2>&1 || true
    fi
    log "cleanup done — exiting $code"
    # a smoke run ALWAYS ends with exactly one verdict line (the last output
    # of the run, whatever path led here)
    if is_smoke && [ -f "$WORKDIR/SUMMARY.md" ]; then
        sed -n 's/^\*\*\(SMOKE .*[^*]\)\*\*$/\1/p' "$WORKDIR/SUMMARY.md" | tail -1
    fi
    exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# ── step 0: model setup (verify-only — models are NEVER pulled or created) ───

setup_models() {
    if is_done SETUP; then log "SETUP already done"; return 0; fi
    log "JOB SETUP: verify ollama models against the laptop exports (GPU 4, port $PORT_SETUP)"
    source_env 4
    wait_gpu 4 setup
    if ! start_ollama setup "$PORT_SETUP" 4; then return 1; fi
    export OLLAMA_HOST="http://127.0.0.1:$PORT_SETUP"
    export OLLAMA_BIN
    export OLLAMA_MODELS="$OLLAMA_MODELS_DIR"
    xrun "$PY" "$HELPERS" ollama_setup --report "$WORKDIR/ollama_setup_report.json"
    local rc=$?
    stop_ollama setup
    unset OLLAMA_HOST OLLAMA_MODELS
    if [ "$rc" -eq 0 ]; then
        mark_done SETUP
        [ "$DRY_RUN" = "0" ] && rm -f "$WORKDIR/logs/skip_B_C.model" "$WORKDIR/logs/skip_D.model"
        return 0
    fi
    # rc bit 1 -> qwen failed (skip B+C); bit 2 -> gptoss failed (skip D).
    # A model that passes on a later attempt clears its skip file automatically.
    if [ "$DRY_RUN" = "0" ]; then
        [ $((rc & 1)) -eq 0 ] && rm -f "$WORKDIR/logs/skip_B_C.model"
        [ $((rc & 2)) -eq 0 ] && rm -f "$WORKDIR/logs/skip_D.model"
    fi
    [ $((rc & 1)) -ne 0 ] && { touch "$WORKDIR/logs/skip_B_C.model"; log "qwen model check FAILED — jobs B and C will be SKIPPED (D/E/F continue)"; }
    [ $((rc & 2)) -ne 0 ] && { touch "$WORKDIR/logs/skip_D.model"; log "gpt-oss:20b model check FAILED — job D will be SKIPPED (others continue)"; }
    log "SETUP incomplete (code $rc) — it will be retried on the next invocation; skip files clear automatically once their model passes"
    return 0
}

# ── job A: scoring check ─────────────────────────────────────────────────────

job_a() {
    if is_done A; then log "job A already done"; return 0; fi
    log "JOB A: scoring check (GPU 4)"
    source_env 4
    wait_gpu 4 jobA
    if is_smoke; then
        xrun "$PY" "$HELPERS" job_a --run_dir "$WORKDIR" --smoke
    else
        xrun "$PY" "$HELPERS" job_a --run_dir "$WORKDIR"
    fi
    local rc=$?
    if [ "$DRY_RUN" = "1" ]; then return 0; fi
    local status
    status="$("$PY" -c "import json;print(json.load(open('$WORKDIR/jobA_result.json'))['status'])" 2>/dev/null || echo unknown)"
    if [ "$rc" -ne 0 ] || { [ "$status" != "ok" ] && ! is_smoke; }; then
        log "JOB A FAILED (rc=$rc, status=$status) — STOPPING EVERYTHING per instructions. See $WORKDIR/logs/jobA.log"
        return 1
    fi
    mark_done A
    return 0
}

# ── job B: generation check ──────────────────────────────────────────────────

job_b() {
    local had_skip=0
    if [ -f "$WORKDIR/logs/skip_B_C.model" ]; then
        had_skip=1
        log "job B: qwen skip file present — re-verifying the model (auto-clears if it passes)"
    fi
    if is_done B; then log "job B already done"; return 0; fi
    log "JOB B: regenerate gold/structural (GPU 4, ollama :$PORT_B)"
    source_env 4
    wait_gpu 4 jobB
    if ! start_ollama check "$PORT_B" 4; then return 1; fi
    export OLLAMA_HOST="http://127.0.0.1:$PORT_B"
    export OLLAMA_BIN
    export OLLAMA_MODELS="$OLLAMA_MODELS_DIR"
    xrun "$PY" "$HELPERS" verify_model --tag qwen2.5-14b-instruct
    local rc=$?
    if [ "$rc" -ne 0 ] && [ "$DRY_RUN" = "0" ]; then
        stop_ollama check; unset OLLAMA_HOST OLLAMA_MODELS
        touch "$WORKDIR/logs/skip_B_C.model"
        log "job B: qwen model verification FAILED — jobs B and C SKIPPED (D/E/F continue)"
        return 0
    fi
    # hard GPU-placement check BEFORE any generation: the model must be on
    # physical GPU 4 (nvidia-smi process check), never CPU or Vulkan
    xrun "$PY" "$HELPERS" confirm_gpu --tag qwen2.5-14b-instruct --gpu 4 \
        --server_pid "$(cat "$WORKDIR/pids/ollama_check.pid" 2>/dev/null || echo 0)"
    rc=$?
    if [ "$rc" -ne 0 ] && [ "$DRY_RUN" = "0" ]; then
        stop_ollama check; unset OLLAMA_HOST OLLAMA_MODELS
        touch "$WORKDIR/logs/skip_B_C.model"
        log "job B: qwen NOT confirmed on physical GPU 4 — jobs B and C SKIPPED (D/E/F continue)"
        return 0
    fi
    if [ "$had_skip" = "1" ] && [ "$DRY_RUN" = "0" ]; then
        rm -f "$WORKDIR/logs/skip_B_C.model"
        log "job B: qwen model verifies now — skip file cleared"
    fi
    local t0=$SECONDS
    local limit_args=()
    is_smoke && limit_args=(--limit_posts 2)
    xrun "$PY" pipelines/run_missing_sweep_conditions.py \
        --data_dir "$DATA_DIR" --conditions gold_structural \
        --output_dir "$WORKDIR/sweep_check" "${limit_args[@]}"
    rc=$?
    local gen_s=$((SECONDS - t0))
    if [ "$rc" -ne 0 ] && [ "$DRY_RUN" = "0" ]; then
        stop_ollama check; unset OLLAMA_HOST OLLAMA_MODELS
        log "job B generation FAILED (rc=$rc) — see $WORKDIR/logs/jobB.log"
        return 1
    fi
    # GPU-usage confirmation during the real generation
    if [ "$DRY_RUN" = "0" ]; then
        "$OLLAMA_BIN" ps 2>/dev/null | tee -a "$WORKDIR/logs/jobB_ollama_ps.log" || true
        if grep -qi "cpu" "$WORKDIR/logs/jobB_ollama_ps.log" && ! grep -q "GPU" "$WORKDIR/logs/jobB_ollama_ps.log"; then
            log "WARNING: ollama ps shows no GPU usage — check $WORKDIR/logs/jobB_ollama_ps.log"
        else
            log "ollama ran on the GPU (see logs/jobB_ollama_ps.log)"
        fi
    fi
    stop_ollama check
    unset OLLAMA_HOST OLLAMA_MODELS
    local gen_json
    gen_json="$(ls -t "$WORKDIR"/sweep_check/task_b_results_gold_structural_*.json 2>/dev/null | head -1)"
    if [ "$DRY_RUN" = "0" ] && [ -z "$gen_json" ]; then
        log "job B: no generated file found"; return 1
    fi
    gen_json="${gen_json:-<dry-run-gen-json>}"
    if is_smoke; then
        xrun "$PY" "$HELPERS" job_b_score --run_dir "$WORKDIR" --gen_json "$gen_json" --runtime_s "$gen_s" --smoke
    else
        xrun "$PY" "$HELPERS" job_b_score --run_dir "$WORKDIR" --gen_json "$gen_json" --runtime_s "$gen_s"
    fi
    rc=$?
    [ "$rc" -ne 0 ] && { log "job B scoring FAILED (rc=$rc)"; return 1; }
    [ "$DRY_RUN" = "0" ] && mark_done B
    return 0
}

# ── job C: the 8 missing conditions ──────────────────────────────────────────

job_c() {
    if [ -f "$WORKDIR/logs/skip_B_C.model" ]; then log "job C SKIPPED (qwen model check failed)"; return 0; fi
    # job B is marked done even when its status is cs-off-skip-C, so the
    # status must be checked BEFORE the marker check (is_done B).
    local b_status
    b_status="$("$PY" -c "import json;print(json.load(open('$WORKDIR/jobB_result.json'))['status'])" 2>/dev/null || echo unknown)"
    if [ "$DRY_RUN" = "0" ] && [ "$b_status" = "cs-off-skip-C" ]; then
        log "job C SKIPPED: job B CS was not within 0.005 of 0.8706"
        return 0
    fi
    if ! is_done B; then
        if [ "$DRY_RUN" = "0" ]; then
            log "job C SKIPPED: job B has not completed successfully"
            return 0
        fi
    fi
    if is_done C; then log "job C already done"; return 0; fi
    log "JOB C: 8 missing conditions (GPU 4, ollama :$PORT_C)"
    source_env 4
    wait_gpu 4 jobC
    if ! start_ollama full "$PORT_C" 4; then return 1; fi
    export OLLAMA_HOST="http://127.0.0.1:$PORT_C"
    export OLLAMA_BIN
    export OLLAMA_MODELS="$OLLAMA_MODELS_DIR"
    # verify the model + hard GPU-placement check BEFORE any generation
    xrun "$PY" "$HELPERS" verify_model --tag qwen2.5-14b-instruct
    local rc=$?
    if [ "$rc" -ne 0 ] && [ "$DRY_RUN" = "0" ]; then
        stop_ollama full; unset OLLAMA_HOST OLLAMA_MODELS
        touch "$WORKDIR/logs/skip_B_C.model"
        log "job C: qwen model verification FAILED — job C SKIPPED"
        return 0
    fi
    xrun "$PY" "$HELPERS" confirm_gpu --tag qwen2.5-14b-instruct --gpu 4 \
        --server_pid "$(cat "$WORKDIR/pids/ollama_full.pid" 2>/dev/null || echo 0)"
    rc=$?
    if [ "$rc" -ne 0 ] && [ "$DRY_RUN" = "0" ]; then
        stop_ollama full; unset OLLAMA_HOST OLLAMA_MODELS
        touch "$WORKDIR/logs/skip_B_C.model"
        log "job C: qwen NOT confirmed on physical GPU 4 — job C SKIPPED"
        return 0
    fi
    local cond_args=() limit_args=()
    if is_smoke; then
        cond_args=(--conditions random_semantic); limit_args=(--limit_posts 2)
    else
        # resume: skip conditions that already have a complete 199-post file;
        # the check condition gold_structural is ALWAYS excluded (it belongs
        # to job B and the driver refuses to run it alongside others)
        local done_tags
        done_tags="$("$PY" "$HELPERS" completed_conditions --gen_dir "$WORKDIR/sweep_missing" 2>/dev/null || true)"
        cond_args=(--skip "${done_tags:+$done_tags,}gold_structural")
        [ -n "$done_tags" ] && log "job C resume: skipping already-complete conditions: $done_tags"
    fi
    local t0=$SECONDS
    xrun "$PY" pipelines/run_missing_sweep_conditions.py \
        --data_dir "$DATA_DIR" --output_dir "$WORKDIR/sweep_missing" \
        "${cond_args[@]}" "${limit_args[@]}"
    local rc=$?
    if [ "$rc" -ne 0 ] && [ "$DRY_RUN" = "0" ]; then
        stop_ollama full; unset OLLAMA_HOST OLLAMA_MODELS
        log "job C generation FAILED (rc=$rc) — see $WORKDIR/logs/jobC.log"
        return 1
    fi
    stop_ollama full
    unset OLLAMA_HOST OLLAMA_MODELS
    if is_smoke; then
        log "job C smoke: generation only (2 posts, no scoring)"
        [ "$DRY_RUN" = "0" ] && mark_done C
        return 0
    fi
    wait_gpu 4 jobC-scoring
    if ! xrun bash pipelines/score_missing_conditions.sh \
            "$WORKDIR/sweep_missing" "$WORKDIR/scoring_c" 0; then
        log "job C scoring FAILED — see $WORKDIR/logs/jobC.log"; return 1
    fi
    if ! xrun "$PY" "$HELPERS" verify_conditions --gen_dir "$WORKDIR/sweep_missing" \
            --expected 199 --out_json "$WORKDIR/jobC_conditions.json"; then
        log "job C verification FAILED (not 8 x 199)"; return 1
    fi
    log "job C: rebuilding Table 10 from the 15 new-prompt conditions"
    if ! xrun "$PY" scripts/rebuttal/t10_rebuild_newprompt.py \
            --missing_results "$WORKDIR/scoring_c/results_missing.csv" \
            --missing_fidelity "$WORKDIR/scoring_c/abcd_fidelity/abcd_fidelity_per_summary.csv" \
            --team_prefix gprC_ --out_dir "$WORKDIR/scoring_c/t10_rebuild"; then
        log "job C t10 rebuild FAILED"; return 1
    fi
    [ "$DRY_RUN" = "0" ] && mark_done C
    return 0
}

# ── job D: 20b judge on the 160 annotation summaries ─────────────────────────

job_d() {
    local had_skip=0
    if [ -f "$WORKDIR/logs/skip_D.model" ]; then
        had_skip=1
        log "job D: gpt-oss:20b skip file present — re-verifying the model (auto-clears if it passes)"
    fi
    if is_done D; then log "job D already done"; return 0; fi
    log "JOB D: gpt-oss:20b judge, 160 summaries (GPU 5, ollama :$PORT_D)"
    source_env 5
    wait_gpu 5 jobD
    if ! start_ollama d "$PORT_D" 5; then return 1; fi
    export OLLAMA_HOST="http://127.0.0.1:$PORT_D"
    export OLLAMA_BIN
    export OLLAMA_MODELS="$OLLAMA_MODELS_DIR"
    xrun "$PY" "$HELPERS" verify_model --tag gpt-oss:20b
    local rc=$?
    if [ "$rc" -ne 0 ] && [ "$DRY_RUN" = "0" ]; then
        stop_ollama d; unset OLLAMA_HOST OLLAMA_MODELS
        touch "$WORKDIR/logs/skip_D.model"
        log "job D: gpt-oss:20b verification FAILED — job D SKIPPED (others continue)"
        return 0
    fi
    # hard GPU-placement check BEFORE any judging: physical GPU 5 only
    xrun "$PY" "$HELPERS" confirm_gpu --tag gpt-oss:20b --gpu 5 \
        --server_pid "$(cat "$WORKDIR/pids/ollama_d.pid" 2>/dev/null || echo 0)"
    rc=$?
    if [ "$rc" -ne 0 ] && [ "$DRY_RUN" = "0" ]; then
        stop_ollama d; unset OLLAMA_HOST OLLAMA_MODELS
        touch "$WORKDIR/logs/skip_D.model"
        log "job D: gpt-oss:20b NOT confirmed on physical GPU 5 — job D SKIPPED (others continue)"
        return 0
    fi
    if [ "$had_skip" = "1" ] && [ "$DRY_RUN" = "0" ]; then
        rm -f "$WORKDIR/logs/skip_D.model"
        log "job D: gpt-oss:20b verifies now — skip file cleared"
    fi
    local POST_IDS
    POST_IDS="$(tail -n +2 annotation/post_ids.csv | cut -d, -f1 | paste -sd, -)"
    local max_posts=()
    is_smoke && max_posts=(--max_posts 2)
    local t0=$SECONDS
    xrun "$PY" pipelines/llm_judge.py \
        --system "EAIonFlux 70B=eval_systems/eaionflux.json" \
        --system "ST-Baseline=eval_systems/BASELINE.json" \
        --system "Ours Gold/St (new prompt)=eval_systems/gold_structural_newprompt.json" \
        --system "ST-top1 / BLUE=outputs/BLUE/post_data_task_b_blue_baseline.csv" \
        --post_ids "$POST_IDS" \
        --model gpt-oss:20b --temperature 0.1 \
        --output_dir "$WORKDIR/judge20b" "${max_posts[@]}"
    rc=$?
    if [ "$rc" -ne 0 ] && [ "$DRY_RUN" = "0" ]; then
        stop_ollama d; unset OLLAMA_HOST OLLAMA_MODELS
        log "job D FAILED (rc=$rc) — see $WORKDIR/logs/jobD.log"; return 1
    fi
    local judge_s=$((SECONDS - t0))
    echo "judge runtime_s: $judge_s" >> "$WORKDIR/logs/jobD.log"
    stop_ollama d
    unset OLLAMA_HOST OLLAMA_MODELS
    if is_smoke; then
        xrun "$PY" "$HELPERS" verify_judge_csv --path "$WORKDIR/judge20b/llm_judge_per_summary.csv" \
            --expected 8 --per_system 2 --n_systems 4
    else
        xrun "$PY" "$HELPERS" verify_judge_csv --path "$WORKDIR/judge20b/llm_judge_per_summary.csv" \
            --expected 160
    fi
    [ $? -ne 0 ] && [ "$DRY_RUN" = "0" ] && { log "job D verification FAILED (not 160 ratings)"; return 1; }
    [ "$DRY_RUN" = "0" ] && mark_done D
    return 0
}

# ── job F: EA for the baselines ──────────────────────────────────────────────

job_f() {
    if is_done F; then log "job F already done"; return 0; fi
    if ! is_done C && [ "$DRY_RUN" = "0" ]; then
        log "job F SKIPPED: job C has not completed (F runs after C on GPU 4)"
        return 0
    fi
    log "JOB F: EA against gold evidence spans (GPU 4)"
    source_env 4
    wait_gpu 4 jobF
    if is_smoke; then
        xrun "$PY" "$HELPERS" job_f --run_dir "$WORKDIR" --smoke
    else
        xrun "$PY" "$HELPERS" job_f --run_dir "$WORKDIR"
    fi
    local rc=$?
    [ "$rc" -ne 0 ] && { log "job F FAILED (rc=$rc) — see $WORKDIR/logs/jobF.log"; return 1; }
    [ "$DRY_RUN" = "0" ] && mark_done F
    return 0
}

# ── job E: 120b judge, seeds 1/2 (+ seed 0 from J4) ──────────────────────────

job_e() {
    if is_done E; then log "job E already done"; return 0; fi
    # precondition: both GPUs free AND our ollama servers stopped
    local leftover_pids
    leftover_pids="$(ls "$WORKDIR"/pids/ollama_*.pid 2>/dev/null || true)"
    if [ -n "$leftover_pids" ] && [ "$DRY_RUN" = "0" ]; then
        log "job E precondition: our ollama servers still running ($leftover_pids) — stopping them first"
        stop_all_ollama
    fi
    log "JOB E: hash verification + seed-0 assembly (no GPU)"
    xrun "$PY" "$HELPERS" hashcheck_annotation --run_dir "$WORKDIR"
    [ $? -ne 0 ] && { log "job E hashcheck FAILED — see $WORKDIR/logs/jobE.log"; return 1; }

    # seeds 1 and 2 fresh, seed 0 resumes the assembled J4 records
    # (smoke: seed 1 with 2 items, then the cheap seed-0 completion)
    local seeds
    if is_smoke; then seeds=(1 0); else seeds=(1 2 0); fi
    source_env 4,5
    local seed
    for seed in "${seeds[@]}"; do
        local out="$WORKDIR/llm_judge_gptoss120b_seed$seed"
        if [ -f "$out/llm_judge.csv" ] && [ "$DRY_RUN" = "0" ]; then
            log "job E seed $seed already complete — skipping"
            continue
        fi
        log "JOB E: 120b judge seed $seed (GPUs 4+5, tensor parallel 2)"
        wait_gpu 4 "jobE-seed$seed"
        wait_gpu 5 "jobE-seed$seed"
        local limit=()
        is_smoke && [ "$seed" != 0 ] && limit=(--limit 2)
        xrun "$PY" scripts/judge_gptoss120b.py \
            --systems annotation --posts annotation --seed "$seed" \
            --out_dir "$out" "${limit[@]}"
        [ $? -ne 0 ] && { log "job E seed $seed FAILED — see $WORKDIR/logs/jobE.log"; return 1; }
        if is_smoke && [ "$seed" = 1 ]; then
            xrun "$PY" "$HELPERS" verify_judge_csv --path "$out/llm_judge.csv" \
                --expected 2 --per_system 2 --n_systems 1
        elif [ "$DRY_RUN" = "0" ]; then
            xrun "$PY" "$HELPERS" verify_judge_csv --path "$out/llm_judge.csv" --expected 160
        fi
        [ $? -ne 0 ] && [ "$DRY_RUN" = "0" ] && { log "job E seed $seed verification FAILED"; return 1; }
    done
    if ! is_smoke; then
        xrun "$PY" "$HELPERS" judge_settings_check --run_dir "$WORKDIR"
        [ $? -ne 0 ] && { log "job E settings check FAILED (seeds differ from J4)"; return 1; }
    fi
    [ "$DRY_RUN" = "0" ] && mark_done E
    return 0
}

# ── phase driver ─────────────────────────────────────────────────────────────

log "=== run_all_gpu.sh mode=$MODE only='${ONLY:-all}' workdir=$WORKDIR dry_run=$DRY_RUN ==="

stop_everything() {
    log "STOPPING EVERYTHING (job A failed). Cleanup + summary, then exit."
    exit 1
}

if want SETUP || want A || want B || want C || want D; then
    setup_models || true
fi

if want A; then
    job_a > "$WORKDIR/logs/jobA.log" 2>&1 || { tail -5 "$WORKDIR/logs/jobA.log" | tee -a "$MASTER_LOG"; stop_everything; }
    log "job A log: $WORKDIR/logs/jobA.log"
fi

if want B; then
    job_b > "$WORKDIR/logs/jobB.log" 2>&1 || log "job B FAILED (continuing — C will be skipped if B did not pass)"
    log "job B log: $WORKDIR/logs/jobB.log"
fi

# C (GPU 4) and D (GPU 5) in parallel
if want C || want D; then
    if want C; then
        job_c > "$WORKDIR/logs/jobC.log" 2>&1 &
        BG_PIDS+=($!)
        log "job C running in background (pid ${BG_PIDS[-1]}), log: $WORKDIR/logs/jobC.log"
    fi
    if want D; then
        job_d > "$WORKDIR/logs/jobD.log" 2>&1 &
        BG_PIDS+=($!)
        log "job D running in background (pid ${BG_PIDS[-1]}), log: $WORKDIR/logs/jobD.log"
    fi
    for p in "${BG_PIDS[@]}"; do wait "$p" || log "background job (pid $p) exited nonzero"; done
    BG_PIDS=()
fi

if want F; then
    job_f > "$WORKDIR/logs/jobF.log" 2>&1 || log "job F FAILED (unrelated jobs continue)"
    log "job F log: $WORKDIR/logs/jobF.log"
fi

if want E; then
    job_e > "$WORKDIR/logs/jobE.log" 2>&1 || log "job E FAILED (unrelated jobs continue)"
    log "job E log: $WORKDIR/logs/jobE.log"
fi

"$PY" "$HELPERS" summary --run_dir "$WORKDIR" \
    --marker_suffix "$MARKER_SUFFIX" >> "$MASTER_LOG" 2>&1 || true
log "=== run complete — SUMMARY.md in $WORKDIR ==="
exit 0
