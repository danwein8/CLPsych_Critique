#!/usr/bin/env bash
# Post-generation steps for the 8 missing sweep conditions (run AFTER the
# generation driver has produced the task_b_results files).
# Steps:
#   1. Convert each task_b_results_*.json to official submission format.
#   2. Score CS with the official 2025 scorer (run.py). The 8 files are
#      staged into submissions_dev/ under a unique gprC_ prefix and scored
#      via --team, so no other submission is touched or re-scored; the
#      folder is verified back to its original file list afterwards (also
#      on failure/interruption, via the EXIT trap).
#   3. Per-post ABCD-fidelity (one NLI pass over all 8 systems).
#   4. (RUN_T10=1 only) Rebuild Table 10 + pooled label-source test.
# Usage: bash pipelines/score_missing_conditions.sh [GEN_DIR] [OUT_DIR] [RUN_T10]
#   GEN_DIR   dir with the task_b_results_<tag>_<timestamp>.json files
#             (default outputs/sweep_missing)
#   OUT_DIR   dir for the scoring outputs (default outputs/sweep_missing_scoring)
#   RUN_T10   1 = also run t10_rebuild_newprompt.py into $OUT_DIR/t10_rebuild
#             (default 0; the gpu-run orchestrator invokes it separately so
#             it runs exactly once all 8 conditions are scored)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONIOENCODING=utf-8
export PYTHONPATH="$REPO_ROOT"

GEN_DIR="${1:-outputs/sweep_missing}"
OUT_DIR="${2:-outputs/sweep_missing_scoring}"
RUN_T10="${3:-0}"

TAGS="gold_hybrid-a0.25 gold_hybrid-a0.75 predicted_hybrid-a0.25 predicted_hybrid-a0.75 random_semantic random_hybrid-a0.25 random_hybrid-a0.50 random_hybrid-a0.75"
SUB_DIR="$OUT_DIR/submissions"
PREFIX="gprC_"
SUBMISSIONS_DEV="clpsych2025/evaluation/submissions_dev"
mkdir -p "$SUB_DIR"

# leftover staged files from a crashed earlier run would both pollute the
# snapshot and be re-scored; refuse to start.
if ls "$SUBMISSIONS_DEV" | grep -q "^${PREFIX}"; then
    echo "ERROR: ${PREFIX}* files already in submissions_dev (leftover from an interrupted run?):" >&2
    ls "$SUBMISSIONS_DEV" | grep "^${PREFIX}" >&2
    exit 1
fi
SNAPSHOT="$(ls "$SUBMISSIONS_DEV" | sort)"

restore_submissions() {
    local leftover now
    leftover="$(ls "$SUBMISSIONS_DEV" 2>/dev/null | grep "^${PREFIX}" || true)"
    if [ -n "$leftover" ]; then
        rm -f "$SUBMISSIONS_DEV"/${PREFIX}*
        echo "cleaned up staged files: $(echo "$leftover" | tr '\n' ' ')"
    fi
    now="$(ls "$SUBMISSIONS_DEV" | sort)"
    if [ "$now" != "$SNAPSHOT" ]; then
        echo "ERROR: submissions_dev file list differs from the original snapshot:" >&2
        diff <(echo "$SNAPSHOT") <(echo "$now") >&2 || true
        exit 1
    fi
}
trap restore_submissions EXIT

echo "=== 1. Convert to official submission format ==="
for tag in $TAGS; do
    src=$(ls -t "$GEN_DIR/task_b_results_${tag}_"*.json | head -1)
    python eval/edit_output_for_official_eval.py \
        --task B --model_name one_shot_summary \
        --input_json_filepath "$src" \
        --output_json_filepath "$SUB_DIR/${tag}.json"
done

echo "=== 2. Score CS with the 2025 official scorer (staged as ${PREFIX}*) ==="
for tag in $TAGS; do
    cp "$SUB_DIR/${tag}.json" "$SUBMISSIONS_DEV/${PREFIX}${tag//-/_}.json"
done
RESULTS_DIR="clpsych2025/evaluation/results"
BEFORE="$(ls "$RESULTS_DIR" | sort)"
(cd clpsych2025/evaluation && python run.py --tasks B --team "${PREFIX%_}")
AFTER="$(ls "$RESULTS_DIR" | sort)"
NEW_CSV="$(comm -13 <(echo "$BEFORE") <(echo "$AFTER"))"
if [ -z "$NEW_CSV" ] || [ "$(echo "$NEW_CSV" | wc -l)" -ne 1 ]; then
    echo "ERROR: expected exactly one new results CSV, got: '$NEW_CSV'" >&2
    exit 1
fi
echo "scored: $RESULTS_DIR/$NEW_CSV"
mv "$RESULTS_DIR/$NEW_CSV" "$OUT_DIR/results_missing.csv"
restore_submissions

echo "=== 3. Per-post ABCD-fidelity (one NLI pass over all 8) ==="
ARGS=()
for tag in $TAGS; do
    ARGS+=(--system "${tag}=$SUB_DIR/${tag}.json")
done
python pipelines/abcd_fidelity.py --post_data "$REPO_ROOT/post_data.csv" \
    "${ARGS[@]}" --output_dir "$OUT_DIR/abcd_fidelity"

if [ "$RUN_T10" = "1" ]; then
    echo "=== 4. Rebuild Table 10 + pooled one-shot label-source test ==="
    python scripts/rebuttal/t10_rebuild_newprompt.py \
        --missing_results "$OUT_DIR/results_missing.csv" \
        --missing_fidelity "$OUT_DIR/abcd_fidelity/abcd_fidelity_per_summary.csv" \
        --team_prefix "$PREFIX" \
        --out_dir "$OUT_DIR/t10_rebuild"
fi

echo "=== DONE — outputs in $OUT_DIR ==="
