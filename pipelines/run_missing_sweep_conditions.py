"""
Generate ONLY the 8 missing one-shot sweep conditions that have no
new-prompt output (the remaining 10 of the 18-condition grid have new-prompt
generations):

    missing: semantic x random; hybrid a0.50 x random;
             hybrid a0.25 x {gold, predicted, random};
             hybrid a0.75 x {gold, predicted, random}

Same model, prompt and settings as the existing new-prompt runs:
  - Qwen2.5-14B-Instruct via ollama (4-bit), n_ctx 16384
  - build_one_shot_prompt with use_predicted=True (identical template for
    every label source; only the ABCD labels on the target post differ)
  - max_tokens=400, temperature=0.1, top_p=0.9 (pipeline defaults)
  - random labels drawn with seed 42 over spans in post-traversal order,
    exactly like the August sweep snapshot (run_random_retrieval.py parity)
  - A.3 predictions reused verbatim from the August sweep
    (outputs/sweep_rerun/task_a3_predictions_20260824-000216.json)

Zero-shot is skipped: new-prompt zero-shot exists for all three label
sources (gold/predicted = 2026-10-11 runs, random = Aug 25 sweep file).

Usage (cluster):
    python pipelines/run_missing_sweep_conditions.py \
        --data_dir <path-to-train-clpsych2025-v2> \
        --output_dir outputs/sweep_missing
"""
import argparse
import datetime
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipelines.pipeline import (
    ABCD_KEYS, load_timelines, extract_posts, build_all_profiles,
    run_task_b, _OllamaLlama,
)

SEED = 42
A3_PREDICTIONS = os.path.join("outputs", "sweep_rerun",
                              "task_a3_predictions_20260824-000216.json")

# The 8 conditions missing a new-prompt generation:
# (label_source, retrieval_mode, alpha, tag)
CONDITIONS = [
    ("gold",      "hybrid", 0.25, "gold_hybrid-a0.25"),
    ("gold",      "hybrid", 0.75, "gold_hybrid-a0.75"),
    ("predicted", "hybrid", 0.25, "predicted_hybrid-a0.25"),
    ("predicted", "hybrid", 0.75, "predicted_hybrid-a0.75"),
    ("random",    "semantic", 0.50, "random_semantic"),
    ("random",    "hybrid", 0.25, "random_hybrid-a0.25"),
    ("random",    "hybrid", 0.50, "random_hybrid-a0.50"),
    ("random",    "hybrid", 0.75, "random_hybrid-a0.75"),
    # check-only entry: reproduces the existing NEW-prompt gold/structural
    # condition (CS 0.8706) for a like-for-like comparison before the full run
    ("gold",      "structural", 0.50, "gold_structural"),
]


def main():
    parser = argparse.ArgumentParser(
        description="Generate the 8 one-shot sweep conditions with no "
                    "new-prompt output.")
    parser.add_argument("--data_dir", required=True,
                        help="Path to the train-clpsych2025-v2 data directory")
    parser.add_argument("--output_dir", default="outputs/sweep_missing")
    parser.add_argument("--model", default="qwen2.5-14b-instruct",
                        help="Ollama model tag (see pipelines/pipeline.py "
                             "_OLLAMA_MODEL)")
    parser.add_argument("--skip", default="",
                        help="Comma-separated condition tags to skip")
    parser.add_argument("--conditions", default="all",
                        help="'all', or comma-separated tags to run (valid "
                             "tags: the 8 missing conditions plus the check "
                             "condition gold_structural)")
    parser.add_argument("--limit_posts", type=int, default=0,
                        help="Smoke-test support: keep only the first N "
                             "annotated posts (0 = all 199). The output file "
                             "then has N entries and is NOT a complete run.")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    skip = {t.strip() for t in args.skip.split(",") if t.strip()}

    selected = [c for c in CONDITIONS if c[3] not in skip]
    if args.conditions != "all":
        wanted = {t.strip() for t in args.conditions.split(",") if t.strip()}
        known = {c[3] for c in CONDITIONS}
        unknown = wanted - known
        if unknown:
            raise SystemExit(f"Unknown condition tag(s): {sorted(unknown)}")
        selected = [c for c in CONDITIONS if c[3] in wanted]
    if any(c[3] == "gold_structural" for c in selected) and len(selected) > 1:
        raise SystemExit("check condition gold_structural must run alone "
                          "(it duplicates an existing run)")

    llm = _OllamaLlama(args.model, n_ctx=16384)

    timelines = load_timelines(args.data_dir)
    posts = extract_posts(timelines, context_window=2)
    annotated = [p for p in posts if p.evidence_spans and p.gold_summary]
    if args.limit_posts:
        annotated = annotated[:args.limit_posts]
    print(f"Annotated posts: {len(annotated)}")

    all_span_refs = [s for p in annotated for s in p.evidence_spans]
    rng = random.Random(SEED)
    random_labels = [rng.choice(ABCD_KEYS) for _ in all_span_refs]
    gold_labels = [s.gold_abcd_key for s in all_span_refs]

    # A.3 predictions reused verbatim from the August sweep; aligned to each
    # post's spans by matching the gold key sequence (same check as
    # run_zeroshot_label_sources.py).
    a3_seqs = {}
    with open(A3_PREDICTIONS, encoding="utf-8") as f:
        for s in json.load(f)["spans"]:
            a3_seqs.setdefault((s["timeline_id"], s["post_index"]), []).append(s)
    for p in annotated:
        key = (p.timeline_id, p.post_index)
        a3_entries = a3_seqs[key]
        gold_seq = [s.gold_abcd_key for s in p.evidence_spans]
        a3_gold_seq = [s["gold"] for s in a3_entries]
        if gold_seq != a3_gold_seq:
            raise SystemExit(f"A.3 alignment mismatch for {key}")
        for span, a3 in zip(p.evidence_spans, a3_entries):
            span.predicted_abcd_key = a3["predicted"]
    predicted_labels = [s.predicted_abcd_key for s in all_span_refs]

    LABEL_SETS = {"gold": gold_labels, "predicted": predicted_labels,
                  "random": random_labels}

    for label, mode, alpha, tag in selected:
        if tag in skip:
            print(f"\n[skip] {tag}")
            continue
        print(f"\n=== {tag}: labels={label}, mode={mode}, alpha={alpha} ===")
        for span, lbl in zip(all_span_refs, LABEL_SETS[label]):
            span.predicted_abcd_key = lbl
        # structural profile depends on the active labels
        build_all_profiles(annotated, use_predicted=True, alpha=alpha)
        run_task_b(
            llm, annotated, annotated,
            use_predicted=True,
            output_dir=args.output_dir,
            retrieval_mode=mode,
            alpha=alpha,
            tag=tag,
            skip_zero_shot=True,  # zero-shot exists for all 3 label sources
        )
    print(f"\nDONE — outputs in {args.output_dir} "
          f"(files named task_b_results_<tag>_<timestamp>.json)")


if __name__ == "__main__":
    main()
