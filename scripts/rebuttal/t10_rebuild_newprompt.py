"""Rebuild paper Table 10 (18-condition CS grid) from NEW-prompt runs only,
and run the pooled one-shot label-source test over per-post CS and fidelity
F1. The pool uses the SAME six one-shot retrieval methods for every label
source (structural, semantic, a0.25, a0.50, a0.75, random-retrieval),
averaged with equal weight per post; zero-shot stays out.

Local run (after the t10 rescore):

    python scripts/rebuttal/t10_rebuild_newprompt.py \
        --missing_results outputs/gpu_run_20261226-204856/scoring_c/results_missing.csv \
        --missing_fidelity outputs/gpu_run_20261226-204856/scoring_c/abcd_fidelity/abcd_fidelity_per_summary.csv \
        --team_prefix gprC_ \
        --pred_semantic_results outputs/rebuttal/t10_rescore/predicted_semantic_results.csv \
        --fid_rescore outputs/rebuttal/t10_rescore/abcd_fidelity/abcd_fidelity_per_summary.csv

Existing NEW-prompt sources (199 annotated posts):
  zeroshot x3      results_dev_2026-10-11_17-44-29.csv (gold/predicted;
                   random = Aug-25 generation, scored in the same CSV)
  structural x3    results_dev_2026-08-24_10-01-06.csv (gold/predicted),
                   results_dev_2026-08-25_15-13-31.csv (random)
  semantic gold    results_dev_2026-08-24_10-01-06.csv
  semantic pred    rescored here from outputs/sweep_rerun/predicted_semantic.json
                   (CS must reproduce the 0.8648 mean; the sweep mean-only row
                   in official_metrics_all6.csv is only a fallback for the
                   Table-10 grid cell, never for the pooled test)
  semantic random, a0.25 x3, a0.75 x3, a0.50 random  -> the 8 missing runs
                   (GPU run, staged as gprC_*)
  a0.50 gold/pred  results_dev_2026-08-26_21-47-06.csv
  rand-retr gold   results_dev_2026-09-17_23-51-55.csv
  rand-retr pred/random  results_dev_2026-10-11_18-48-39.csv

Per-post fidelity F1 sources (six modes x 3 labels):
  cluster sweep    outputs/abcd_fidelity_full_20261029-143512 (gold structural/
                   semantic/a0.50/rand-retr, random structural)
  local wilcoxon   outputs/abcd_fidelity_wilcoxon (predicted structural)
  local abcd       outputs/abcd_fidelity (NEW_predicted_hybrid-a0.50)
  GPU run          --missing_fidelity (8 new conditions)
  rescored here    --fid_rescore (predicted semantic, predicted/random
                   rand-retr scored from the stored new-prompt summaries)

Outputs: outputs/rebuttal/t10_rebuild/  (cells CSV + LaTeX fragment +
condition-source table + pooled test CSV + LaTeX fragment).
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, holm, wilcoxon_pair

os.chdir(REPO_ROOT)

RESULTS = "clpsych2025/evaluation/results/"

# pooled-test modes (display name -> grid key); "random" = the random
# retrieval (rand-retr) runs. Zero-shot is excluded from the pool.
POOLED_MODES = [("structural", "Structural"), ("semantic", "Semantic"),
                ("a0.25", "a0.25"), ("a0.50", "a0.50"),
                ("a0.75", "a0.75"), ("random", "Random")]
LABELS = ["Gold", "Predicted", "Random"]
PRED_SEMANTIC_CS_EXPECT = 0.8648  # official_metrics_all6 NEW_predicted_semantic
PRED_SEMANTIC_CS_TOL = 0.001


def cs_series(csv_name, team, subm):
    df = pd.read_csv(csv_name)
    m = df[(df["metric"] == "post_mean_consistency_gold")
           & (df["team_name"] == team) & (df["submission_id"] == subm)]
    s = m.set_index("post_id")["value"]
    assert len(s) == 199, f"{csv_name} {team}/{subm}: {len(s)}"
    return s


def f1_series(csv_name, system):
    df = pd.read_csv(csv_name)
    df["system"] = df["system"].astype(str).str.strip()
    s = df[df["system"] == system].set_index("post_id")["f1"]
    assert len(s) == 199, f"{csv_name} {system}: {len(s)}"
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--missing_results", required=True,
                   help="results CSV from scoring the 8 missing conditions "
                        "(team = staged file stem, incl. --team_prefix)")
    p.add_argument("--missing_fidelity", required=True,
                   help="per-summary fidelity CSV for the 8 new conditions")
    p.add_argument("--team_prefix", default="",
                   help="prefix the staged submission files (and therefore "
                        "team names in --missing_results) carry, e.g. 'gprC_'")
    p.add_argument("--results_dir", default=RESULTS,
                   help="directory with the historical results_dev_*.csv "
                        "files for the existing new-prompt conditions")
    p.add_argument("--sweep_metrics", default="outputs/sweep_rerun/official_metrics_all6.csv",
                   help="mean-only sweep metrics CSV (Semantic/Predicted row); "
                        "fallback for the Table-10 grid cell only")
    p.add_argument("--fid_old", default="outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv",
                   help="per-summary fidelity of the existing cluster runs")
    p.add_argument("--fid_extra", default="outputs/abcd_fidelity_wilcoxon/abcd_fidelity_per_summary.csv",
                   help="per-summary fidelity with the predicted structural rows")
    p.add_argument("--fid_local", default="outputs/abcd_fidelity/abcd_fidelity_per_summary.csv",
                   help="per-summary fidelity with NEW_predicted_hybrid-a0.50")
    p.add_argument("--pred_semantic_results", default="",
                   help="results CSV with per-post CS for Predicted/Semantic, "
                        "scored from outputs/sweep_rerun/predicted_semantic.json")
    p.add_argument("--pred_semantic_team", default="gprT_predicted_semantic",
                   help="team_name (= submission_id) of Predicted/Semantic "
                        "rows in --pred_semantic_results")
    p.add_argument("--fid_rescore", default="",
                   help="per-summary fidelity CSV with the rescored conditions "
                        "(predicted_semantic, predicted/rand-retr, random rand-retr)")
    p.add_argument("--out_dir", default="outputs/rebuttal/t10_rebuild",
                   help="output directory (created; written freely)")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    OUT = args.out_dir
    R = args.results_dir if args.results_dir.endswith("/") else args.results_dir + "/"

    sweep = pd.read_csv(args.sweep_metrics, index_col=0)
    missing_team = {  # condition -> tag (underscored for the results CSV)
        ("Semantic", "Random"): "random_semantic",
        ("a0.25", "Gold"): "gold_hybrid_a0.25",
        ("a0.25", "Predicted"): "predicted_hybrid_a0.25",
        ("a0.25", "Random"): "random_hybrid_a0.25",
        ("a0.50", "Random"): "random_hybrid_a0.50",
        ("a0.75", "Gold"): "gold_hybrid_a0.75",
        ("a0.75", "Predicted"): "predicted_hybrid_a0.75",
        ("a0.75", "Random"): "random_hybrid_a0.75",
    }
    for cond, team in missing_team.items():
        missing_team[cond] = args.team_prefix + team

    PER_POST = {
        ("Zero-Shot", "Gold"): (R + "results_dev_2026-10-11_17-44-29.csv", "gold", "zeroshot"),
        ("Zero-Shot", "Predicted"): (R + "results_dev_2026-10-11_17-44-29.csv", "predicted", "zeroshot"),
        ("Zero-Shot", "Random"): (R + "results_dev_2026-10-11_17-44-29.csv", "random", "zeroshot"),
        ("Structural", "Gold"): (R + "results_dev_2026-08-24_10-01-06.csv", "gold", "structural"),
        ("Structural", "Predicted"): (R + "results_dev_2026-08-24_10-01-06.csv", "predicted", "structural"),
        ("Structural", "Random"): (R + "results_dev_2026-08-25_15-13-31.csv", "random", "structural"),
        ("Semantic", "Gold"): (R + "results_dev_2026-08-24_10-01-06.csv", "gold", "semantic"),
        ("a0.50", "Gold"): (R + "results_dev_2026-08-26_21-47-06.csv", "gold", "hybrid-a0.50"),
        ("a0.50", "Predicted"): (R + "results_dev_2026-08-26_21-47-06.csv", "predicted", "hybrid-a0.50"),
        ("Random", "Gold"): (R + "results_dev_2026-09-17_23-51-55.csv", "gold", "rand-retr"),
        ("Random", "Predicted"): (R + "results_dev_2026-10-11_18-48-39.csv", "predicted", "rand-retr"),
        ("Random", "Random"): (R + "results_dev_2026-10-11_18-48-39.csv", "random", "rand-retr"),
    }
    grid = {}
    series = {}
    cs_src = {}   # (mode, label) -> results CSV the per-post CS came from
    for cond, (csv_name, team, subm) in PER_POST.items():
        s = cs_series(csv_name, team, subm)
        series[cond] = s
        cs_src[cond] = csv_name
        grid[cond] = float(s.mean())
    for cond, team in missing_team.items():
        s = cs_series(args.missing_results, team, team)
        series[cond] = s
        cs_src[cond] = args.missing_results
        grid[cond] = float(s.mean())

    # Predicted/Semantic: per-post series from the rescored stored summaries
    # when available; otherwise the mean-only sweep row as a grid fallback.
    pred_sem_per_post = None
    if args.pred_semantic_results and os.path.exists(args.pred_semantic_results):
        s = cs_series(args.pred_semantic_results, args.pred_semantic_team,
                      args.pred_semantic_team)
        mean = float(s.mean())
        if abs(mean - PRED_SEMANTIC_CS_EXPECT) > PRED_SEMANTIC_CS_TOL:
            raise SystemExit(
                f"Predicted/Semantic CS mean {mean:.6f} does not match "
                f"{PRED_SEMANTIC_CS_EXPECT} +/- {PRED_SEMANTIC_CS_TOL} — "
                "wrong stored summaries? STOPPING.")
        series[("Semantic", "Predicted")] = s
        grid[("Semantic", "Predicted")] = mean
        cs_src[("Semantic", "Predicted")] = args.pred_semantic_results
        pred_sem_per_post = s
    else:
        grid[("Semantic", "Predicted")] = float(
            sweep.loc["NEW_predicted_semantic", "post_mean_consistency_gold"])
        print("[grid] Predicted/Semantic: mean-only sweep value used "
              f"{grid[('Semantic', 'Predicted')]} (no per-post series)")

    # All 18 Table-10 cells (6 retrieval modes x 3 label sources) must be
    # present and finite. (The grid also holds the 3 rand-retr conditions,
    # which feed the pooled test but are not Table-10 rows.)
    table_cells = [(m, l) for m in ["Zero-Shot", "Structural", "Semantic",
                                    "a0.25", "a0.50", "a0.75"]
                   for l in LABELS]
    missing_cells = [c for c in table_cells
                     if c not in grid or grid[c] is None
                     or not math.isfinite(grid[c])]
    assert not missing_cells, f"Table-10 cells missing/NaN: {missing_cells}"
    n_series_199 = {k: len(v) for k, v in series.items()}
    assert all(n == 199 for n in n_series_199.values()), \
        f"per-post CS series must have 199 posts: {n_series_199}"

    # ── Table 10 grid ──────────────────────────────────────────────────────
    rows = []
    for mode in ["Zero-Shot", "Structural", "Semantic", "a0.25", "a0.50", "a0.75"]:
        r = {"retrieval": mode}
        for lab in LABELS:
            r[lab] = grid[(mode, lab)]
        rows.append(r)
    t10 = pd.DataFrame(rows)
    t10.to_csv(os.path.join(OUT, "t10_cells_newprompt.csv"), index=False)

    tex = [
        "% Table 10 rebuilt from NEW-prompt outputs (199 annotated posts).",
        "\\begin{tabular}{lccc}", "\\toprule",
        "\\textbf{Retrieval} & \\textbf{Gold} & \\textbf{Predicted} & \\textbf{Random} \\\\",
        "\\midrule",
    ]
    for _, r in t10.iterrows():
        tex.append(f"{r['retrieval']} & {r['Gold']:.4f} & {r['Predicted']:.4f} & {r['Random']:.4f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(OUT, "t10_newprompt_rebuild.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")

    # ── pooled one-shot label-source test (six modes, CS + F1) ─────────────
    need = [args.pred_semantic_results, args.fid_rescore]
    if not all(need):
        print("\n[pooled] SKIPPED — per-post Predicted/Semantic and the "
              "rescored rand-retr/semantic fidelity rows require "
              "--pred_semantic_results and --fid_rescore (t10_rescore "
              "outputs); pass both to run the six-mode pooled test.")
        print(t10.to_string(index=False))
        print(f"\nwrote {OUT}t10_cells_newprompt.csv, t10_newprompt_rebuild.tex")
        return

    fid_files = {}  # csv -> loaded dataframe (system -> f1 series)
    def fid(csv_name, system):
        if csv_name not in fid_files:
            df = pd.read_csv(csv_name)
            df["system"] = df["system"].astype(str).str.strip()
            fid_files[csv_name] = df
        return fid_files[csv_name]

    # (mode, label) -> (fidelity csv, system label)
    F1_SOURCES = {
        ("Structural", "Gold"): (args.fid_old, "gold_structural"),
        ("Structural", "Predicted"): (args.fid_extra, "predicted_structural"),
        ("Structural", "Random"): (args.fid_old, "random_structural"),
        ("Semantic", "Gold"): (args.fid_old, "gold_semantic"),
        ("Semantic", "Predicted"): (args.fid_rescore, "predicted_semantic"),
        ("Semantic", "Random"): (args.missing_fidelity, "random_semantic"),
        ("a0.25", "Gold"): (args.missing_fidelity, "gold_hybrid-a0.25"),
        ("a0.25", "Predicted"): (args.missing_fidelity, "predicted_hybrid-a0.25"),
        ("a0.25", "Random"): (args.missing_fidelity, "random_hybrid-a0.25"),
        ("a0.50", "Gold"): (args.fid_old, "gold_hybrid-a0.50"),
        ("a0.50", "Predicted"): (args.fid_local, "NEW_predicted_hybrid-a0.50"),
        ("a0.50", "Random"): (args.missing_fidelity, "random_hybrid-a0.50"),
        ("a0.75", "Gold"): (args.missing_fidelity, "gold_hybrid-a0.75"),
        ("a0.75", "Predicted"): (args.missing_fidelity, "predicted_hybrid-a0.75"),
        ("a0.75", "Random"): (args.missing_fidelity, "random_hybrid-a0.75"),
        ("Random", "Gold"): (args.fid_old, "gold_rand-retr"),
        ("Random", "Predicted"): (args.fid_rescore, "predicted_rand-retr"),
        ("Random", "Random"): (args.fid_rescore, "random_rand-retr"),
    }

    cs_by_label = {}   # label -> {mode: series}
    f1_by_label = {}
    problems = []
    for label in LABELS:
        cs_by_label[label] = {}
        f1_by_label[label] = {}
        for disp, key in POOLED_MODES:
            if (key, label) not in series:
                problems.append(f"CS series missing for ({key}, {label})")
                continue
            cs_by_label[label][disp] = series[(key, label)]
            src, syslab = F1_SOURCES[(key, label)]
            f1_by_label[label][disp] = f1_series(src, syslab)

    # 18-row condition table — printed BEFORE any test, every row must be
    # new-prompt with 199 posts (prompt provenance documented per source).
    cond_rows = []
    for label in LABELS:
        for disp, _ in POOLED_MODES:
            key = {"structural": "Structural", "semantic": "Semantic",
                   "random": "Random"}.get(disp, disp)
            cs_s = cs_by_label[label].get(disp)
            f1_s = f1_by_label[label].get(disp)
            cond_rows.append({
                "label": label, "method": disp,
                "cs_source": cs_src.get((key, label), ""),
                "f1_source": F1_SOURCES[(key, label)][0],
                "prompt_version": "new",
                "n_posts": (len(cs_s) if cs_s is not None else 0),
                "mean_cs": (float(cs_s.mean()) if cs_s is not None else float("nan")),
                "mean_f1": (float(f1_s.mean()) if f1_s is not None else float("nan")),
            })
    cond = pd.DataFrame(cond_rows)
    bad = [(r.label, r.method, r.n_posts) for r in cond.itertuples()
           if r.prompt_version != "new" or r.n_posts != 199
           or pd.isna(r.mean_cs) or pd.isna(r.mean_f1)]
    print("\n── 18 one-shot conditions (all rows must be new-prompt, 199 posts) ──")
    print(cond.to_string(index=False))
    cond.to_csv(os.path.join(OUT, "t10_condition_sources.csv"), index=False)
    if problems or bad:
        raise SystemExit(f"STOP: condition table invalid — problems: "
                         f"{problems}; bad rows (label, method, n_posts): {bad}")

    # equal-weight per-post average of the six modes (single mean over all
    # six series — no intermediate averaging, which would break equal weights)
    def pooled(label, by_label):
        vals = list(by_label[label].values())
        assert len(vals) == 6, f"{label}: {len(vals)} modes, expected 6"
        return pd.concat(vals).groupby(level=0).mean()

    pooled_data = {m: {l: pooled(l, cs_by_label if m == "cs" else f1_by_label)
                       for l in LABELS}
                   for m in ["cs", "f1"]}
    for metric_name in ["cs", "f1"]:
        for label in LABELS:
            assert len(pooled_data[metric_name][label]) == 199

    pooled_rows = []
    for metric_name in ["cs", "f1"]:
        fam = []
        for a, b in [("Gold", "Predicted"), ("Gold", "Random"), ("Predicted", "Random")]:
            x, y = pooled_data[metric_name][a], pooled_data[metric_name][b]
            common = x.index.intersection(y.index)
            res = wilcoxon_pair(x.loc[common].to_numpy(), y.loc[common].to_numpy())
            fam.append({"metric": metric_name, "pair": f"{a} vs {b}", **res})
        for row, p_adj in zip(fam, holm([r["p_value"] for r in fam])):
            row["p_holm"] = p_adj
            pooled_rows.append(row)
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(os.path.join(OUT, "t10_pooled_label_source.csv"), index=False)

    print(t10.to_string(index=False))
    print()
    print(pooled.to_string(index=False))
    print(f"\nwrote {OUT}t10_cells_newprompt.csv, t10_newprompt_rebuild.tex, "
          f"t10_condition_sources.csv, t10_pooled_label_source.csv")


if __name__ == "__main__":
    main()
