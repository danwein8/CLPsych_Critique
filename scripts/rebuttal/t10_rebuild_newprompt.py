"""Rebuild paper Table 10 (18-condition CS grid) from NEW-prompt runs only,
and run the pooled one-shot label-source test over the 15 new-prompt
one-shot conditions (paired Wilcoxon, Holm over the 3 pairs per metric).

PREPARED BUT NOT RUN: requires the missing 8 conditions' scored outputs.
Run after pipelines/score_missing_conditions.sh:

    python scripts/rebuttal/t10_rebuild_newprompt.py \
        --missing_results <results CSV from scoring the missing runs> \
        --missing_fidelity <abcd_fidelity per-summary CSV for the new runs>

Existing NEW-prompt sources (199 annotated posts):
  zeroshot x3      results_dev_2026-10-11_17-44-29.csv (gold/predicted;
                   random = Aug-25 generation, scored in the same CSV)
  structural x3    results_dev_2026-08-24_10-01-06.csv (gold/predicted),
                   results_dev_2026-08-25_15-13-31.csv (random)
  semantic gold    results_dev_2026-08-24_10-01-06.csv
  semantic pred    outputs/sweep_rerun/official_metrics_all6.csv (mean only)
  semantic random, a0.25 x3, a0.75 x3, a0.50 random  -> the 8 missing runs
  a0.50 gold/pred  results_dev_2026-08-26_21-47-06.csv
  random-retr gold results_dev_2026-09-17_23-51-55.csv
  random-retr pred/random  results_dev_2026-10-11_18-48-39.csv

Outputs: outputs/rebuttal/t10_rebuild/  (cells CSV + LaTeX fragment +
pooled test CSV + LaTeX fragment).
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


def cs_series(csv_name, team, subm):
    df = pd.read_csv(csv_name)
    m = df[(df["metric"] == "post_mean_consistency_gold")
           & (df["team_name"] == team) & (df["submission_id"] == subm)]
    s = m.set_index("post_id")["value"]
    assert len(s) == 199, f"{csv_name} {team}/{subm}: {len(s)}"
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
                    help="mean-only sweep metrics CSV (Semantic/Predicted row)")
    p.add_argument("--fid_old", default="outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv",
                    help="per-summary fidelity of the existing cluster runs")
    p.add_argument("--fid_extra", default="outputs/abcd_fidelity_wilcoxon/abcd_fidelity_per_summary.csv",
                    help="per-summary fidelity of the semantic gold/pred runs")
    p.add_argument("--out_dir", default="outputs/rebuttal/t10_rebuild",
                    help="output directory (created; written freely)")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    OUT = args.out_dir
    R = args.results_dir if args.results_dir.endswith("/") else args.results_dir + "/"

    sweep = pd.read_csv(args.sweep_metrics, index_col=0)
    # condition -> team name in the new results CSV. The staged submission
    # files (score_missing_conditions.sh) carry the tag with dashes replaced
    # by underscores, so team names are underscored; the fidelity CSV keeps
    # the dashed tags as system labels (see pooled_f1 below).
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
    for cond, (csv_name, team, subm) in PER_POST.items():
        s = cs_series(csv_name, team, subm)
        series[cond] = s
        grid[cond] = float(s.mean())
    for cond, team in missing_team.items():
        s = cs_series(args.missing_results, team, team)
        series[cond] = s
        grid[cond] = float(s.mean())
    grid[("Semantic", "Predicted")] = float(
        sweep.loc["NEW_predicted_semantic", "post_mean_consistency_gold"])  # mean only

    # All 18 Table-10 cells (6 retrieval modes x 3 label sources) must be
    # present and finite — run this only once all 8 missing conditions are
    # scored. (The grid also holds the 3 random-retrieval conditions, which
    # feed the pooled test but are not Table-10 rows.)
    table_cells = [(m, l) for m in ["Zero-Shot", "Structural", "Semantic",
                                    "a0.25", "a0.50", "a0.75"]
                   for l in ["Gold", "Predicted", "Random"]]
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
        for lab in ["Gold", "Predicted", "Random"]:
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

    # ── pooled one-shot label-source test (15 conditions) ──────────────────
    fid_new = pd.read_csv(args.missing_fidelity)
    fid_new["system"] = fid_new["system"].astype(str).str.strip()

    def pooled(label, metric, fid_file=None, fid_rows=()):
        vals = []
        if fid_file:
            df = pd.read_csv(fid_file)
            df["system"] = df["system"].astype(str).str.strip()
            for row in fid_rows:
                vals.append(df[df["system"] == row].set_index("post_id")[metric])
        else:
            for (mode, lab), s in series.items():
                if lab == label and mode != "Zero-Shot":
                    vals.append(s)
        return pd.concat(vals).groupby(level=0).mean()

    # Pooled CS: average the per-post CS across the 5 one-shot modes
    def pooled_cs(label):
        vals = [s for (mode, lab), s in series.items()
                if lab == label and mode != "Zero-Shot"]
        return pd.concat(vals).groupby(level=0).mean()

    # Pooled fidelity F1: average across the one-shot modes; existing runs
    # from --fid_old (the cluster fidelity sweep), new runs from
    # --missing_fidelity (system labels = the dashed condition tags).
    fid_old = pd.read_csv(args.fid_old)
    fid_old["system"] = fid_old["system"].astype(str).str.strip()

    def pooled_f1(label):
        old_rows = {"Gold": "gold_structural", "Predicted": "predicted_structural",
                    "Random": "random_structural"}
        vals = [fid_old[fid_old["system"] == old_rows[label]].set_index("post_id")["f1"]]
        new_rows = {
            "Gold": ["gold_hybrid-a0.25", "gold_hybrid-a0.75"],
            "Predicted": ["predicted_hybrid-a0.25", "predicted_hybrid-a0.75"],
            "Random": ["random_semantic", "random_hybrid-a0.25",
                       "random_hybrid-a0.50", "random_hybrid-a0.75"],
        }[label]
        vals += [fid_new[fid_new["system"] == r].set_index("post_id")["f1"] for r in new_rows]
        for r in new_rows:
            got = fid_new[fid_new["system"] == r]
            assert len(got) == 199, f"fidelity rows for {r}: {len(got)} != 199"
        return pd.concat(vals).groupby(level=0).mean()

    pooled_data = {"cs": {l: pooled_cs(l) for l in ["Gold", "Predicted", "Random"]},
                   "f1": {l: pooled_f1(l) for l in ["Gold", "Predicted", "Random"]}}
    # note: semantic-old for gold/predicted comes from --fid_extra
    # per-post CSV; added below if present
    for label, row in [("Gold", "gold_semantic"), ("Predicted", "predicted_semantic")]:
        fp = args.fid_extra
        if os.path.exists(fp):
            d = pd.read_csv(fp)
            d["system"] = d["system"].astype(str).str.strip()
            extra = d[d["system"] == row].set_index("post_id")["f1"]
            base = pooled_data["f1"][label]
            pooled_data["f1"][label] = pd.concat([base, extra]).groupby(level=0).mean()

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
          f"t10_pooled_label_source.csv")


if __name__ == "__main__":
    main()
