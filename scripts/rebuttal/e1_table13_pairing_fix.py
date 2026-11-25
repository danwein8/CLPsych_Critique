"""E1 - Table 13 pairing fix (2026-11-24 checkpoint follow-up).

The paper's Table 13 / Fig 3-5 inputs pair human/judge ratings of the
OLD-prompt Ours file with metrics computed on the NEW-prompt file (provenance
in phase0_instance_scores_provenance.csv). This script recomputes the
instance-level correlations with metrics from the file the raters actually
rated (old-prompt random_structural):
  - official 6 per-post metrics: results_dev_2026-05-18_13-33-31.csv
    (team random / submission structural)
  - fidelity P/R/F1: outputs/abcd_fidelity_random OLD_random_structural
BLUE / Official_baseline / EAIonFlux keep their existing (correct) metrics.

Outputs (outputs/rebuttal/e1/):
  e1_table13_corrected.csv       corrected vs paper rho, delta, per cell
  instance_correlations_human_corrected.csv   (fig4 + instance heatmap input)
  instance_correlations_judge_corrected.csv   (fig5 input)
  system_scores_corrected.csv                 (fig3 input)
  spearman_rho_matrix_corrected.csv          (system-level 13x13 heatmap input)
  e1_fig6_table5_check.csv     ours-row CS values used by Fig 6 / Table 5

Generators that read the ORIGINAL paths (not modified, per instruction):
  figure_generators/figure_generator.py fig3  -> system_scores.csv
  figure_generators/figure_generator.py fig4  -> human_vs_metrics/instance_correlations.csv
  figure_generators/figure_generator.py fig5  -> mistral_judge/instance_correlations.csv
  figure_generators/make_paper_heatmaps.py    -> human_vs_metrics/spearman_rho_matrix.csv
Corrected copies of those CSVs live in outputs/rebuttal/e1/ (the generators
are NOT modified; to render corrected figures, point them at this folder).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from common import REPO_ROOT, out_dir
from scipy.stats import spearmanr

OUT = out_dir("e1")
os.chdir(REPO_ROOT)

METRIC_COLS = ["post_max_contradiction_evidence", "post_max_contradiction_gold",
               "post_max_entailment_evidence", "post_max_entailment_gold",
               "post_mean_consistency_evidence", "post_mean_consistency_gold"]
FID_COLS = ["fid_precision", "fid_recall", "fid_f1"]
SYSMAP = {"aeion-flux_task-b-k5": "EAIonFlux",
          "baseline-task-b_baseline-task-b": "Official_baseline",
          "blue-task-b_blue-task-b": "BLUE", "random_structural": "Ours"}

# ── corrected metric frames ──────────────────────────────────────────────────
# old-prompt Ours metrics (what the raters rated)
old_official = pd.read_csv("clpsych2025/evaluation/results/results_dev_2026-05-18_13-33-31.csv")
old_official = old_official[(old_official["team_name"] == "random")
                             & (old_official["submission_id"] == "structural")
                             & (old_official["task"].astype(str) == "B")]
old_official = old_official.pivot_table(index="post_id", columns="metric",
                                        values="value")
old_official.index = old_official.index.astype(str)
fid_old = pd.read_csv("outputs/abcd_fidelity_random/abcd_fidelity_per_summary.csv")
fid_old["system"] = fid_old["system"].astype(str).str.strip()
fid_old = fid_old[fid_old["system"] == "OLD_random_structural"].set_index("post_id")
fid_old = fid_old.rename(columns={"precision": "fid_precision", "recall": "fid_recall",
                                  "f1": "fid_f1"})

for source, tag in [("outputs/final_analysis/human_vs_metrics/instance_scores.csv", "human"),
                    ("outputs/final_analysis/mistral_judge/instance_scores.csv", "judge20b")]:
    scores = pd.read_csv(source)
    scores["instance"] = scores["instance"].astype(str)
    our_mask = scores["system"] == "random_structural"
    our = scores[our_mask].copy()
    fixed = our.set_index("instance")
    for m in METRIC_COLS:
        fixed.loc[:, m] = old_official.loc[fixed.index, m].values
    for m in FID_COLS:
        fixed.loc[:, m] = fid_old.loc[fixed.index, m].values
    fixed = fixed.reset_index()
    scores.loc[our_mask, list(METRIC_COLS) + FID_COLS] = fixed[
        list(METRIC_COLS) + FID_COLS].values
    scores.to_csv(os.path.join(OUT, f"instance_scores_corrected_{tag}.csv"), index=False)

    # correlations (Table 13 format: 6 official metrics; fidelity added)
    stored = pd.read_csv(source.replace("instance_scores", "instance_correlations"))
    rows = []
    rater_cols = [c for c in scores.columns if c.startswith("human::")]
    for hc in rater_cols:
        for m in METRIC_COLS + FID_COLS:
            pair = scores[[hc, m]].dropna()
            if len(pair) >= 3 and pair[hc].nunique() > 1 and pair[m].nunique() > 1:
                rho, p = spearmanr(pair[hc], pair[m])
            else:
                rho, p = float("nan"), float("nan")
            srow = stored[(stored["human"] == hc) & (stored["metric"] == m)] \
                if m in METRIC_COLS else pd.DataFrame()
            rho_paper = float(srow["rho"].iloc[0]) if len(srow) else float("nan")
            rows.append({"rater_col": hc, "metric": m, "n": len(pair),
                         "rho_corrected": round(rho, 6),
                         "rho_paper": rho_paper,
                         "delta": round(rho - rho_paper, 6) if rho_paper == rho_paper
                         and rho == rho else float("nan"),
                         "p_value": p, "in_paper_table13": bool(len(srow))})
    t13 = pd.DataFrame(rows)
    t13.to_csv(os.path.join(OUT, f"e1_table13_corrected_{tag}.csv"), index=False)
    # fig4/fig5 input format
    corr_out = t13.rename(columns={"rater_col": "human", "rho_corrected": "rho"})
    corr_out[["human", "metric", "rho", "p_value", "n"]].to_csv(
        os.path.join(OUT, f"instance_correlations_{tag}_corrected.csv"), index=False)

# ── system-level corrected scores (fig3 + 13x13 heatmap input) ──────────────
sys_scores = pd.read_csv("outputs/final_analysis/human_vs_metrics/system_scores.csv",
                         index_col=0)
# replace the 6 official metrics with old-prompt means and add old fidelity means
for m in METRIC_COLS:
    sys_scores.loc["random_structural", m] = old_official[m].mean()
sys_scores.loc["random_structural", "fid_precision"] = fid_old["fid_precision"].mean()
sys_scores.loc["random_structural", "fid_recall"] = fid_old["fid_recall"].mean()
sys_scores.loc["random_structural", "fid_f1"] = fid_old["fid_f1"].mean()
sys_scores.to_csv(os.path.join(OUT, "system_scores_corrected.csv"))

# 13x13 spearman matrix (same construction as the stored spearman_rho_matrix)
cols13 = list(sys_scores.columns)
rho = pd.DataFrame(np.eye(len(cols13)), index=cols13, columns=cols13)
for i in range(len(cols13)):
    for j in range(i):
        pair = sys_scores[[cols13[i], cols13[j]]].dropna()
        if len(pair) >= 3 and pair.nunique().min() > 1:
            r, _ = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            rho.iloc[i, j] = rho.iloc[j, i] = r
        else:
            rho.iloc[i, j] = rho.iloc[j, i] = float("nan")
rho.to_csv(os.path.join(OUT, "spearman_rho_matrix_corrected.csv"))

# ── Fig 6 / Table 5 check: ours-row CS in the task31 CSV ────────────────────
t31 = pd.read_csv("outputs/task31_eval/task31_by_system_20261025-204714.csv")
t31_ours = t31[t31["system"].isin(["random_structural", "gold_structural",
                                   "gold_semantic"])]
t31_ours = t31_ours[["system", "mean_cs", "mean_ct", "mean_rouge_l_recall",
                     "rank_cs", "mean_rank"]]
cs_check = pd.DataFrame([
    {"item": "Fig 6 / Table 5 ours rows", "system": r["system"],
     "task31_CS": r["mean_cs"], "old_prompt_CS": {
         "random_structural": 0.879908, "gold_structural": 0.876188,
         "gold_semantic": 0.859921}[r["system"]],
     "task31_rank_cs": r["rank_cs"], "task31_mean_rank": r["mean_rank"],
     "note": "task31 CSV used the eval_systems files of 2026-10-25 = "
             "old-prompt unsuffixed files; pairing with ratings is correct; "
             "no change needed"}
    for _, r in t31_ours.iterrows()])
cs_check.to_csv(os.path.join(OUT, "e1_fig6_table5_check.csv"), index=False)

print("wrote e1 outputs:")
for f in sorted(os.listdir(OUT)):
    print("  " + f)
t13 = pd.read_csv(os.path.join(OUT, "e1_table13_corrected_human.csv"))
changed = t13[t13["in_paper_table13"] & t13["delta"].notna() & (t13["delta"].abs() > 1e-6)]
print(f"\nTable 13 cells changed by the pairing fix: {len(changed)} of 42")
print(changed[["rater_col", "metric", "rho_paper", "rho_corrected", "delta"]]
      .to_string(index=False))
print("\nE1 DONE")
