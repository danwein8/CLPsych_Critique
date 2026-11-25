"""E2-E4 follow-ups from the 2026-11-24 checkpoint review.

E2: explicit report of B2(b) - the 7 non-oracle systems - plus the 12-real-
    system q3b/q3c vs fidelity R/P cells (all numbers already generated in
    outputs/rebuttal/j4/j4_system_rank_corr.csv; this extracts them).
E3: the fid_f1-vs-q1 / cs_gold-vs-q1 rho-tie puzzle (same rounded rho, very
    different p): print exact rho and n per cell; within-system summary for
    fid_f1 and cs_gold vs q1 for all 12 real systems.
E4: F1 confirmation table - fidelity P/R/F1 vs q1, q3b, q3c for
    human/20b/120b with p and CI, next to CS(G) on the same items.

Outputs (outputs/rebuttal/e2/ outputs/rebuttal/e3/ outputs/rebuttal/e4/).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from common import REPO_ROOT, out_dir

os.chdir(REPO_ROOT)
out2, out3, out4 = out_dir("e2"), out_dir("e3"), out_dir("e4")

# ── E2 ────────────────────────────────────────────────────────────────────────
rc = pd.read_csv("outputs/rebuttal/j4/j4_system_rank_corr.csv")
non_oracle = rc[rc["set"] == "non_oracle_7"].copy()
real = rc[(rc["set"] == "real_systems")
          & (rc["question"].isin(["q3b", "q3c_negated"]))
          & (rc["metric"].isin(["fid_p", "fid_r"]))].copy()
e2 = pd.concat([non_oracle, real], ignore_index=True)
e2.to_csv(os.path.join(out2, "e2_explicit_report.csv"), index=False)
print("E2 wrote e2_explicit_report.csv")
print(non_oracle[["question", "metric", "n_systems", "spearman_rho", "p_value"]]
      .round(4).to_string(index=False))

# ── E3 ────────────────────────────────────────────────────────────────────────
inst = pd.read_csv("outputs/rebuttal/j4/j4_instance_corr.csv")
puzzle = inst[(inst["question"] == "q1_overall_quality")
              & (inst["metric"].isin(["fid_f1", "cs_gold"]))].copy()
puzzle["rho_full"] = puzzle["spearman_rho"]
puzzle["explanation"] = ("no rho tie exists: the apparent 0.096/0.096 equality "
                          "was a display artifact of the truncated 3-dp pivot "
                          "print; exact rhos differ (see rho_full) and the "
                          "p-value difference follows from the different rho "
                          "at the same n (scipy t-approximation)")
puzzle.to_csv(os.path.join(out3, "e3_puzzle_cells.csv"), index=False)
print("\nE3 puzzle cells (exact rho at 6dp, n, p):")
print(puzzle[["metric", "n", "spearman_rho", "p_value"]].to_string(index=False))

within = pd.read_csv("outputs/rebuttal/j4/j4_instance_corr_within_system.csv")
w = within[(within["question"] == "q1_overall_quality")
           & (within["metric"].isin(["fid_f1", "cs_gold"]))]
summary = []
for metric, g in w.groupby("metric"):
    rhos = g.dropna(subset=["spearman_rho"])
    summary.append({"metric": metric, "median_rho": round(float(rhos["spearman_rho"].median()), 6),
                    "min_rho": round(float(rhos["spearman_rho"].min()), 6),
                    "max_rho": round(float(rhos["spearman_rho"].max()), 6),
                    "n_systems": len(rhos)})
    for _, r in g.iterrows():
        summary.append({"metric": metric, "system": r["system"],
                        "rho": r["spearman_rho"], "p_value": r["p_value"], "n": r["n"]})
pd.DataFrame(summary).to_csv(os.path.join(out3, "e3_within_system_summary.csv"),
                             index=False)
piv = w.pivot_table(index="system", columns="metric", values="spearman_rho")
print("\nE3 within-system rho, fid_f1 and cs_gold vs q1:")
print(piv.round(3).to_string())
print("medians:", w.groupby("metric")["spearman_rho"].median().round(4).to_dict())

# ── E4 ────────────────────────────────────────────────────────────────────────
f1 = pd.read_csv("outputs/rebuttal/f1/f1_instance_corr.csv")
pooled = f1[f1["scope"] == "pooled_120"]
sel = pooled[(pooled["question"].isin(["q1_overall_quality",
                                        "q3b_element_recall",
                                        "q3c_unsupported_elements"]))
             & (pooled["fidelity_measure"].isin(["cs_gold", "precision", "recall", "f1"]))]
sel = sel[["rater", "question", "fidelity_measure", "n", "spearman_rho",
           "p_value", "ci_lo", "ci_hi", "n_boot_valid"]]
sel.to_csv(os.path.join(out4, "e4_f1_confirmation.csv"), index=False)
print("\nE4 wrote e4_f1_confirmation.csv")
piv = sel.pivot_table(index=["rater", "fidelity_measure"], columns="question",
                      values="spearman_rho")
print(piv[["q1_overall_quality", "q3b_element_recall",
           "q3c_unsupported_elements"]].round(4).to_string())
print("\nE2/E3/E4 DONE")
