"""F1 - instance-level fidelity correlations (REBUTTAL_AGENT_PLAN.md, W11/W10/W13/R1-1).

ABCD-fidelity P, R, F1 per post for the 4 human-evaluated systems vs:
  - the human 3-rater consensus (q1-q3d),
  - the 20b judge, and the 120b judge,
pooled over the 120 human-evaluated (system, post) items, and within-system
(n=30 per system, all four systems reported).

The fidelity files are the ones matching what the raters/judges scored:
ST-top1 = BLUE, ST-Baseline = BASELINE (cluster run); ST-top2 (8B) = the June
llama3.1:8b run; Ours Rand/St = the OLD-prompt random_structural run (SHA-
identical to the judged file). All at tau_recall = tau_precision = 0.5.

q3c is oriented lower-is-better (negated), matching Table 13/Table 14.

Outputs (outputs/rebuttal/f1/):
  f1_instance_corr.csv, f1_within_system.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import (JC, JUDGE_120B, JUDGE_20B_PAPER, REPO_ROOT,
                    human_consensus, judge_consensus, out_dir)
from scipy.stats import spearmanr

OUT = out_dir("f1")
os.chdir(REPO_ROOT)

FID_SOURCES = [
    ("BLUE", "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv", "BLUE"),
    ("Official_baseline", "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv", "BASELINE"),
    ("EAIonFlux", "outputs/abcd_fidelity_random/abcd_fidelity_per_summary.csv", "EAIonFlux"),
    ("Ours", "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv", "Ours_random-structural"),
]

frames = []
for judged_label, path, sys_row in FID_SOURCES:
    df = pd.read_csv(path)
    df["system"] = df["system"].astype(str).str.strip()
    sub = df[df["system"] == sys_row][["post_id", "precision", "recall", "f1", "n_asserted"]].copy()
    sub["system"] = judged_label
    sub["post_id"] = sub["post_id"].astype(str)
    assert len(sub) == 199, f"{judged_label}: {len(sub)} rows"
    frames.append(sub)
fid = pd.concat(frames, ignore_index=True)
fid = fid.set_index(["system", "post_id"])

hcons = human_consensus()
j20 = judge_consensus(JUDGE_20B_PAPER)
j120 = judge_consensus(JUDGE_120B)
for c in JC:
    if "unsupported" in c.lower():
        pass  # already negated in all three consensus frames

RATERS = {"human": hcons, "judge_20b": j20, "judge_120b": j120}
FID_COLS = ["precision", "recall", "f1", "n_asserted"]


def corr_table(scope, items=None):
    rows = []
    idx = items if items is not None else fid.index
    for rater_name, rater in RATERS.items():
        for c in JC:
            for fc in FID_COLS:
                pair = pd.DataFrame({"rating": rater[c].reindex(idx),
                                     "fid": fid[fc].reindex(idx)}).dropna()
                if len(pair) >= 3 and pair["rating"].nunique() > 1 and pair["fid"].nunique() > 1:
                    rho, p = spearmanr(pair["rating"], pair["fid"])
                else:
                    rho, p = float("nan"), float("nan")
                rows.append({"scope": scope, "rater": rater_name, "question": c,
                             "fidelity_measure": fc, "n": len(pair),
                             "spearman_rho": round(rho, 6), "p_value": p})
    return rows


rows = corr_table("pooled_120")
for system in ["BLUE", "Official_baseline", "EAIonFlux", "Ours"]:
    sys_items = fid[fid.index.get_level_values("system") == system].index
    rows += corr_table(f"within_{system}", sys_items)

out = pd.DataFrame(rows)
out["orientation"] = "q3c negated (lower-is-better)"
out.to_csv(os.path.join(OUT, "f1_instance_corr.csv"), index=False)
pooled = out[out["scope"] == "pooled_120"]
within = out[out["scope"] != "pooled_120"]
within.to_csv(os.path.join(OUT, "f1_within_system.csv"), index=False)
print("wrote f1_instance_corr.csv + f1_within_system.csv")
print("\nPooled (n=120 per cell):")
piv = pooled.pivot_table(index=["rater", "question"], columns="fidelity_measure",
                         values="spearman_rho")
print(piv[["precision", "recall", "f1", "n_asserted"]].round(3).to_string())
print("\nWithin-system F1 correlations (n=30, small n):")
w = within[within["fidelity_measure"] == "f1"].pivot_table(
    index=["scope", "rater"], columns="question", values="spearman_rho")
print(w[JC].round(3).to_string())
