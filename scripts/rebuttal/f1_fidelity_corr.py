"""F1 - instance-level fidelity correlations (REBUTTAL_AGENT_PLAN.md, W11/W10/W13/R1-1).

ABCD-fidelity P, R, F1 per post for the 4 human-evaluated systems, plus the
official per-post CS vs gold (CS(G)), vs:
  - the human 3-rater consensus (q1-q3d),
  - the 20b judge, and the 120b judge,
pooled over the 120 human-evaluated (system, post) items, and within-system
(n=30 per system, all four systems reported).

Every correlation carries n, a Spearman p-value and a 95% percentile
bootstrap CI (1000 resamples, seed 0; A4 correction, 2026-11-24).

The fidelity files are the ones matching what the raters/judges scored:
  ST-top1 = BLUE, ST-Baseline = BASELINE (cluster run); ST-top2 (8B) = the June
  llama3.1:8b run; Ours Rand/St = the OLD-prompt random_structural run (SHA-
  identical to the judged file; verified in a2_ours_oldepoch.py). All at
  tau_recall = tau_precision = 0.5. CS(G) per post comes from the official
  results CSV of the same runs (BLUE/BASELINE: cluster 2026-10-25; 8B:
  2026-06-28; Ours old-prompt: May 18).

q3c is oriented lower-is-better (negated), matching Table 13/Table 14.

Outputs (outputs/rebuttal/f1/):
  f1_instance_corr.csv, f1_within_system.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from common import (JC, JUDGE_120B, JUDGE_20B_PAPER, REPO_ROOT,
                    human_consensus, judge_consensus, out_dir)
from scipy.stats import spearmanr

OUT = out_dir("f1")
os.chdir(REPO_ROOT)

N_BOOT, SEED = 1000, 0

FID_SOURCES = [
    ("BLUE", "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv", "BLUE"),
    ("Official_baseline", "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv", "BASELINE"),
    ("EAIonFlux", "outputs/abcd_fidelity_random/abcd_fidelity_per_summary.csv", "EAIonFlux"),
    ("Ours", "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv", "Ours_random-structural"),
]
CS_SOURCES = {
    "BLUE": ("outputs/results/results_dev_2026-10-25_22-01-00.csv", "BLUE", "BLUE"),
    "Official_baseline": ("outputs/results/results_dev_2026-10-25_22-01-00.csv", "BASELINE", "BASELINE"),
    "EAIonFlux": ("clpsych2025/evaluation/results/results_dev_2026-06-28_22-44-44.csv",
                  "aeion-flux", "task-b-k5"),
    "Ours": ("clpsych2025/evaluation/results/results_dev_2026-05-18_13-33-31.csv",
             "random", "structural"),
}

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

# CS(G) per post for the same four runs
cs_frames = []
for judged_label, (csf, team, subm) in CS_SOURCES.items():
    df = pd.read_csv(csf)
    df = df[(df["metric"] == "post_mean_consistency_gold")
            & (df["team_name"] == team) & (df["submission_id"] == subm)
            & (df["task"].astype(str) == "B")]
    s = df[["post_id", "value"]].copy()
    s.columns = ["post_id", "cs_gold"]
    s["system"] = judged_label
    s["post_id"] = s["post_id"].astype(str)
    assert len(s) == 199, f"CS {judged_label}: {len(s)}"
    cs_frames.append(s)
fid = fid.merge(pd.concat(cs_frames, ignore_index=True),
                on=["system", "post_id"], how="left", validate="1:1")
assert fid["cs_gold"].notna().all()
fid = fid.set_index(["system", "post_id"])

hcons = human_consensus()
j20 = judge_consensus(JUDGE_20B_PAPER)
j120 = judge_consensus(JUDGE_120B)

RATERS = {"human": hcons, "judge_20b": j20, "judge_120b": j120}
FID_COLS = ["cs_gold", "precision", "recall", "f1", "n_asserted"]


def boot_ci(x, y):
    """Spearman + 95% percentile bootstrap CI (N_BOOT resamples, rng(SEED)).
    Returns (rho, p, ci_lo, ci_hi, n_boot_valid, n_boot_nan)."""
    rho, p = spearmanr(x, y)
    n = len(x)
    rng = np.random.default_rng(SEED)
    valid, n_nan = [], 0
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        try:
            r, _ = spearmanr(x[idx], y[idx])
        except ValueError:
            n_nan += 1
            continue
        if np.isnan(r):
            n_nan += 1
            continue
        valid.append(r)
    if valid:
        lo, hi = np.percentile(valid, [2.5, 97.5])
    else:
        lo, hi = float("nan"), float("nan")
    return rho, p, lo, hi, len(valid), n_nan


def corr_table(scope, items=None):
    rows = []
    idx = items if items is not None else fid.index
    for rater_name, rater in RATERS.items():
        for c in JC:
            for fc in FID_COLS:
                pair = pd.DataFrame({"rating": rater[c].reindex(idx),
                                     "fid": fid[fc].reindex(idx)}).dropna()
                if len(pair) >= 3 and pair["rating"].nunique() > 1 and pair["fid"].nunique() > 1:
                    rho, p, lo, hi, nb, nnan = boot_ci(pair["rating"].to_numpy(),
                                                       pair["fid"].to_numpy())
                else:
                    rho = p = lo = hi = float("nan")
                    nb, nnan = 0, N_BOOT
                rows.append({"scope": scope, "rater": rater_name, "question": c,
                             "fidelity_measure": fc, "n": len(pair),
                             "spearman_rho": round(rho, 6) if rho == rho else rho,
                             "p_value": p, "ci_lo": round(lo, 6) if lo == lo else lo,
                             "ci_hi": round(hi, 6) if hi == hi else hi,
                             "n_boot_valid": nb, "n_boot_nan": nnan,
                             "boot_resamples": N_BOOT, "boot_seed": SEED})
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
print(piv[FID_COLS].round(3).to_string())
print("\nPooled CS(G) vs q1 (for direct comparison with fidelity F1 vs q1):")
sel = pooled[(pooled["question"] == "q1_overall_quality")
             & (pooled["fidelity_measure"].isin(["cs_gold", "f1"]))]
print(sel[["rater", "fidelity_measure", "n", "spearman_rho", "p_value",
            "ci_lo", "ci_hi"]].round(4).to_string(index=False))
print("\nWithin-system F1 correlations (n=30, small n):")
w = within[within["fidelity_measure"] == "f1"].pivot_table(
    index=["scope", "rater"], columns="question", values="spearman_rho")
print(w[JC].round(3).to_string())
print("\nF1 DONE")
