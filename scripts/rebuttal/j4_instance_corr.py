"""J4 (part 2) - instance-level correlations: Table 13 equivalent with the
120b judge as rater (REBUTTAL_AGENT_PLAN.md J4, B3 of the 2026-11-24
instructions).

Per (system, post) item: judge rating (q1-q3d) vs the 6 official per-post
metrics (CS/CT/EA x gold/evidence) and fidelity P/R/F1, pooled over the real
systems, and within each system.

q3c is negated (lower-is-better), matching Table 13. Every correlation
carries n, p and a 95% percentile bootstrap CI (1000 resamples, seed 0).

Outputs (outputs/rebuttal/j4/):
  j4_instance_corr.csv, j4_instance_corr_within_system.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from common import (JC, REPO_ROOT, fraction_to_value, load_judge_raw, out_dir)
from j4_metrics import REAL_SYSTEMS, system_metrics
from scipy.stats import spearmanr

OUT = out_dir("j4")
os.chdir(REPO_ROOT)

N_BOOT, SEED = 1000, 0
METRICS = ["cs_gold", "cs_evidence", "ct_gold", "ct_evidence", "ea_gold",
           "ea_evidence", "fid_precision", "fid_recall", "fid_f1"]

raw = load_judge_raw("outputs/j4_allsys/llm_judge.csv").drop_duplicates(
    subset=["system", "post_id"], keep="first")
J = raw[["system", "post_id"]].copy()
for c in JC:
    if c in ("q3b_element_recall", "q3d_polarity_correctness"):
        J[c] = raw[c].map(fraction_to_value)
    else:
        J[c] = pd.to_numeric(raw[c], errors="coerce")
# Table-13 orientation: q3c lower-is-better -> negate
J["q3c_unsupported_elements"] = -J["q3c_unsupported_elements"]

metrics = system_metrics()
data = J.merge(metrics, on=["system", "post_id"], how="inner")
data = data[data["system"].isin(REAL_SYSTEMS)]
print(f"real-system items: {len(data)} (12 systems x 199 minus 6 truncated)")


def boot_ci(x, y):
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


def corr_rows(scope, frame):
    rows = []
    for c in JC:
        for m in METRICS:
            pair = frame[["rating", m]].dropna()
            if len(pair) >= 3 and pair["rating"].nunique() > 1 and pair[m].nunique() > 1:
                rho, p, lo, hi, nb, nnan = boot_ci(pair[c].values
                                                   if False else pair["rating"].to_numpy(),
                                                   pair[m].to_numpy())
            else:
                rho = p = lo = hi = float("nan")
                nb, nnan = 0, N_BOOT
            rows.append({
                "scope": scope, "question": c, "metric": m, "n": len(pair),
                "spearman_rho": round(rho, 6) if rho == rho else rho,
                "p_value": p, "ci_lo": round(lo, 6) if lo == lo else lo,
                "ci_hi": round(hi, 6) if hi == hi else hi,
                "n_boot_valid": nb, "n_boot_nan": nnan,
                "boot_resamples": N_BOOT, "boot_seed": SEED})
    return rows


rows = []
for c in JC:
    sub = data[[c, *METRICS]].rename(columns={c: "rating"})
    for m in METRICS:
        pair = sub[["rating", m]].dropna()
        if len(pair) >= 3 and pair["rating"].nunique() > 1 and pair[m].nunique() > 1:
            rho, p, lo, hi, nb, nnan = boot_ci(pair["rating"].to_numpy(),
                                               pair[m].to_numpy())
        else:
            rho = p = lo = hi = float("nan")
            nb, nnan = 0, N_BOOT
        rows.append({"scope": "pooled_real_systems", "question": c, "metric": m,
                     "n": len(pair), "spearman_rho": round(rho, 6) if rho == rho else rho,
                     "p_value": p, "ci_lo": round(lo, 6) if lo == lo else lo,
                     "ci_hi": round(hi, 6) if hi == hi else hi,
                     "n_boot_valid": nb, "n_boot_nan": nnan,
                     "boot_resamples": N_BOOT, "boot_seed": SEED})
pooled = pd.DataFrame(rows)
pooled.to_csv(os.path.join(OUT, "j4_instance_corr.csv"), index=False)
print("wrote j4_instance_corr.csv")

# ── within each system ────────────────────────────────────────────────────────
wrows = []
for system in REAL_SYSTEMS:
    g = data[data["system"] == system]
    for c in JC:
        for m in METRICS:
            pair = g[[c, m]].dropna()
            if len(pair) >= 3 and pair[c].nunique() > 1 and pair[m].nunique() > 1:
                rho, p = spearmanr(pair[c], pair[m])
            else:
                rho, p = float("nan"), float("nan")
            wrows.append({"system": system, "question": c, "metric": m,
                          "n": len(pair),
                          "spearman_rho": round(rho, 6) if rho == rho else rho,
                          "p_value": p})
within = pd.DataFrame(wrows)
within.to_csv(os.path.join(OUT, "j4_instance_corr_within_system.csv"), index=False)
print("wrote j4_instance_corr_within_system.csv")

piv = pooled.pivot_table(index="metric", columns="question", values="spearman_rho")
print("\nPooled instance correlations (real systems, n per cell in the CSV):")
print(piv[JC].round(3).to_string())
print("\nJ4 instance-level DONE")
