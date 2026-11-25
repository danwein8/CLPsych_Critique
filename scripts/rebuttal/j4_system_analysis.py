"""J4 (part 1) - system-level analysis of the 18-system judge run
(REBUTTAL_AGENT_PLAN.md J4, R3-2/R3-4/W10/R1-1; B2 + B4 of the 2026-11-24
instructions).

- mean judge rating per system per question with 95% bootstrap CI;
- Spearman of system means (q1, q3, q3b, q3c) vs CS, CT, EA, fidelity
  P/R/F1: (a) across all real systems (Gold (summary) and the constants
  excluded), (b) across the 7 shared-task systems (st_7 = ST-Baseline +
  ST-top1..top6; ST-top2 = the 70B run; these are NOT oracle-free: ST-top2..top5
  receive the gold Task A output), (c) with all systems included (constants as
  a separate table);
- system ranking by judge q1 vs rankings by CS and by fidelity F1 (Kendall tau);
- B4 sanity: judge ratings for Gold (summary) / Constant-B / Constant-C /
  U1-U3 and q3a N/A counts per system (Gold (summary) post IDs listed).

The 6 items with empty/truncated generations (finish_reason length) are
treated as missing and listed, not rerun.

Outputs (outputs/rebuttal/j4/):
  j4_system_means.csv, j4_system_metrics.csv, j4_system_rank_corr.csv,
  j4_system_rankings.csv, j4_sanity_rows.csv, j4_q3a_na.csv,
  j4_missing_items.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from common import (JC, REPO_ROOT, fraction_to_value, load_judge_raw,
                    out_dir)
from j4_metrics import NON_ORACLE_7, REAL_SYSTEMS, sanity_check, system_metrics
from scipy.stats import kendalltau, spearmanr

OUT = out_dir("j4")
os.chdir(REPO_ROOT)

N_BOOT, SEED = 1000, 0

# ── judge ratings ────────────────────────────────────────────────────────────
raw = load_judge_raw("outputs/j4_allsys/llm_judge.csv")
raw = raw.drop_duplicates(subset=["system", "post_id"], keep="first")
assert len(raw) == 3582, len(raw)

# coerced numeric frame (q3b/q3d via fraction parsing; q3c NOT negated here)
J = raw[["system", "post_id"]].copy()
for c in JC:
    if c in ("q3b_element_recall", "q3d_polarity_correctness"):
        J[c] = raw[c].map(fraction_to_value)
    else:
        J[c] = pd.to_numeric(raw[c], errors="coerce")

# missing items: rows where every question is NaN (truncated generations)
all_nan = J[JC].isna().all(axis=1)
missing = raw[all_nan][["system", "post_id"]].copy()
missing.to_csv(os.path.join(OUT, "j4_missing_items.csv"), index=False)
print(f"wrote j4_missing_items.csv ({len(missing)} items with truncated output)")

# q3a N/A counts per system (rubric-sanctioned N/A) + Gold (summary) post IDs
q3a_na = J.groupby("system")["q3a_dominant_self_state"].apply(lambda s: int(s.isna().sum()))
q3a_n = J.groupby("system")["q3a_dominant_self_state"].apply(lambda s: int(s.notna().sum()))
na_rows = pd.DataFrame({"system": q3a_na.index, "q3a_NA": q3a_na.values,
                        "q3a_answered": q3a_n.values})
gold_na_ids = J[(J["system"] == "Gold (summary)")
                & J["q3a_dominant_self_state"].isna()]["post_id"].tolist()
na_rows["q3a_NA_gold_ids"] = ""
gold_row = na_rows.index[na_rows["system"] == "Gold (summary)"][0]
na_rows.loc[gold_row, "q3a_NA_gold_ids"] = " ".join(gold_na_ids)
na_rows.to_csv(os.path.join(OUT, "j4_q3a_na.csv"), index=False)
print("wrote j4_q3a_na.csv")
print(na_rows.to_string(index=False))

# ── per-system means with bootstrap CIs ──────────────────────────────────────
rng = np.random.default_rng(SEED)
rows = []
for system, g in J.groupby("system"):
    for c in JC:
        vals = g[c].dropna().to_numpy()
        boots = [np.mean(vals[rng.integers(0, len(vals), len(vals))])
                 for _ in range(N_BOOT)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"system": system, "question": c, "n": len(vals),
                     "mean": round(float(vals.mean()), 6),
                     "ci_lo": round(lo, 6), "ci_hi": round(hi, 6)})
means = pd.DataFrame(rows)
means.to_csv(os.path.join(OUT, "j4_system_means.csv"), index=False)
print("wrote j4_system_means.csv")

# ── system-level metrics ─────────────────────────────────────────────────────
metrics = system_metrics()
sanity_check(metrics)
agg = metrics.groupby("system").agg(
    cs=("cs_gold", "mean"), ct=("ct_gold", "mean"), ea=("ea_evidence", "mean"),
    fid_p=("fid_precision", "mean"), fid_r=("fid_recall", "mean"),
    fid_f1=("fid_f1", "mean"))
agg.to_csv(os.path.join(OUT, "j4_system_metrics.csv"))
print("wrote j4_system_metrics.csv")
print(agg.round(4).to_string())

# ── correlations of system means ─────────────────────────────────────────────
qcols = {"q1_overall_quality": "q1", "q3_coverage": "q3",
         "q3b_element_recall": "q3b", "q3c_unsupported_elements": "q3c_negated"}
# Table-13/14 orientation: q3c negated (lower-is-better) for correlations
Jq = J.copy()
Jq["q3c_unsupported_elements"] = -Jq["q3c_unsupported_elements"]
qmeans = Jq.groupby("system")[[c for c in JC]].mean()

SETS = {"real_systems": REAL_SYSTEMS, "st_7": NON_ORACLE_7,
        "all_18": sorted(SOURCES_KEYS := list(agg.index))}
METRICS = ["cs", "ct", "ea", "fid_p", "fid_r", "fid_f1"]
corr_rows = []
for set_name, systems in SETS.items():
    sub = agg.loc[[s for s in systems if s in agg.index]]
    qsub = qmeans.loc[sub.index]
    for qc, qshort in qcols.items():
        for m in METRICS:
            pair = pd.DataFrame({"q": qsub[qc], "m": sub[m]}).dropna()
            if len(pair) >= 3 and pair["q"].nunique() > 1 and pair["m"].nunique() > 1:
                rho, p = spearmanr(pair["q"], pair["m"])
                note = ""
            else:
                rho, p = float("nan"), float("nan")
                note = "metric undefined for this system set (constant baselines have no evidence metrics)"
            corr_rows.append({"set": set_name, "n_systems": len(pair),
                              "question": qshort, "metric": m,
                              "spearman_rho": round(rho, 6) if rho == rho else rho,
                              "p_value": p, "note": note})
corr = pd.DataFrame(corr_rows)
corr.to_csv(os.path.join(OUT, "j4_system_rank_corr.csv"), index=False)
print("wrote j4_system_rank_corr.csv")

# ── rankings by judge q1 vs CS vs fidelity F1 (Kendall tau) ──────────────────
rank_rows = []
for set_name, systems in SETS.items():
    sub = agg.loc[[s for s in systems if s in agg.index]]
    q1 = qmeans.loc[sub.index, "q1_overall_quality"]
    for metric_name, series in [("judge_q1", q1), ("cs", sub["cs"]),
                                ("fid_f1", sub["fid_f1"])]:
        rank_rows.append({"set": set_name,
                          "metric": metric_name,
                          **{s: rank for s, rank in
                             zip(sub.index, series.rank(ascending=False,
                                                        method="min").astype(int))}})
ranks_wide = pd.DataFrame(rank_rows)
ranks_wide.to_csv(os.path.join(OUT, "j4_system_rankings.csv"), index=False)
tau_rows = []
for set_name, systems in SETS.items():
    sub = agg.loc[[s for s in systems if s in agg.index]]
    q1 = qmeans.loc[sub.index, "q1_overall_quality"]
    tau_cs, p_cs = kendalltau(q1, sub["cs"])
    tau_f1, p_f1 = kendalltau(q1, sub["fid_f1"])
    tau_csf1, _ = kendalltau(sub["cs"], sub["fid_f1"])
    tau_rows.append({"set": set_name, "n_systems": len(sub),
                     "tau_judgeq1_vs_cs": round(tau_cs, 6),
                     "p_judgeq1_vs_cs": p_cs,
                     "tau_judgeq1_vs_fidf1": round(tau_f1, 6),
                     "p_judgeq1_vs_fidf1": p_f1,
                     "tau_cs_vs_fidf1": round(tau_csf1, 6)})
tau_df = pd.DataFrame(tau_rows)
tau_df.to_csv(os.path.join(OUT, "j4_system_rankings_tau.csv"), index=False)
print("wrote j4_system_rankings.csv + j4_system_rankings_tau.csv")
print(tau_df.round(4).to_string(index=False))

# ── B4 sanity rows ───────────────────────────────────────────────────────────
SANITY = ["Gold (summary)", "Constant-B", "Constant-C", "Constant-U1",
          "Constant-U2", "Constant-U3"]
sanity = means[means["system"].isin(SANITY)]
sanity.to_csv(os.path.join(OUT, "j4_sanity_rows.csv"), index=False)
print("wrote j4_sanity_rows.csv")
print(sanity.pivot_table(index="system", columns="question", values="mean")
      .round(3).to_string())
print("\nJ4 system-level DONE")
