"""F3 - threshold sensitivity sweep (REBUTTAL_AGENT_PLAN.md F3, W9/R3-1).

Uses the per-post NLI probability dumps (f3_dump_probs.py) to recompute
ABCD-fidelity at tau_recall, tau_precision in {0.3, 0.4, 0.5, 0.6, 0.7}
(vary one at a time, the other fixed at 0.5).

Per setting:
  - mean R/P/F1 per system (f3_threshold_sweep.csv, long format);
  - Kendall tau of the system ranking vs the tau=0.5/0.5 ranking
    (f3_setting_summary.csv), the rank of each constant and Empty,
    whether the human-evaluated ordering holds
    (Ours Rand/St old > ST-top2 (8B) > ST-Baseline > ST-top1, all on the
    files the humans rated), and the instance-level Spearman of F1 vs
    human q1 over the 120 rated items.

Wording variants: Appendix B variants 1-3 do NOT exist in the code - the
hypothesis sweep has a single wording set (documented in
f3_wording_variants.csv).

Outputs (outputs/rebuttal/f3/):
  f3_threshold_sweep.csv, f3_setting_summary.csv, f3_wording_variants.csv
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, human_consensus, out_dir
from scipy.stats import kendalltau, spearmanr

OUT = out_dir("f3")
os.chdir(REPO_ROOT)

TAUS = [0.3, 0.4, 0.5, 0.6, 0.7]
TABLE3 = ["constant_timeline", "BLUE", "constant", "eaionflux_8b", "aquarius",
          "BASELINE", "ism", "gold-summary", "uottawa_s2", "bulusi",
          "random_structural", "gold_structural", "gold_rand-retr", "empty"]
CONSTANTS = ["constant", "constant_timeline", "constant-u1", "constant-u2",
             "constant-u3", "empty"]
ORDERING = ["Ours_old", "eaionflux_8b", "BASELINE", "BLUE"]
INSTANCE_SYSTEMS = {"BLUE": "BLUE", "eaionflux_8b": "EAIonFlux",
                    "BASELINE": "Official_baseline", "Ours_old": "Ours"}

dumps = {}
for f in os.listdir(os.path.join(OUT, "probs")):
    with open(os.path.join(OUT, "probs", f), encoding="utf-8") as fh:
        d = json.load(fh)
    dumps[d["system"]] = d["posts"]


def per_post_f1(posts, tau_r, tau_p):
    """(post_id, recall, precision, f1) using the paper's conventions."""
    out = []
    for p in posts:
        n_gold = p["n_gold_spans"]
        if n_gold == 0:
            continue
        covered = sum(1 for pr in p["span_probs"] if pr >= tau_r)
        recall = covered / n_gold
        asserted = [i for i, pr in enumerate(p["hyp_probs"]) if pr >= tau_p]
        gold = set(p["gold_slot_idx"])
        if not asserted:
            precision = 1.0
        else:
            precision = len(set(asserted) & gold) / len(asserted)
        f1 = 0.0 if recall == 0 else (2 * recall * precision / (recall + precision)
                                      if recall + precision > 0 else 0.0)
        out.append((p["post_id"], recall, precision, f1))
    return out


settings = [("0.5", 0.5, 0.5)]
for t in TAUS:
    if t == 0.5:
        continue
    settings.append((f"tau_recall={t}", t, 0.5))
    settings.append((f"tau_precision={t}", 0.5, t))

rows, summary_rows = [], []
base_rank = None
hcons = human_consensus()
q1 = "q1_overall_quality"

for label, tau_r, tau_p in settings:
    stats = {}
    inst_pairs = []
    for system, posts in dumps.items():
        pp = per_post_f1(posts, tau_r, tau_p)
        df = pd.DataFrame(pp, columns=["post_id", "r", "p", "f1"])
        stats[system] = (df["r"].mean(), df["p"].mean(), df["f1"].mean(),
                         df.set_index("post_id")["f1"])
        if system in INSTANCE_SYSTEMS:
            lab = INSTANCE_SYSTEMS[system]
            for _, r in df.iterrows():
                key = (lab, str(r["post_id"]))
                if key not in hcons.index:
                    continue
                h = hcons.loc[key, q1]
                if h == h and r["f1"] == r["f1"]:
                    inst_pairs.append((h, r["f1"]))
    table3 = {s: stats[s] for s in TABLE3}
    ranks = pd.Series({s: v[2] for s, v in table3.items()}
                      ).rank(ascending=False, method="min")
    # ranks including every constant/baseline row (U1-3 not in Table 3)
    ranks_all = pd.Series({s: stats[s][2] for s in stats}
                          ).rank(ascending=False, method="min")
    if label == "0.5":
        base_rank = ranks
    tau_vs_base, p_tau = kendalltau(ranks, base_rank)
    # instance-level Spearman F1 vs human q1
    import numpy as np
    hh = np.array([a for a, _ in inst_pairs])
    ff = np.array([b for _, b in inst_pairs])
    rho, pval = spearmanr(hh, ff)
    ordering_means = [stats[s][2] for s in ORDERING]
    summary_rows.append({
        "setting": label, "tau_recall": tau_r, "tau_precision": tau_p,
        "kendall_tau_vs_0.5_0.5": round(tau_vs_base, 6),
        "p_kendall": p_tau,
        "constant_ranks": "; ".join(f"{c}={int(ranks_all[c])}" for c in CONSTANTS if c in ranks_all.index),
        "human_ordering_holds": bool(ordering_means[0] > ordering_means[1] >
                                     ordering_means[2] > ordering_means[3]),
        "f1_ours_old": round(ordering_means[0], 6),
        "f1_8b": round(ordering_means[1], 6),
        "f1_baseline": round(ordering_means[2], 6),
        "f1_blue": round(ordering_means[3], 6),
        "instance_spearman_f1_vs_human_q1": round(rho, 6),
        "instance_spearman_p": pval, "instance_n": len(inst_pairs),
    })
    for system, (r_mean, p_mean, f1_mean, _) in stats.items():
        rows.append({"setting": label, "tau_recall": tau_r, "tau_precision": tau_p,
                     "system": system, "mean_recall": round(r_mean, 6),
                     "mean_precision": round(p_mean, 6), "mean_f1": round(f1_mean, 6)})

pd.DataFrame(rows).to_csv(os.path.join(OUT, "f3_threshold_sweep.csv"), index=False)
summ = pd.DataFrame(summary_rows)
summ.to_csv(os.path.join(OUT, "f3_setting_summary.csv"), index=False)
pd.DataFrame([{"variant": "Appendix B variants 1-3",
               "status": "NOT PRESENT in code - pipelines/abcd_fidelity.py "
                          "build_hypotheses() has a single wording set; the "
                          "module docstring references an LLM-extraction "
                          "fallback that is not implemented as switchable "
                          "wordings; no sweep possible"}]).to_csv(
    os.path.join(OUT, "f3_wording_variants.csv"), index=False)
print("wrote f3_threshold_sweep.csv, f3_setting_summary.csv, f3_wording_variants.csv")
print(summ[["setting", "kendall_tau_vs_0.5_0.5", "constant_ranks",
            "human_ordering_holds", "instance_spearman_f1_vs_human_q1"]].to_string(index=False))
print("\nF3 DONE")
