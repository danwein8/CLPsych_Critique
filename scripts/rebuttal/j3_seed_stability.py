"""J3 - seed stability of the 120b judge (REBUTTAL_AGENT_PLAN.md J3).

Per question q1-q3d:
  - agreement across seeds 0/1/2 over the 120 human-eval items:
    ICC(2,1), exact 3-way match, and Fleiss kappa / Gwet's AC1 (categorical
    treatment of the observed values);
  - judge-human agreement per seed (ICC(2,1) + Spearman vs the 3-rater mean)
    with the min-max range across seeds.

Bonus replicate: the J4 run (TP=4, seed 0, all 199 posts) shares items with
the seed-0 human_eval run (TP=2) for ST-top1/ST-top2 (8B)/ST-Baseline on the
30 human-eval posts (90 items); report agreement J4 vs seed 0 on those items.

Outputs (outputs/rebuttal/j3/):
  j3_seed_stability.csv, j3_j4_replicate.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from common import (JC, REPO_ROOT, human_consensus, judge_consensus,
                    out_dir, gwet_ac1)
from judge_agreement import icc_full
from scipy.stats import spearmanr

OUT = out_dir("j3")
os.chdir(REPO_ROOT)

SEED_RUNS = {
    0: "outputs/llm_judge_gptoss120b_20261123-185231/llm_judge.csv",
    1: "outputs/llm_judge_gptoss120b_20261124-191456/llm_judge.csv",
    2: "outputs/llm_judge_gptoss120b_20261124-192048/llm_judge.csv",
}
J4_RUN = "outputs/j4_allsys/llm_judge.csv"

frames = {s: judge_consensus(p) for s, p in SEED_RUNS.items()}
hcons = human_consensus()

# ── Fleiss kappa (nominal, fixed 3 raters, complete items) ───────────────────


def fleiss_kappa(items):
    """items: list of 3-value lists (one per rater). Complete items only."""
    items = [it for it in items if len(it) == 3]
    if not items:
        return float("nan")
    cats = sorted({v for it in items for v in it})
    n = len(items)
    p_bar = np.mean([sum(it.count(c) * (it.count(c) - 1) for c in set(it)) /
                     (len(it) * (len(it) - 1)) for it in items])
    counts = {c: sum(it.count(c) for it in items) for c in cats}
    tot = sum(counts.values())
    p_e = sum((c / tot) ** 2 for c in counts.values())
    if p_e == 1.0:
        return float("nan")
    return (p_bar - p_e) / (1 - p_e)


rows = []
for c in JC:
    seed_cols = {s: frames[s][c] for s in SEED_RUNS}
    wide = pd.DataFrame(seed_cols)
    complete = wide.dropna()
    # ICC(2,1) across the three seeds as three raters
    if len(complete) >= 3 and (complete.nunique() > 1).all():
        icc = icc_full(complete.to_numpy())
        icc_val = icc["ICC2_1"]
    else:
        icc_val = float("nan")
    vals = complete.to_numpy()
    exact = int((vals[:, 0] == vals[:, 1]).sum())
    exact3 = int(((vals[:, 0] == vals[:, 1]) & (vals[:, 1] == vals[:, 2])).sum())
    fl = fleiss_kappa(complete.to_numpy().tolist())
    ac1, pa, pe, n_items = gwet_ac1(complete.to_numpy().tolist())
    # judge-human per seed
    per_seed = {}
    for s in SEED_RUNS:
        pair = pd.DataFrame({"h": hcons[c], "j": frames[s][c]}).dropna()
        if len(pair) >= 3 and pair["h"].nunique() > 1 and pair["j"].nunique() > 1:
            icc_s = icc_full(pair.to_numpy())["ICC2_1"]
            rho_s, p_s = spearmanr(pair["h"], pair["j"])
        else:
            icc_s, rho_s, p_s = float("nan"), float("nan"), float("nan")
        per_seed[s] = (icc_s, rho_s, p_s, len(pair))
    rhos = [v[1] for v in per_seed.values() if v[1] == v[1]]
    iccs = [v[0] for v in per_seed.values() if v[0] == v[0]]
    rows.append({
        "question": c, "n_complete_3seeds": len(complete),
        "icc2_1_across_seeds": round(icc_val, 6) if icc_val == icc_val else icc_val,
        "exact_match_seed0_seed1": exact,
        "exact_match_all3": exact3,
        "fleiss_kappa": round(fl, 6) if fl == fl else fl,
        "gwet_ac1": round(ac1, 6) if ac1 == ac1 else ac1,
        "seed0_jh_icc": round(per_seed[0][0], 6),
        "seed0_jh_rho": round(per_seed[0][1], 6), "seed0_jh_p": per_seed[0][2],
        "seed1_jh_icc": round(per_seed[1][0], 6),
        "seed1_jh_rho": round(per_seed[1][1], 6), "seed1_jh_p": per_seed[1][2],
        "seed2_jh_icc": round(per_seed[2][0], 6),
        "seed2_jh_rho": round(per_seed[2][1], 6), "seed2_jh_p": per_seed[2][2],
        "jh_rho_min": round(min(rhos), 6) if rhos else float("nan"),
        "jh_rho_max": round(max(rhos), 6) if rhos else float("nan"),
        "jh_icc_min": round(min(iccs), 6) if iccs else float("nan"),
        "jh_icc_max": round(max(iccs), 6) if iccs else float("nan"),
        "n_jh_pairs": per_seed[0][3],
    })
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "j3_seed_stability.csv"), index=False)
print("wrote j3_seed_stability.csv")
print(out[["question", "n_complete_3seeds", "icc2_1_across_seeds",
           "exact_match_all3", "fleiss_kappa", "gwet_ac1",
           "jh_rho_min", "jh_rho_max"]].round(4).to_string(index=False))

# ── J4 replicate check (TP=4 vs TP=2 on the shared 90 items) ────────────────
j4 = judge_consensus(J4_RUN)
J4_TO_HUMAN = {"ST-top1 (BLUE)": "BLUE", "ST-top2 (8B)": "EAIonFlux",
               "ST-Baseline": "Official_baseline"}
rep_rows = []
for c in JC:
    s0 = frames[0][c]
    j4sub = []
    for j4_name, human_name in J4_TO_HUMAN.items():
        sub = j4.xs(j4_name, level="system")[c]
        sub.index = pd.MultiIndex.from_product([[human_name], sub.index])
        j4sub.append(sub)
    j4s = pd.concat(j4sub)
    both = pd.DataFrame({"seed0": s0, "j4": j4s}).dropna()
    if len(both) >= 3 and both["seed0"].nunique() > 1 and both["j4"].nunique() > 1:
        icc = icc_full(both.to_numpy())
        rho, p = spearmanr(both["seed0"], both["j4"])
        exact = int((both["seed0"] == both["j4"]).sum())
    else:
        icc, rho, p, exact = {"ICC2_1": float("nan")}, float("nan"), float("nan"), -1
    rep_rows.append({"question": c, "n": len(both), "icc2_1": icc["ICC2_1"],
                     "spearman_rho": rho, "spearman_p": p,
                     "exact_match_n": exact,
                     "exact_match_rate": exact / len(both) if len(both) else float("nan"),
                     "note": "J4 seed-0 run used tensor_parallel_size=4 vs 2 "
                             "for the 120-prompt seed-0 run"})
rep = pd.DataFrame(rep_rows)
rep.to_csv(os.path.join(OUT, "j3_j4_replicate.csv"), index=False)
print("\nwrote j3_j4_replicate.csv")
print(rep.round(4).to_string(index=False))
print("\nJ3 DONE")
