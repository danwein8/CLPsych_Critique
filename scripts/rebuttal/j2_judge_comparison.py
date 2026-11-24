"""J2 - 120b vs humans vs 20b (REBUTTAL_AGENT_PLAN.md, R1-3 / R3-5).

Per question q1-q3d:
  - judge-human agreement (ICC(2,1) + Spearman vs the 3-rater mean) for the
    120b judge on all available items, and for 20b and 120b on the common item
    set (items where human + both judges have that question);
  - paired bootstrap CI (1000 resamples, seed 0, 95% percentile) for the
    difference (120b - 20b) in judge-human Spearman on the common items;
  - judge-judge agreement 20b vs 120b (Spearman + exact match), with n;
  - q3a N/A counts per judge and per system.

q3c is oriented lower-is-better (negated on human and both judges), exactly as
in Table 14 / eval/judge_agreement.py.

Outputs (outputs/rebuttal/j2/):
  j2_agreement.csv, j2_bootstrap.csv, j2_judge_judge.csv, j2_q3a_na.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from common import (JC, JUDGE_120B, JUDGE_20B_PAPER, REPO_ROOT,
                    fraction_to_value, human_consensus, judge_consensus,
                    load_judge_raw, out_dir)
from judge_agreement import icc_full  # noqa: E402
from scipy.stats import spearmanr

OUT = out_dir("j2")
os.chdir(REPO_ROOT)

N_BOOT, SEED = 1000, 0

hcons = human_consensus()
j20 = judge_consensus(JUDGE_20B_PAPER)
j120 = judge_consensus(JUDGE_120B)

raw20 = load_judge_raw(JUDGE_20B_PAPER).set_index(["system", "post_id"])
raw120 = load_judge_raw(JUDGE_120B).set_index(["system", "post_id"])

# ── agreement ────────────────────────────────────────────────────────────────
rows = []
common_sets = {}
for c in JC:
    # (a) 120b on all available items
    pair = pd.DataFrame({"h": hcons[c], "j120": j120[c]}).dropna()
    if len(pair) >= 3 and pair["h"].nunique() > 1 and pair["j120"].nunique() > 1:
        icc = icc_full(pair[["h", "j120"]].to_numpy())
        rho, p = spearmanr(pair["h"], pair["j120"])
        rows.append({
            "question": c, "judge": "120b", "item_set": "all_available", "n": len(pair),
            "human_mean": pair["h"].mean(), "judge_mean": pair["j120"].mean(),
            "mean_abs_diff": (pair["h"] - pair["j120"]).abs().mean(),
            "icc2_1": icc["ICC2_1"], "icc2_1_lo": icc["ICC2_1_lo"], "icc2_1_hi": icc["ICC2_1_hi"],
            "spearman_rho": rho, "spearman_p": p,
        })
    else:
        rows.append({"question": c, "judge": "120b", "item_set": "all_available",
                     "n": len(pair), "human_mean": pair["h"].mean() if len(pair) else float("nan"),
                     "judge_mean": pair["j120"].mean() if len(pair) else float("nan"),
                     "mean_abs_diff": float("nan"), "icc2_1": float("nan"),
                     "icc2_1_lo": float("nan"), "icc2_1_hi": float("nan"),
                     "spearman_rho": float("nan"), "spearman_p": float("nan")})
    # (b) common item set: human + 20b + 120b all present for this question
    trip = pd.DataFrame({"h": hcons[c], "j20": j20[c], "j120": j120[c]}).dropna()
    common_sets[c] = trip
    for who, col in [("20b", "j20"), ("120b", "j120")]:
        if len(trip) >= 3 and trip["h"].nunique() > 1 and trip[col].nunique() > 1:
            icc = icc_full(trip[["h", col]].to_numpy())
            rho, p = spearmanr(trip["h"], trip[col])
            rows.append({
                "question": c, "judge": who, "item_set": "common", "n": len(trip),
                "human_mean": trip["h"].mean(), "judge_mean": trip[col].mean(),
                "mean_abs_diff": (trip["h"] - trip[col]).abs().mean(),
                "icc2_1": icc["ICC2_1"], "icc2_1_lo": icc["ICC2_1_lo"], "icc2_1_hi": icc["ICC2_1_hi"],
                "spearman_rho": rho, "spearman_p": p,
            })
        else:
            rows.append({"question": c, "judge": who, "item_set": "common",
                         "n": len(trip), "human_mean": float("nan"),
                         "judge_mean": float("nan"), "mean_abs_diff": float("nan"),
                         "icc2_1": float("nan"), "icc2_1_lo": float("nan"),
                         "icc2_1_hi": float("nan"), "spearman_rho": float("nan"),
                         "spearman_p": float("nan")})

agree = pd.DataFrame(rows)
agree["orientation"] = "q3c negated (lower-is-better), as Table 14"
agree.to_csv(os.path.join(OUT, "j2_agreement.csv"), index=False)
print("wrote j2_agreement.csv")
print(agree[["question", "judge", "item_set", "n", "icc2_1", "spearman_rho"]]
      .round(4).to_string(index=False))

# ── bootstrap of the (120b - 20b) judge-human Spearman difference ────────────
rng = np.random.default_rng(SEED)
brows = []
for c in JC:
    trip = common_sets[c]
    n = len(trip)
    if n < 3:
        brows.append({"question": c, "n_common": n, "rho_120b": float("nan"),
                      "rho_20b": float("nan"), "diff": float("nan"),
                      "boot_mean": float("nan"), "ci_lo": float("nan"),
                      "ci_hi": float("nan"), "n_boot_valid": 0,
                      "n_boot_nan": N_BOOT, "seed": SEED})
        continue
    h = trip["h"].to_numpy()
    a = trip["j120"].to_numpy()
    b = trip["j20"].to_numpy()
    rho_a, _ = spearmanr(h, a)
    rho_b, _ = spearmanr(h, b)
    diffs, n_nan = [], 0
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        try:
            ra, _ = spearmanr(h[idx], a[idx])
            rb, _ = spearmanr(h[idx], b[idx])
        except ValueError:
            n_nan += 1
            continue
        if np.isnan(ra) or np.isnan(rb):
            n_nan += 1
            continue
        diffs.append(ra - rb)
    if diffs:
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        brows.append({"question": c, "n_common": n, "rho_120b": rho_a,
                      "rho_20b": rho_b, "diff": rho_a - rho_b,
                      "boot_mean": float(np.mean(diffs)), "ci_lo": float(lo),
                      "ci_hi": float(hi), "n_boot_valid": len(diffs),
                      "n_boot_nan": n_nan, "seed": SEED})
    else:
        brows.append({"question": c, "n_common": n, "rho_120b": rho_a,
                      "rho_20b": rho_b, "diff": rho_a - rho_b,
                      "boot_mean": float("nan"), "ci_lo": float("nan"),
                      "ci_hi": float("nan"), "n_boot_valid": 0,
                      "n_boot_nan": n_nan, "seed": SEED})
boot = pd.DataFrame(brows)
boot.to_csv(os.path.join(OUT, "j2_bootstrap.csv"), index=False)
print("\nwrote j2_bootstrap.csv")
print(boot[["question", "n_common", "rho_120b", "rho_20b", "diff", "ci_lo", "ci_hi",
            "n_boot_valid", "n_boot_nan"]].round(4).to_string(index=False))

# ── judge-judge agreement ────────────────────────────────────────────────────
jrows = []
for c in JC:
    both = pd.DataFrame({"j20": j20[c], "j120": j120[c]}).dropna()
    n_missing = {"20b": int(j20[c].isna().sum()), "120b": int(j120[c].isna().sum())}
    if len(both) >= 3 and both["j20"].nunique() > 1 and both["j120"].nunique() > 1:
        rho, p = spearmanr(both["j20"], both["j120"])
    else:
        rho, p = float("nan"), float("nan")
    # exact match: raw strings for q3b/q3d, numerics otherwise
    if c in ("q3b_element_recall", "q3d_polarity_correctness"):
        s20 = raw20[c].astype(str).str.strip()
        s120 = raw120[c].astype(str).str.strip()
        exact = int((s20 == s120)[both.index].sum())
    else:
        v20 = j20[c]
        v120 = j120[c]
        exact = int((v20 == v120)[both.index].sum())
    jrows.append({"question": c, "n_both_present": len(both),
                  "n_20b_missing": n_missing["20b"],
                  "n_120b_missing": n_missing["120b"],
                  "spearman_rho": rho, "spearman_p": p,
                  "exact_match_n": exact,
                  "exact_match_rate": exact / len(both) if len(both) else float("nan")})
jj = pd.DataFrame(jrows)
jj.to_csv(os.path.join(OUT, "j2_judge_judge.csv"), index=False)
print("\nwrote j2_judge_judge.csv")
print(jj.round(4).to_string(index=False))

# ── q3a N/A counts per judge and per system ──────────────────────────────────
qrows = []
for who, frame in [("human", hcons), ("judge_20b", j20), ("judge_120b", j120)]:
    rec = {"rater": who}
    for s in ["BLUE", "EAIonFlux", "Official_baseline", "Ours"]:
        sub = frame.xs(s, level="system") if s in frame.index.get_level_values("system") else pd.DataFrame()
        rec[s] = int(sub["q3a_dominant_self_state"].isna().sum()) if len(sub) else -1
    rec["total"] = int(frame["q3a_dominant_self_state"].isna().sum())
    qrows.append(rec)
qna = pd.DataFrame(qrows)
qna.to_csv(os.path.join(OUT, "j2_q3a_na.csv"), index=False)
print("\nwrote j2_q3a_na.csv")
print(qna.to_string(index=False))
print("\nJ2 DONE")
