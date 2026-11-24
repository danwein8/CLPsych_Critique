"""H1 - q3d and q3c reliability (REBUTTAL_AGENT_PLAN.md, W5 / R3-5).

Human q3d (polarity correctness, X/Y -> proportion): distribution per rater
(share of 1.0), pairwise and 3-rater exact agreement, Gwet's AC1 and
Krippendorff's alpha (nominal on exact values; binary 1.0-vs-<1.0 variants
alongside), to test whether low ICC reflects a ceiling. The same statistics for
the two judges' q3d (20b, 120b).

q3c: mean signed (judge - human) difference per system and judge.

Outputs (outputs/rebuttal/h1/):
  h1_q3d.csv, h1_q3c_bias.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import (JUDGE_120B, JUDGE_20B_PAPER, REPO_ROOT, fraction_to_value,
                    gwet_ac1, human_consensus, human_consensus as _hc,
                    judge_consensus, krippendorff_alpha_nominal, load_human_raw,
                    load_judge_raw, out_dir)

OUT = out_dir("h1")
os.chdir(REPO_ROOT)

Q3D = "q3d_polarity_correctness"
Q3C = "q3c_unsupported_elements"
SYSTEMS = ["BLUE", "EAIonFlux", "Official_baseline", "Ours"]

# ── q3d distributions ────────────────────────────────────────────────────────
rows = []
hraw = load_human_raw()
for (rater, system), g in hraw.groupby(["rater", "system"]):
    vals = g[Q3D].map(fraction_to_value)
    n_rated = int(vals.notna().sum())
    n_one = int((vals == 1.0).sum())
    rows.append({"block": "distribution", "subject": f"human:{rater}", "system": system,
                 "n_rated": n_rated, "n_equal_1": n_one,
                 "share_1": round(n_one / n_rated, 4) if n_rated else float("nan"),
                 "n_na": int(vals.isna().sum()), "n_0of0": 0})
for rater, g in hraw.groupby("rater"):
    vals = g[Q3D].map(fraction_to_value)
    n_rated = int(vals.notna().sum())
    n_one = int((vals == 1.0).sum())
    rows.append({"block": "distribution", "subject": f"human:{rater}", "system": "ALL",
                 "n_rated": n_rated, "n_equal_1": n_one,
                 "share_1": round(n_one / n_rated, 4) if n_rated else float("nan"),
                 "n_na": int(vals.isna().sum()), "n_0of0": 0})

for who, path in [("judge_20b", JUDGE_20B_PAPER), ("judge_120b", JUDGE_120B)]:
    jraw = load_judge_raw(path)
    for system in SYSTEMS + ["ALL"]:
        g = jraw[jraw["system"] == system] if system != "ALL" else jraw
        raw = g[Q3D]
        n_0of0 = int((raw.astype(str).str.strip() == "0/0").sum())
        vals = raw.map(fraction_to_value)
        n_rated = int(vals.notna().sum())
        n_one = int((vals == 1.0).sum())
        rows.append({"block": "distribution", "subject": who, "system": system,
                     "n_rated": n_rated,
                     "n_equal_1": n_one,
                     "share_1": round(n_one / n_rated, 4) if n_rated else float("nan"),
                     "n_na": int(vals.isna().sum()) - n_0of0, "n_0of0": n_0of0})

# ── q3d agreement statistics ─────────────────────────────────────────────────
def agree_stats(items, cols, label):
    """items: DataFrame indexed by (system,post_id); cols = list of rater cols."""
    sub = items[cols].dropna()
    n = len(sub)
    rec = {"block": "agreement", "subject": label, "system": "ALL",
           "n_items": n, "n_raters": len(cols)}
    if n >= 2:
        rec["exact_agreement_rate"] = round(float((sub.nunique(axis=1) == 1).mean()), 4)
        ratings = sub[cols].values.tolist()
        ac1, pa, pe, n_used = gwet_ac1(ratings)
        alpha, n_pairs = krippendorff_alpha_nominal(ratings)
        rec.update({"gwet_ac1": round(ac1, 4) if ac1 == ac1 else float("nan"),
                    "ac1_pa": round(pa, 4), "ac1_pe": round(pe, 4) if pe == pe else float("nan"),
                    "krippendorff_alpha": round(alpha, 4) if alpha == alpha else float("nan")})
        bin_sub = sub.map(lambda v: "1.0" if v == 1.0 else "<1.0")
        rec["exact_agreement_rate_binary"] = round(float((bin_sub.nunique(axis=1) == 1).mean()), 4)
        bac1, bpa, bpe, _ = gwet_ac1(bin_sub.values.tolist())
        balpha, _ = krippendorff_alpha_nominal(bin_sub.values.tolist())
        rec.update({"gwet_ac1_binary": round(bac1, 4) if bac1 == bac1 else float("nan"),
                    "krippendorff_alpha_binary": round(balpha, 4) if balpha == balpha else float("nan")})
    else:
        rec.update({"exact_agreement_rate": float("nan"), "gwet_ac1": float("nan"),
                    "ac1_pa": float("nan"), "ac1_pe": float("nan"),
                    "krippendorff_alpha": float("nan"),
                    "exact_agreement_rate_binary": float("nan"),
                    "gwet_ac1_binary": float("nan"),
                    "krippendorff_alpha_binary": float("nan")})
    return rec


# wide human q3d: raters as columns
hw = hraw.reset_index().pivot_table(index=["system", "post_id"], columns="rater",
                                    values=Q3D, aggfunc="first")
hw = hw.map(fraction_to_value)
for a, b in [("alex", "sophie"), ("alex", "Nasrin"), ("sophie", "Nasrin")]:
    rows.append(agree_stats(hw, [a, b], f"human:{a}_vs_{b}"))
rows.append(agree_stats(hw, ["alex", "sophie", "Nasrin"], "human:all_3_raters"))

# judges as two raters
jw = pd.DataFrame({
    "judge_20b": judge_consensus(JUDGE_20B_PAPER)[Q3D],
    "judge_120b": judge_consensus(JUDGE_120B)[Q3D],
})
rows.append(agree_stats(jw, ["judge_20b", "judge_120b"], "judge:20b_vs_120b"))
# judge vs human consensus (extra, for the ICC-ceiling discussion)
jwh = pd.DataFrame({
    "human": human_consensus()[Q3D],
    "judge_20b": judge_consensus(JUDGE_20B_PAPER)[Q3D],
    "judge_120b": judge_consensus(JUDGE_120B)[Q3D],
})
rows.append(agree_stats(jwh[["human", "judge_20b"]], ["human", "judge_20b"],
                        "human_vs_judge_20b"))
rows.append(agree_stats(jwh[["human", "judge_120b"]], ["human", "judge_120b"],
                        "human_vs_judge_120b"))

q3d = pd.DataFrame(rows)
q3d.to_csv(os.path.join(OUT, "h1_q3d.csv"), index=False)
print("wrote h1_q3d.csv")
print(q3d.to_string(index=False))

# ── q3c bias: mean signed judge - human difference per system ────────────────
hcons = human_consensus()  # q3c negated (lower-is-better orientation)
j20c = judge_consensus(JUDGE_20B_PAPER)[Q3C]
j120c = judge_consensus(JUDGE_120B)[Q3C]
crows = []
for system in SYSTEMS:
    for who, jc in [("judge_20b", j20c), ("judge_120b", j120c)]:
        pair = pd.DataFrame({"h": hcons.xs(system, level="system")[Q3C],
                             "j": jc.xs(system, level="system")}).dropna()
        # both sides are negated counts; sign-flip back for reporting
        diff = -(pair["j"] - pair["h"])  # positive = judge asserts MORE unsupported
        crows.append({"system": system, "judge": who, "n": len(pair),
                      "mean_human_q3c": round(float(-pair["h"].mean()), 4),
                      "mean_judge_q3c": round(float(-pair["j"].mean()), 4),
                      "mean_signed_diff_judge_minus_human": round(float(diff.mean()), 4),
                      "mean_abs_diff": round(float(diff.abs().mean()), 4)})
pd.DataFrame(crows).to_csv(os.path.join(OUT, "h1_q3c_bias.csv"), index=False)
print("\nwrote h1_q3c_bias.csv")
print(pd.DataFrame(crows).to_string(index=False))
print("\nH1 DONE")
