"""R1-1 - matched-input analysis from the existing J4 outputs (no new runs).

Matched-input set: the systems that receive the gold Task A annotations
(evidence spans + ABCD keys + polarity): ST-top2 (70B), ST-top2 (8B),
ST-top3, ST-top4, ST-top5, Ours Gold/St, Ours Gold/Rd, Ours Gold (ZS).
Ours Rand/St is excluded (random ABCD keys); ST-top6 and the post-only
systems below are excluded; ST-top1 (BLUE) / ST-Baseline are original team
submissions (input spec not documented in this repo).

- Spearman of the judge q1 / q3 system means vs fidelity F1 and vs CS across
  the matched set (n, rho, p).
- Judge q1, CS and fidelity F1 listed for the post-only systems
  (ST-Baseline, ST-top1, ST-top6); no correlation (n=3).
- 2026 Task 3.1 average-rank counts for the off-topic constants (how many of
  the 13 real systems each U ranks above), persisted from the F4 task31 runs.

Outputs (outputs/rebuttal/r11/):
  r11_set_definition.csv, r11_matched_input_correlations.csv,
  r11_post_only_systems.csv, r11_offtopic_rank_counts.csv
"""

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, out_dir
from scipy.stats import spearmanr

OUT = out_dir("r11")
os.chdir(REPO_ROOT)

MATCHED = ["ST-top2 (70B)", "ST-top2 (8B)", "ST-top3 (Aquarius)",
           "ST-top4 (BULUSI)", "ST-top5 (ISM)", "Ours Gold/St",
           "Ours Gold/Rd", "Ours Gold (ZS)"]
POST_ONLY = ["ST-Baseline", "ST-top1 (BLUE)", "ST-top6 (uOttawa)"]

# ── set definition (from phase0_inputs.csv + user confirmation 2026-11-24) ───
INPUT_SPEC = {
    "ST-top2 (70B)": "gold spans + gold ABCD keys/polarity + gold well-being + 5 demos",
    "ST-top2 (8B)": "gold spans + gold ABCD keys/polarity + gold well-being + 5 demos",
    "ST-top3 (Aquarius)": "gold spans + gold ABCD keys/polarity + 1 demo",
    "ST-top4 (BULUSI)": "gold spans + gold ABCD keys/polarity + 5 demos",
    "ST-top5 (ISM)": "gold spans + gold ABCD keys/polarity + gold well-being",
    "Ours Gold/St": "gold spans + gold ABCD keys/polarity + gold well-being + 1 demo",
    "Ours Gold/Rd": "gold spans + gold ABCD keys/polarity + gold well-being + 1 demo",
    "Ours Gold (ZS)": "gold spans + gold ABCD keys/polarity + gold well-being (zero-shot)",
    "Ours Rand/St": "gold spans + RANDOM ABCD keys + gold polarity + gold well-being + 1 demo",
    "ST-Baseline": "original team submission; input spec not documented in this repo",
    "ST-top1 (BLUE)": "original team submission; input spec not documented in this repo",
    "ST-top6 (uOttawa)": "post text only (no evidence input)",
}
rows = []
for s, spec in INPUT_SPEC.items():
    if s in MATCHED:
        group = "matched_gold_task_a"
    elif s == "Ours Rand/St":
        group = "random_keys"
    elif s in POST_ONLY:
        group = "post_only" if s == "ST-top6 (uOttawa)" else "team_submission"
    else:
        group = "team_submission"
    rows.append({"system": s, "group": group, "task_a_input": spec})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "r11_set_definition.csv"),
                          index=False)
print("wrote r11_set_definition.csv")

# ── correlations over the matched set ────────────────────────────────────────
means = pd.read_csv("outputs/rebuttal/j4/j4_system_means.csv")
metrics = pd.read_csv("outputs/rebuttal/j4/j4_system_metrics.csv").set_index("system")

corr_rows = []
for q_col, q_short in [("q1_overall_quality", "q1"), ("q3_coverage", "q3")]:
    q = (means[means["question"] == q_col].set_index("system")["mean"])
    for metric in ["fid_f1", "cs"]:
        pair = pd.DataFrame({"q": q.reindex(MATCHED),
                             "m": metrics.loc[MATCHED, metric]}).dropna()
        rho, p = spearmanr(pair["q"], pair["m"])
        corr_rows.append({
            "set": "matched_gold_task_a", "question": q_short,
            "metric": metric, "n_systems": len(pair),
            "spearman_rho": round(rho, 6), "p_value": p,
            "systems": "; ".join(MATCHED)})
corr = pd.DataFrame(corr_rows)
corr.to_csv(os.path.join(OUT, "r11_matched_input_correlations.csv"), index=False)
print("wrote r11_matched_input_correlations.csv")
print(corr[["question", "metric", "n_systems", "spearman_rho", "p_value"]]
      .round(4).to_string(index=False))

# ── post-only systems (no correlation, n=3) ─────────────────────────────────
q1 = means[means["question"] == "q1_overall_quality"].set_index("system")["mean"]
po = []
for s in POST_ONLY:
    po.append({"system": s, "judge_q1_mean": round(float(q1[s]), 6),
               "cs": round(float(metrics.loc[s, "cs"]), 6),
               "fid_f1": round(float(metrics.loc[s, "fid_f1"]), 6),
               "note": "post-only input (ST-top6) or team submission with "
                       "undocumented input (ST-Baseline, ST-top1); n=3, no "
                       "correlation reported"})
pd.DataFrame(po).to_csv(os.path.join(OUT, "r11_post_only_systems.csv"),
                        index=False)
print("\nwrote r11_post_only_systems.csv")
print(pd.DataFrame(po).to_string(index=False))

# ── 2026 average-rank counts for the off-topic constants ────────────────────
REAL = ['BLUE', 'BASELINE', 'bulusi', 'aquarius', 'ism', 'uottawa_s2',
        'eaionflux', 'gold_structural', 'gold_semantic', 'gold_hybrid-a0.50',
        'random_structural', 'gold_zeroshot', 'gold_rand-retr']
rank_rows = []
for u in ['u1', 'u2', 'u3']:
    f = glob.glob(f"outputs/rebuttal/f4/task31_{u}/task31_by_system_*.csv")[0]
    d = pd.read_csv(f).set_index("system")
    usys = "constant-" + u
    above = sorted([s for s in REAL if s in d.index
                    and d.loc[s, 'mean_rank'] > d.loc[usys, 'mean_rank']],
                   key=lambda s: d.loc[s, 'mean_rank'])
    rank_rows.append({
        "constant": usys, "mean_rank": d.loc[usys, "mean_rank"],
        "rank_cs": d.loc[usys, "rank_cs"], "n_systems_in_run": len(d),
        "n_real_systems_ranked_above": len(above),
        "n_real_systems_in_run": len([s for s in REAL if s in d.index]),
        "systems_ranked_above": "; ".join(above),
        "their_mean_ranks": "; ".join(f"{s}={d.loc[s,'mean_rank']}" for s in above),
        "source": f})
ranks = pd.DataFrame(rank_rows)
ranks.to_csv(os.path.join(OUT, "r11_offtopic_rank_counts.csv"), index=False)
print("\nwrote r11_offtopic_rank_counts.csv")
print(ranks[["constant", "mean_rank", "n_real_systems_ranked_above"]].to_string(index=False))
print("\nR1-1 DONE")
