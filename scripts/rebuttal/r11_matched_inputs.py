"""R1-1 - matched-input analysis from the existing J4 outputs (no new runs).

Matched-input set: the systems that receive the gold Task A annotations
(evidence spans + ABCD keys + polarity): ST-top2 (70B), ST-top2 (8B),
ST-top3, ST-top4, ST-top5, Ours Gold/St, Ours Gold/Rd, Ours Gold (ZS).
Ours Rand/St is excluded (random ABCD keys). ST-Baseline, ST-top1 (BLUE) and
ST-top6 are post-only (A5 audit 2026-11-25: ST-Baseline and ST-top1 are
local regenerations from pipelines/running_task_b_baselines.py whose prompts
take the post text only; uOttawa S2 is prompt-only by design). The 7
shared-task systems (st_7 = ST-Baseline + ST-top1..top6) are therefore NOT
oracle-free: ST-top2..top5 receive the gold Task A output.

- Per-system input table (post only / gold Task A / random keys).
- Spearman of the judge q1 / q3 system means vs fidelity F1 and vs CS across
  the matched set (n, rho, p).
- Judge q1, CS and fidelity F1 listed for the post-only systems
  (ST-Baseline, ST-top1, ST-top6); no correlation (n=3).
- 2026 Task 3.1 average-rank counts for the off-topic constants, redone
  (2026-11-25) on exactly the paper's Table 17 set: the 16-system ranking in
  outputs/task31_eval/task31_by_system_20261025-204714.csv (13 real systems,
  ours rows = OLD-prompt files, + built-in gold/constant/empty), with ONE
  constant inserted at a time (U1, U2, U3, Constant-C). The script first
  asserts that the Table 17 rank columns reproduce from the unrounded metric
  columns. The earlier r11_offtopic_rank_counts.csv read the F4 task31 runs,
  whose ours rows were the NEW-prompt files under *_newprompt stems the
  unsuffixed REAL list did not match (hence its "10 real systems" count and a
  different ours epoch); it is SUPERSEDED by
  r11_offtopic_rank_counts_table17set.csv.

Outputs (outputs/rebuttal/r11/):
  r11_set_definition.csv, r11_matched_input_correlations.csv,
  r11_post_only_systems.csv, r11_offtopic_rank_counts_table17set.csv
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

# ── set definition (phase0_inputs.csv + user confirmation 2026-11-24; input
#    spec for ST-Baseline / ST-top1 resolved by the A5 audit, 2026-11-25:
#    pipelines/running_task_b_baselines.py prompts take the post text only) ───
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
    "ST-Baseline": "post text only (local regeneration: official-baseline prompt, Llama-3.1-8B-Instruct, no evidence/ABCD/demos)",
    "ST-top1 (BLUE)": "post text only (local regeneration: BLUE baseline prompt, llama3.2:3b, no evidence/ABCD/demos)",
    "ST-top6 (uOttawa)": "post text only (prompt engineering only; no evidence input)",
}
INPUT_CLASS = {s: ("gold Task A" if s in MATCHED else
                   "random keys" if s == "Ours Rand/St" else "post only")
               for s in INPUT_SPEC}
rows = []
for s, spec in INPUT_SPEC.items():
    if s in MATCHED:
        group = "matched_gold_task_a"
    elif s == "Ours Rand/St":
        group = "random_keys"
    else:
        group = "post_only"
    rows.append({"system": s, "input_class": INPUT_CLASS[s], "group": group,
                 "task_a_input": spec})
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
                "note": "post text only (ST-top6 by design; ST-Baseline and "
                        "ST-top1 per the A5 audit: local regenerations from "
                        "running_task_b_baselines.py with post-only prompts); "
                        "n=3, no correlation reported"})
pd.DataFrame(po).to_csv(os.path.join(OUT, "r11_post_only_systems.csv"),
                        index=False)
print("\nwrote r11_post_only_systems.csv")
print(pd.DataFrame(po).to_string(index=False))

# ── 2026 average-rank counts for the off-topic constants ────────────────────
# Table 17 set = the 16-system ranking that produced the paper's Table 17
# (13 real systems, ours rows = OLD-prompt unsuffixed files, + gold/constant/
# empty). One constant inserted at a time; U1-U3 metric values come from the
# F4 task31 runs (local RTX 4080), Constant-C from the 201710 cluster run
# whose constant anchor WAS the 21-word timeline string (same cluster env as
# the Table 17 run: shared-system metrics bit-identical).
REAL = ['BLUE', 'BASELINE', 'bulusi', 'aquarius', 'ism', 'uottawa_s2',
        'eaionflux', 'gold_structural', 'gold_semantic', 'gold_hybrid-a0.50',
        'random_structural', 'gold_zeroshot', 'gold_rand-retr']
BUILTIN = ['gold', 'constant', 'empty']
DISPLAY = {"BLUE": "ST-top1 (BLUE)", "BASELINE": "ST-Baseline",
           "eaionflux": "ST-top2 (70B)", "aquarius": "ST-top3 (Aquarius)",
           "bulusi": "ST-top4 (BULUSI)", "ism": "ST-top5 (ISM)",
           "uottawa_s2": "ST-top6 (uOttawa)",
           "random_structural": "Ours Rand/St", "gold_structural": "Ours Gold/St",
           "gold_hybrid-a0.50": "Ours Gold/Hyb", "gold_zeroshot": "Ours Gold (ZS)",
           "gold_rand-retr": "Ours Gold/Rd", "gold_semantic": "Ours Gold/Sem",
           "gold": "Gold", "constant": "Constant-B", "empty": "Empty"}
T17_CSV = "outputs/task31_eval/task31_by_system_20261025-204714.csv"
T17_ANCHOR_C_CSV = "outputs/task31_eval/task31_by_system_20261025-201710.csv"
METRICS = ["mean_cs", "mean_ct", "mean_rouge_l_recall", "mean_bertscore_recall"]


def add_ranks(d):
    """Per-metric ranks (CS desc, CT asc, ROUGE-L desc, BERTScore desc, ties
    averaged), mean of the four, final position (ties averaged) — as in
    Table 17 / eval/task31_eval.py:add_ranks."""
    d = d.copy()
    d["rank_cs"] = d["mean_cs"].rank(ascending=False, method="average")
    d["rank_ct"] = d["mean_ct"].rank(ascending=True, method="average")
    d["rank_rouge"] = d["mean_rouge_l_recall"].rank(ascending=False, method="average")
    d["rank_bert"] = d["mean_bertscore_recall"].rank(ascending=False, method="average")
    d["mean_rank"] = d[["rank_cs", "rank_ct", "rank_rouge", "rank_bert"]].mean(axis=1)
    d["final_rank"] = d["mean_rank"].rank(method="average")
    return d


t17 = pd.read_csv(T17_CSV)
assert set(t17["system"]) == set(REAL + BUILTIN), set(t17["system"])

# reproduction check: Table 17 rank columns from the unrounded metric columns
recomputed = add_ranks(t17)
for c in ["rank_cs", "rank_ct", "rank_rouge", "rank_bert", "mean_rank",
          "final_rank"]:
    diff = (recomputed[c] - t17[c]).abs().max()
    assert diff == 0, f"Table 17 rank column {c} does not reproduce (max diff {diff})"
print("Table 17 reproduction check: all 6 rank columns reproduce exactly "
      "from the unrounded metric columns.")

# environment check: 201710 shared-system values bit-identical to 204714
anchor_all = pd.read_csv(T17_ANCHOR_C_CSV).set_index("system")
env_diff = (t17.set_index("system").loc[REAL, METRICS]
            - anchor_all.loc[REAL, METRICS]).abs().to_numpy().max()
print(f"201710-vs-204714 shared-system max abs metric diff: {env_diff:.3e}")

# inserted constants: metric values + their sources
inserted = {}
for u in ["u1", "u2", "u3"]:
    f = glob.glob(f"outputs/rebuttal/f4/task31_{u}/task31_by_system_*.csv")[0]
    d = pd.read_csv(f).set_index("system")
    inserted[f"constant-{u}"] = (
        {m: d.loc[f"constant-{u}", m] for m in METRICS},
        f, "F4 task31 run (local RTX 4080; shared-system values differ from "
          "the cluster run by <=8e-6, orders of magnitude below the "
          "rank-relevant margins)")
inserted["constant-c"] = (
    {m: anchor_all.loc["constant", m] for m in METRICS},
    T17_ANCHOR_C_CSV,
    "201710 cluster run; its constant anchor IS the 21-word timeline "
    "constant (Constant-C); same cluster environment as the Table 17 run")

rank_rows = []
for name, (vals, src, src_note) in inserted.items():
    d = add_ranks(pd.concat(
        [t17, pd.DataFrame([{"system": name, "n_posts": 199, **vals}])],
        ignore_index=True))
    u = d.set_index("system").loc[name]
    above = d[(d["final_rank"] < u["final_rank"]) & (d["system"].isin(REAL))]
    tied = d[(d["final_rank"] == u["final_rank"]) & (d["system"] != name)]
    below = d[(d["final_rank"] > u["final_rank"]) & (d["system"].isin(REAL))]
    dsi = d.set_index("system")

    def fmt(df):
        return "; ".join(
            f"{DISPLAY.get(s, s)} ({dsi.loc[s, 'mean_rank']:.4f})"
            for s in df.sort_values("final_rank")["system"])
    rank_rows.append({
        "constant": name,
        "mean_cs": vals["mean_cs"], "mean_ct": vals["mean_ct"],
        "mean_rouge_l_recall": vals["mean_rouge_l_recall"],
        "mean_bertscore_recall": vals["mean_bertscore_recall"],
        "rank_cs": u["rank_cs"], "rank_ct": u["rank_ct"],
        "rank_rouge": u["rank_rouge"], "rank_bert": u["rank_bert"],
        "mean_rank": u["mean_rank"], "final_rank": u["final_rank"],
        "n_systems_in_run": len(d), "n_real_systems_in_run": len(REAL),
        "n_real_systems_above": len(above),
        "real_systems_above": fmt(above),
        "systems_tied_at_same_position": fmt(tied),
        "n_real_systems_below": len(below),
        "real_systems_below": fmt(below),
        "builtins_relative": "; ".join(
            f"{DISPLAY[b]}: " + ("above" if dsi.loc[b, "final_rank"] < u["final_rank"]
                                else "tied" if dsi.loc[b, "final_rank"] == u["final_rank"]
                                else "below")
            + f" (final {dsi.loc[b, 'final_rank']}, mean_rank {dsi.loc[b, 'mean_rank']:.4f})"
            for b in BUILTIN),
        "constant_metrics_source": src, "constant_metrics_source_note": src_note,
        "table17_set_csv": T17_CSV,
        "supersedes": "r11_offtopic_rank_counts.csv (F4 task31 runs: NEW-prompt "
                      "ours rows under *_newprompt stems the unsuffixed REAL list "
                      "did not match -> only 10 real systems counted, and a "
                      "different ours epoch than Table 17)"})
ranks = pd.DataFrame(rank_rows)
ranks.to_csv(os.path.join(OUT, "r11_offtopic_rank_counts_table17set.csv"),
             index=False)
print("\nwrote r11_offtopic_rank_counts_table17set.csv")
print(ranks[["constant", "mean_rank", "final_rank", "n_real_systems_above",
             "n_real_systems_below"]].to_string(index=False))
print("\nR1-1 DONE")
