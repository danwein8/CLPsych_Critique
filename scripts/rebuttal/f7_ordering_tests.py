"""F7 - human-evaluated ordering significance (REBUTTAL_AGENT_PLAN.md, W12).

Paired Wilcoxon signed-rank on per-post ABCD-fidelity F1 between adjacent
systems in the human ordering:
  Ours Rand/St vs ST-top2 (8B), ST-top2 (8B) vs ST-Baseline,
  ST-Baseline vs ST-top1 (BLUE)
over all 199 posts and over the 30 human-evaluated posts. Holm over the 3
pairs within each (post set, Ours variant). Unrounded F1 means reported to
6 decimals.

Two Ours Rand/St variants (user correction A2, 2026-11-24):
  old-prompt (human-eval file) = the OLD-prompt random_structural the human
      raters and judges scored (outputs/abcd_fidelity/abcd_fidelity_per_summary
      .csv 'Ours_random-structural', per-post identical to
      abcd_fidelity_random 'OLD_random_structural'; SHA = the judged file) -
      PRIMARY rows (this is the version the human ordering is about);
  new-prompt (Table 3/11 file) = the NEW-prompt random_structural behind the
      paper's Ours rows (cluster fidelity run, 'random_structural') - separate
      rows for reference.

The other systems match what the humans rated:
  ST-top2 (8B)  = June llama3.1:8b EAIonFlux run
                  (outputs/abcd_fidelity_random/..., 'EAIonFlux')
  ST-Baseline   = cluster BASELINE, ST-top1 = cluster BLUE
                  (outputs/abcd_fidelity_full_20261029-143512/...)
All at tau_recall = tau_precision = 0.5.

Outputs (outputs/rebuttal/f7/): f7_ordering_tests.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, holm, out_dir, wilcoxon_pair

OUT = out_dir("f7")
os.chdir(REPO_ROOT)

OTHER_SOURCES = [
    ("ST-top2 (8B)", "outputs/abcd_fidelity_random/abcd_fidelity_per_summary.csv",
     "EAIonFlux"),
    ("ST-Baseline", "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv",
     "BASELINE"),
    ("ST-top1 (BLUE)", "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv",
     "BLUE"),
]
OURS_VARIANTS = [
    ("old-prompt (human-eval file)",
     "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv", "Ours_random-structural"),
    ("new-prompt (Table 3/11 file)",
     "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv",
     "random_structural"),
]
PAIRS = [("Ours Rand/St", "ST-top2 (8B)"),
         ("ST-top2 (8B)", "ST-Baseline"),
         ("ST-Baseline", "ST-top1 (BLUE)")]

fid = {}
for name, path, sys_row in OTHER_SOURCES:
    df = pd.read_csv(path)
    df["system"] = df["system"].astype(str).str.strip()
    sub = df[df["system"] == sys_row].set_index("post_id")["f1"]
    sub.index = sub.index.astype(str)
    assert len(sub) == 199, f"{name}: {len(sub)}"
    fid[name] = sub
for variant, path, sys_row in OURS_VARIANTS:
    df = pd.read_csv(path)
    df["system"] = df["system"].astype(str).str.strip()
    sub = df[df["system"] == sys_row].set_index("post_id")["f1"]
    sub.index = sub.index.astype(str)
    assert len(sub) == 199, f"{variant}: {len(sub)}"
    fid[(variant, "Ours Rand/St")] = sub

# the 30 human-eval posts (same list as scripts/judge_gptoss120b.py)
sys.path.insert(0, REPO_ROOT)
from scripts.judge_gptoss120b import HUMAN_EVAL_POSTS  # noqa: E402

rows = []
for scope, post_ids in [("all_199", None), ("human_eval_30", HUMAN_EVAL_POSTS)]:
    for variant, _, _ in OURS_VARIANTS:
        sub_rows = []
        for a, b in PAIRS:
            xa = fid[(variant, a)] if a == "Ours Rand/St" else fid[a]
            xb = fid[b]
            if post_ids is not None:
                xa, xb = xa.reindex(post_ids), xb.reindex(post_ids)
            common = xa.dropna().index.intersection(xb.dropna().index)
            res = wilcoxon_pair(xa.loc[common].to_numpy(), xb.loc[common].to_numpy())
            sub_rows.append({
                "scope": scope, "ours_variant": variant, "a": a, "b": b,
                "mean_f1_a": round(float(xa.loc[common].mean()), 6),
                "mean_f1_b": round(float(xb.loc[common].mean()), 6),
                **res})
        adj = holm([r["p_value"] for r in sub_rows])
        for r, p_adj in zip(sub_rows, adj):
            rows.append({**r, "p_holm": p_adj})

out = pd.DataFrame(rows)[
    ["scope", "ours_variant", "a", "b", "mean_f1_a", "mean_f1_b", "n_total",
     "n_eff", "wins_a", "wins_b", "ties", "mean_diff", "median_diff", "W",
     "p_value", "p_holm", "r"]]
out.to_csv(os.path.join(OUT, "f7_ordering_tests.csv"), index=False)
print("wrote f7_ordering_tests.csv")
print(out.round(4).to_string(index=False))
print("\nF7 DONE")
