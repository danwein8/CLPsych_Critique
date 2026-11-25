"""F2 - label-source tests (REBUTTAL_AGENT_PLAN.md, W6/W7/R3-4).

Zero-shot (Table 2 setting): gold vs predicted vs random for CS, fidelity F1,
P, R separately, mean asserted-category count (n_asserted), and the precision
numerator n_correct = precision x n_asserted (A5 correction, 2026-11-24: the
share of asserted categories that are correct, per label source, is reported
with numerator and denominator separately in f2_zero_shot_asserted.csv).
One-shot: same comparisons per retrieval mode, plus pooled tests.
Paired Wilcoxon signed-rank with matched-pairs rank-biserial r; Holm
correction within each metric family.

Pooled one-shot tests (A6 correction, 2026-11-24):
- PRIMARY: "all 5 one-shot modes (old-prompt May runs)" - every pair, every
  metric, over ONE prompt version (old/May 15). Per-post fidelity for all 15
  old-prompt conditions comes from the dedicated NLI run
  outputs/abcd_fidelity_may_oneshot/ (12 previously-missing conditions scored
  2026-11-24 + the 3 already-scored ones rescored in the same run; the three
  overlaps reproduce the existing OLD_* rows - checked in
  f2_may_overlap_check.csv).
- The new-prompt pooled variants (modes where both sides of the pair have a
  new-prompt run: structural+semantic+hybrid-a0.50 for gold-vs-pred,
  structural for the random pairs) are kept, separately labelled.
- NEW-prompt generations do not exist for semantic-random, a0.50-random and
  all a0.25/a0.75 conditions (only the May old-prompt runs exist) - listed in
  f2_missing_conditions.csv.

Outputs (outputs/rebuttal/f2/):
  f2_zero_shot.csv, f2_zero_shot_asserted.csv, f2_one_shot_by_mode.csv,
  f2_one_shot_pooled.csv, f2_missing_conditions.csv, f2_may_overlap_check.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, holm, out_dir, wilcoxon_pair

OUT = out_dir("f2")
os.chdir(REPO_ROOT)

PAIRS = [("gold", "predicted"), ("gold", "random"), ("predicted", "random")]
METRICS_FID = ["f1", "precision", "recall", "n_asserted"]


def cs_per_post(results_file, team, subm):
    df = pd.read_csv(results_file)
    df = df[(df["metric"] == "post_mean_consistency_gold")
            & (df["team_name"] == team) & (df["submission_id"] == subm)
            & (df["task"].astype(str) == "B")]
    s = pd.Series(df["value"].values, index=df["post_id"].astype(str).values,
                  name="cs")
    assert len(s) == 199, f"{team}/{subm}: {len(s)} posts"
    return s


def fid_per_post(file, system):
    df = pd.read_csv(file)
    df["system"] = df["system"].astype(str).str.strip()
    sub = df[df["system"] == system].set_index("post_id")
    assert len(sub) == 199, f"{file}:{system}: {len(sub)} posts"
    return sub[["f1", "precision", "recall", "n_asserted"]]


def run_family(rows, family_keys, out_rows):
    """Holm within each family_key group of the collected test rows."""
    df = pd.DataFrame(rows)
    for keys, g in df.groupby(family_keys):
        if not isinstance(keys, tuple):
            keys = (keys,)
        adj = holm(g["p_value"].tolist())
        for (_, row), p_adj in zip(g.iterrows(), adj):
            out_rows.append({**dict(zip(family_keys, keys)),
                             **row.to_dict(), "p_holm": p_adj})


def pair_test(frame, a, b, metrics, **keys):
    """frame: post_id-indexed wide frame with columns = (label, metric).
    Returns list of test dicts (without Holm)."""
    rows = []
    for m in metrics:
        x = frame[(a, m)].dropna()
        y = frame[(b, m)].dropna()
        common = x.index.intersection(y.index)
        res = wilcoxon_pair(x.loc[common].to_numpy(), y.loc[common].to_numpy())
        rows.append({"metric": m, "mean_a": round(float(x.loc[common].mean()), 6),
                     "mean_b": round(float(y.loc[common].mean()), 6), **res})
    return rows


# ── zero-shot ────────────────────────────────────────────────────────────────
ZS_CS = "clpsych2025/evaluation/results/results_dev_2026-10-11_17-44-29.csv"
ZS_FID = "outputs/abcd_fidelity_zeroshot_wilcoxon/abcd_fidelity_per_summary.csv"

zs = pd.DataFrame({
    ("gold", "cs"): cs_per_post(ZS_CS, "gold", "zeroshot"),
    ("predicted", "cs"): cs_per_post(ZS_CS, "predicted", "zeroshot"),
    ("random", "cs"): cs_per_post(ZS_CS, "random", "zeroshot"),
})
for lab, sys_row in [("gold", "gold_zeroshot"), ("predicted", "predicted_zeroshot"),
                      ("random", "random_zeroshot")]:
    f = fid_per_post(ZS_FID, sys_row)
    for m in METRICS_FID:
        zs[(lab, m)] = f[m]
    # precision numerator: asserted categories that are correct (both key AND
    # polarity in the gold slot set) = precision x n_asserted per post
    zs[(lab, "n_correct")] = (f["precision"] * f["n_asserted"]).round(6)

# A5: per-label-source asserted-category stats (numerator/denominator separate)
ast_rows = []
for lab in ["gold", "predicted", "random"]:
    n_as = zs[(lab, "n_asserted")]
    n_co = zs[(lab, "n_correct")]
    ast_rows.append({
        "label_source": lab, "n_posts": len(n_as),
        "mean_n_asserted": round(float(n_as.mean()), 6),
        "mean_n_correct": round(float(n_co.mean()), 6),
        "share_correct_sum_num_over_sum_den": round(float(n_co.sum() / n_as.sum()), 6),
        "mean_per_post_precision": round(float(zs[(lab, "precision")].mean()), 6),
        "total_asserted": float(n_as.sum()),
        "total_correct": float(n_co.sum()),
    })
ast = pd.DataFrame(ast_rows)
ast.to_csv(os.path.join(OUT, "f2_zero_shot_asserted.csv"), index=False)
print("wrote f2_zero_shot_asserted.csv")
print(ast.to_string(index=False))

zs_rows = []
for a, b in PAIRS:
    for r in pair_test(zs, a, b, ["cs"] + METRICS_FID + ["n_correct"]):
        zs_rows.append({"a": a, "b": b, **r})
zs_out = []
run_family(zs_rows, ["metric"], zs_out)
zs_df = pd.DataFrame(zs_out)
zs_df["setting"] = "zero-shot (new-prompt 2026-10-11 runs)"
zs_df = zs_df[["setting", "a", "b", "metric", "mean_a", "mean_b", "n_total",
               "n_eff", "wins_a", "wins_b", "ties", "mean_diff", "W",
               "p_value", "p_holm", "r"]]
zs_df.to_csv(os.path.join(OUT, "f2_zero_shot.csv"), index=False)
print("wrote f2_zero_shot.csv")
print(zs_df[["a", "b", "metric", "n_eff", "mean_diff", "p_value", "p_holm", "r"]]
      .round(4).to_string(index=False))

# ── one-shot by mode ────────────────────────────────────────────────────────
NEW_MODES = {
    "structural": {"gold": ("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv", "gold", "structural",
                            "outputs/abcd_fidelity_wilcoxon/abcd_fidelity_per_summary.csv", "gold_structural"),
                   "predicted": ("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv", "predicted", "structural",
                                 "outputs/abcd_fidelity_wilcoxon/abcd_fidelity_per_summary.csv", "predicted_structural"),
                   "random": ("clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv", "random", "structural",
                              "outputs/abcd_fidelity_wilcoxon/abcd_fidelity_per_summary.csv", "random_structural")},
    "semantic": {"gold": ("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv", "gold", "semantic",
                           "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv", "NEW_gold_semantic"),
                 "predicted": ("clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv", "predicted", "semantic",
                               "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv", "NEW_predicted_semantic")},
    "hybrid-a0.50": {"gold": ("clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv", "gold", "hybrid-a0.50",
                              "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv", "NEW_gold_hybrid-a0.50"),
                     "predicted": ("clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv", "predicted", "hybrid-a0.50",
                                   "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv", "NEW_predicted_hybrid-a0.50")},
}
MAY_CS = "clpsych2025/evaluation/results/results_dev_2026-05-18_13-33-31.csv"
MAY_MODES = ["structural", "semantic", "hybrid-a0.25", "hybrid-a0.50", "hybrid-a0.75"]

mode_rows = []
# new-prompt modes: fidelity + CS
for mode, sources in NEW_MODES.items():
    frame = {}
    for lab, (csf, team, subm, fidf, fids) in sources.items():
        frame[(lab, "cs")] = cs_per_post(csf, team, subm)
        f = fid_per_post(fidf, fids)
        for m in METRICS_FID:
            frame[(lab, m)] = f[m]
    frame = pd.DataFrame(frame)
    avail = sorted(sources)
    for a, b in PAIRS:
        if a not in avail or b not in avail:
            mode_rows.append({"mode": mode, "epoch": "new", "a": a, "b": b,
                              "metric": "ALL", "note": "pair not computable: no new-prompt run for the missing label source"})
            continue
        for r in pair_test(frame, a, b, ["cs"] + METRICS_FID):
            mode_rows.append({"mode": mode, "epoch": "new", "a": a, "b": b, **r})
# May old-prompt modes: CS only, all 3 sources
for mode in MAY_MODES:
    frame = pd.DataFrame({
        ("gold", "cs"): cs_per_post(MAY_CS, "gold", mode),
        ("predicted", "cs"): cs_per_post(MAY_CS, "predicted", mode),
        ("random", "cs"): cs_per_post(MAY_CS, "random", mode),
    })
    for a, b in PAIRS:
        for r in pair_test(frame, a, b, ["cs"]):
            mode_rows.append({"mode": mode, "epoch": "old (May 15 runs)", "a": a, "b": b, **r})

mode_out = []
for r in mode_rows:
    if r.get("metric") == "ALL":
        mode_out.append(r)
real = [r for r in mode_rows if r.get("metric") != "ALL"]
run_family(real, ["mode", "epoch", "metric"], mode_out)
md_df = pd.DataFrame(mode_out)
md_df = md_df[["mode", "epoch", "a", "b", "metric", "mean_a", "mean_b", "n_total",
               "n_eff", "wins_a", "wins_b", "ties", "mean_diff", "W", "p_value",
               "p_holm", "r", "note"]]
md_df.to_csv(os.path.join(OUT, "f2_one_shot_by_mode.csv"), index=False)
print("\nwrote f2_one_shot_by_mode.csv")

# ── pooled across one-shot modes ─────────────────────────────────────────────
# A6 (2026-11-24): per-post fidelity now exists for ALL 15 old-prompt May
# conditions (outputs/abcd_fidelity_may_oneshot/, one NLI run), so the primary
# pooled test uses ONE prompt version (old/May) over the same 5 modes for
# every pair and every metric. New-prompt variants kept separately labelled.
MAY_FID = "outputs/abcd_fidelity_may_oneshot/abcd_fidelity_per_summary.csv"
MAY_FID_BY_SYSTEM = "outputs/abcd_fidelity_may_oneshot/abcd_fidelity_by_system.csv"

# overlap check: the 3 conditions scored before must reproduce in the new run
overlap = []
existing_old = {"gold_hybrid-a0.50": ("outputs/abcd_fidelity/abcd_fidelity_by_system.csv",
                                      "OLD_gold_hybrid-a0.50"),
                "predicted_structural": ("outputs/abcd_fidelity/abcd_fidelity_by_system.csv",
                                         "OLD_predicted_structural"),
                "random_structural": ("outputs/abcd_fidelity_random/abcd_fidelity_by_system.csv",
                                      "OLD_random_structural")}
may_by = pd.read_csv(MAY_FID_BY_SYSTEM).set_index("system")
for cond, (old_file, old_row) in existing_old.items():
    old = pd.read_csv(old_file)
    old = old[old["system"].astype(str).str.strip() == old_row].iloc[0]
    new = may_by.loc["OLD_" + cond]
    overlap.append({
        "condition": cond, "old_file": old_file, "old_row": old_row,
        "old_recall": round(old["recall"], 6), "old_precision": round(old["precision"], 6),
        "old_f1": round(old["f1"], 6),
        "may_run_recall": round(new["recall"], 6),
        "may_run_precision": round(new["precision"], 6),
        "may_run_f1": round(new["f1"], 6),
        "max_abs_diff": round(max(abs(new["recall"] - old["recall"]),
                                 abs(new["precision"] - old["precision"]),
                                 abs(new["f1"] - old["f1"])), 6),
    })
ov_df = pd.DataFrame(overlap)
ov_df.to_csv(os.path.join(OUT, "f2_may_overlap_check.csv"), index=False)
print("\nwrote f2_may_overlap_check.csv")
print(ov_df[["condition", "old_f1", "may_run_f1", "max_abs_diff"]].to_string(index=False))

pooled_rows = []
# PRIMARY: old-prompt May runs, all 5 modes, every pair, every metric
for a, b in PAIRS:
    frame = {}
    for lab in (a, b):
        acc = {}
        for m in ["cs"] + METRICS_FID + ["n_correct"]:
            cols = []
            for mode in MAY_MODES:
                if m == "cs":
                    cols.append(cs_per_post(MAY_CS, lab, mode))
                else:
                    f = fid_per_post(MAY_FID, f"OLD_{lab}_{mode}")
                    cols.append(f[m] if m != "n_correct"
                                else (f["precision"] * f["n_asserted"]).round(6))
            frame[(lab, m)] = pd.concat(cols, axis=1).mean(axis=1)
    frame = pd.DataFrame(frame)
    for r in pair_test(frame, a, b, ["cs"] + METRICS_FID + ["n_correct"]):
        pooled_rows.append({"variant": "all 5 one-shot modes (old-prompt May runs)",
                           "a": a, "b": b, **r})
# new-prompt modes available for both sides (fidelity + CS), kept and labelled
for a, b in PAIRS:
    common_modes = [m for m in NEW_MODES if a in NEW_MODES[m] and b in NEW_MODES[m]]
    if not common_modes:
        continue
    frame = {}
    for lab in (a, b):
        acc = {}
        for m in ["cs"] + METRICS_FID:
            cols = []
            for mode in common_modes:
                csf, team, subm, fidf, fids = NEW_MODES[mode][lab]
                if m == "cs":
                    cols.append(cs_per_post(csf, team, subm))
                else:
                    cols.append(fid_per_post(fidf, fids)[m])
            frame[(lab, m)] = pd.concat(cols, axis=1).mean(axis=1)
    frame = pd.DataFrame(frame)
    for r in pair_test(frame, a, b, ["cs"] + METRICS_FID):
        pooled_rows.append({"variant": f"new-prompt modes ({'+'.join(common_modes)})",
                           "a": a, "b": b, **r})
# CS on all 5 May modes only (the pre-A6 CS-only pooled test; the CS rows of
# the primary variant above are the same test - kept for continuity)
for a, b in PAIRS:
    cols = {lab: pd.concat([cs_per_post(MAY_CS, lab, m) for m in MAY_MODES], axis=1)
            .mean(axis=1) for lab in (a, b)}
    frame = pd.DataFrame({(a, "cs"): cols[a], (b, "cs"): cols[b]})
    for r in pair_test(frame, a, b, ["cs"]):
        pooled_rows.append({"variant": "all 5 one-shot modes (old-prompt May runs, CS only)",
                            "a": a, "b": b, **r})

pooled_out = []
run_family(pooled_rows, ["variant", "metric"], pooled_out)
pl_df = pd.DataFrame(pooled_out)
pl_df = pl_df[["variant", "a", "b", "metric", "mean_a", "mean_b", "n_total",
               "n_eff", "wins_a", "wins_b", "ties", "mean_diff", "W", "p_value",
               "p_holm", "r"]]
pl_df.to_csv(os.path.join(OUT, "f2_one_shot_pooled.csv"), index=False)
print("wrote f2_one_shot_pooled.csv")
print(pl_df[["variant", "a", "b", "metric", "n_eff", "mean_diff", "p_value", "p_holm", "r"]]
      .round(4).to_string(index=False))

# ── missing conditions (report, never silently drop) ──────────────────────────
missing = []
for lab in ["gold", "predicted", "random"]:
    for mode in ["structural", "semantic", "hybrid-a0.25", "hybrid-a0.50",
                 "hybrid-a0.75"]:
        has_old_fid = True  # all 15 in outputs/abcd_fidelity_may_oneshot/
        has_new = (lab, mode) in {k for k in [
            ("gold", "structural"), ("gold", "semantic"), ("gold", "hybrid-a0.50"),
            ("predicted", "structural"), ("predicted", "semantic"),
            ("predicted", "hybrid-a0.50"), ("random", "structural")]}
        if not has_new:
            missing.append({
                "condition": f"{lab} x {mode}",
                "old_prompt_may_generation": "exists (official_run submission + "
                                             "QUEN4bit task_b_results)",
                "old_prompt_per_post_fidelity": "exists (abcd_fidelity_may_oneshot)",
                "new_prompt_generation": "DOES NOT EXIST (never generated)",
                "note": "new-prompt fidelity impossible; old-prompt fidelity "
                        "enters the primary pooled test",
            })
pd.DataFrame(missing).to_csv(os.path.join(OUT, "f2_missing_conditions.csv"),
                             index=False)
print("\nwrote f2_missing_conditions.csv "
      f"({len(missing)} conditions without a new-prompt generation)")
print("\nF2 DONE")
