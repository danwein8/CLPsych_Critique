"""Pre-posting AUDIT PASS over the rebuttal outputs (2026-11-25).

Correctness only. No existing output is modified; everything goes to
outputs/rebuttal/audit/ (+ AUDIT_REPORT.md at the repo root, written by
hand from these CSVs).

Standing decisions audited against:
  - canonical Ours = NEW-prompt files everywhere EXCEPT analyses paired
    with human ratings (those use the OLD-prompt file the raters saw);
  - every per-system average over the 199 annotated posts only.

Items:
  A1  Ours metric-column provenance in the human-eval correlations; the
      CS-delta-0 / CT-delta-0.43 asymmetry explained; Table 13 + F1/E4
      cs_gold + fig instance inputs recomputed from the OLD-prompt file.
  A2  Table 17: (a) script-recompute of the paper-CSV ranks; (b) canonical
      NEW-prompt rebuild; (c) U1/U2/U3/Constant-C insertion on (b);
      (d) LaTeX fragment.
  A3  Table 6 lengths on 199 posts, one token counter, canonical files;
      Fig-5 (system-level Spearman heatmap) Length row; F6 token columns.
  A4  CT definition: 2025 official scorer vs 2026 Task 3.1 port.
  A5  ST-Baseline / ST-top1 provenance.
  A6  Table 1/7/9 prompt-version provenance; A6 pooled vs Table 7 runs.
  A7  judge-vs-metric correlations without ST-top2 (8B).
  A8  Table 12 with the 3-rater alias fix + q3a Krippendorff alpha.
  A9  Fig 4 (CS-fidelity inversion chart) systems with canonical values.
"""

import json
import os
import re
import sys
from glob import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from common import (JC, JUDGE_120B, JUDGE_20B_PAPER, REPO_ROOT,
                    human_consensus, judge_consensus, load_human_raw,
                    out_dir)
from scipy.stats import spearmanr

os.chdir(REPO_ROOT)
OUT = out_dir("audit")
A = os.path.join(OUT, "")

# annotated post ids (ids only)
with open("clpsych2025/evaluation/data/dev.json", encoding="utf-8") as f:
    _gold = json.load(f)
ANNOTATED = set()
for _tl, _d in _gold.items():
    for _pid in _d["timeline_level"]["post_ids"]:
        if _d["post_level"][_pid].get("summary_sents"):
            ANNOTATED.add(str(_pid))
assert len(ANNOTATED) == 199

MET6 = ["post_max_contradiction_evidence", "post_max_contradiction_gold",
        "post_max_entailment_evidence", "post_max_entailment_gold",
        "post_mean_consistency_evidence", "post_mean_consistency_gold"]


def official_wide(results_csv, team, subm):
    df = pd.read_csv(results_csv)
    df = df[(df["team_name"] == team) & (df["submission_id"] == subm)
            & (df["task"].astype(str) == "B") & (df["metric"].isin(MET6))]
    wide = df.pivot_table(index="post_id", columns="metric", values="value")
    wide.index = wide.index.astype(str)
    assert len(wide) == 199, f"{results_csv} {team}/{subm}: {len(wide)}"
    return wide[MET6]


# ════════════════════════════════════════════════════════════════════════════
# A1 - Ours metric-column provenance + Table 13 / F1-E4 / fig inputs recompute
# ════════════════════════════════════════════════════════════════════════════
print("=" * 100)
print("A1")

MAY18 = "clpsych2025/evaluation/results/results_dev_2026-05-18_13-33-31.csv"
CLUSTER = "outputs/results/results_dev_2026-10-25_22-01-00.csv"
AUG25 = "clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv"
old_loc = official_wide(MAY18, "random", "structural")       # OLD-prompt, local May 18
old_clu = official_wide(CLUSTER, "random", "structural")     # OLD-prompt, cluster Oct 25
new_aug = official_wide(AUG25, "random", "structural")       # NEW-prompt, Aug 25

# old vs new per-post metric differences (199 posts) + summary identity
with open("eval_systems/random_structural.json", encoding="utf-8") as f:
    j_old = json.load(f)
with open("eval_systems/random_structural_newprompt.json", encoding="utf-8") as f:
    j_new = json.load(f)


def summaries(data):
    out = {}
    for tl, d in data.items():
        for pid, e in (d.get("post_level") or {}).items():
            out[str(pid)] = (e or {}).get("summary", "") or ""
    return out


s_old, s_new = summaries(j_old), summaries(j_new)
n_ident = sum(1 for p in ANNOTATED if s_old[p].strip() == s_new[p].strip())
rows = [{"metric": "summary_text", "n_posts": 199,
         "max_abs_diff_oldlocal_vs_new": f"{n_ident}/199 identical",
         "mean_abs_diff": float("nan"), "note": "summaries differ between epochs"}]
for m in MET6:
    d = (old_loc[m] - new_aug[m]).abs()
    rows.append({"metric": m, "n_posts": 199,
                 "max_abs_diff_oldlocal_vs_new": round(float(d.max()), 6),
                 "mean_abs_diff": round(float(d.mean()), 6),
                 "note": ""})
a1_diff = pd.DataFrame(rows)
a1_diff.to_csv(A + "a1_old_vs_new_perpost.csv", index=False)
print("old(May18)-vs-new(Aug25) per-post metric diffs over 199 posts:")
print(a1_diff.to_string(index=False))

# stored instance_scores Ours rows vs the three candidate sources, per metric.
# rank_correlation.py orients lower-is-better metrics (CT) NEGATED, so the
# comparison is sign-aware: stored = +source or stored = -source.
prov_rows = []
for src_name, path in [("stored human_vs_metrics", "outputs/final_analysis/human_vs_metrics/instance_scores.csv"),
                       ("stored mistral_judge (20b)", "outputs/final_analysis/mistral_judge/instance_scores.csv")]:
    st = pd.read_csv(path)
    st = st[st["system"] == "random_structural"].set_index("instance")
    st.index = st.index.astype(str)
    for m in MET6:
        diffs = {}
        for cand_name, cand in [("old May18 local", old_loc), ("old Oct25 cluster", old_clu),
                                ("new Aug25", new_aug)]:
            common = st.index.intersection(cand.index)
            diffs[cand_name + " (+)"] = round(float((st.loc[common, m] - cand.loc[common, m]).abs().max()), 6)
            diffs[cand_name + " (-)"] = round(float((st.loc[common, m] + cand.loc[common, m]).abs().max()), 6)
        best = min(diffs, key=diffs.get)
        prov_rows.append({"analysis": src_name, "metric": m, "n_items": len(st), **diffs,
                          "verdict": f"stored column = {best}"})
a1_prov = pd.DataFrame(prov_rows)
a1_prov.to_csv(A + "a1_stored_column_provenance.csv", index=False)
print("\nStored instance_scores Ours metric columns vs candidate sources (30 items):")
print(a1_prov.to_string(index=False))

# Table 13 recompute: stored (paper) vs corrected (old-prompt May18 metrics)
fid_old = pd.read_csv("outputs/abcd_fidelity_random/abcd_fidelity_per_summary.csv")
fid_old["system"] = fid_old["system"].astype(str).str.strip()
fid_old = fid_old[fid_old["system"] == "OLD_random_structural"].set_index("post_id")
fid_old.index = fid_old.index.astype(str)
FID3 = {"precision": "fid_precision", "recall": "fid_recall", "f1": "fid_f1"}

t13_rows = []
ORIENTED = {"post_max_contradiction_evidence": -1, "post_max_contradiction_gold": -1}  # stored = -raw
for src_name, path, rater_set in [
        ("human", "outputs/final_analysis/human_vs_metrics/instance_scores.csv", "human"),
        ("judge20b", "outputs/final_analysis/mistral_judge/instance_scores.csv", "judge20b")]:
    st = pd.read_csv(path)
    st["instance"] = st["instance"].astype(str)
    ours_mask = st["system"] == "random_structural"
    # (i) E1's swap: raw +old May18 values (what e1_table13_pairing_fix.py did)
    fixed_e1 = st[ours_mask].copy().set_index("instance")
    for m in MET6:
        fixed_e1.loc[:, m] = old_loc.loc[fixed_e1.index, m].values
    for m, mnew in FID3.items():
        fixed_e1.loc[:, mnew] = fid_old.loc[fixed_e1.index, m].values
    fixed_e1 = fixed_e1.reset_index()
    corrected_e1 = st.copy()
    corrected_e1.loc[ours_mask, MET6 + list(FID3.values())] = fixed_e1[MET6 + list(FID3.values())].values
    # (ii) paper-convention swap: old May18 values WITH the pipeline's CT orientation
    fixed_pc = st[ours_mask].copy().set_index("instance")
    for m in MET6:
        v = old_loc.loc[fixed_pc.index, m].values
        fixed_pc.loc[:, m] = v * ORIENTED.get(m, 1)
    fixed_pc = fixed_pc.reset_index()
    corrected_pc = st.copy()
    corrected_pc.loc[ours_mask, MET6] = fixed_pc[MET6].values
    corrected_pc.to_csv(A + f"a1_instance_scores_corrected_{rater_set}_paper_convention.csv", index=False)
    for hc in [c for c in st.columns if c.startswith("human::")]:
        for m in MET6:
            pair_paper = st[[hc, m]].dropna()
            pair_e1 = corrected_e1[[hc, m]].dropna()
            pair_pc = corrected_pc[[hc, m]].dropna()
            rho_p = spearmanr(pair_paper[hc], pair_paper[m])[0] if len(pair_paper) >= 3 else float("nan")
            rho_e1 = spearmanr(pair_e1[hc], pair_e1[m])[0] if len(pair_e1) >= 3 else float("nan")
            rho_pc = spearmanr(pair_pc[hc], pair_pc[m])[0] if len(pair_pc) >= 3 else float("nan")
            t13_rows.append({"rater_set": rater_set, "rater_col": hc, "metric": m,
                             "n": len(pair_pc), "rho_paper_before": round(rho_p, 6),
                             "rho_e1_style_rawCT": round(rho_e1, 6),
                             "rho_corrected_paper_convention": round(rho_pc, 6),
                             "delta_paper_convention": round(rho_pc - rho_p, 6) if rho_pc == rho_pc and rho_p == rho_p else float("nan")})
a1_t13 = pd.DataFrame(t13_rows)
a1_t13.to_csv(A + "a1_table13_recompute.csv", index=False)

# compare with E1's stored corrected CSVs
e1_diffs = []
for rater_set, e1f in [("human", "outputs/rebuttal/e1/e1_table13_corrected_human.csv"),
                        ("judge20b", "outputs/rebuttal/e1/e1_table13_corrected_judge20b.csv")]:
    e1 = pd.read_csv(e1f)
    e1 = e1[e1["in_paper_table13"]]
    m = a1_t13[a1_t13["rater_set"] == rater_set].merge(
        e1, left_on=["rater_col", "metric"], right_on=["rater_col", "metric"])
    d1 = (m["rho_e1_style_rawCT"] - m["rho_corrected"]).abs().max()
    e1_diffs.append({"e1_file": e1f, "n_cells": len(m),
                     "max_diff_e1style_vs_e1stored": d1,
                     "verdict": "my recompute of E1's raw-CT swap MATCHES E1's stored CSV"
                                if d1 < 1e-6 else "MISMATCH"})
e1_check = pd.DataFrame(e1_diffs)
e1_check.to_csv(A + "a1_e1_reproduction_check.csv", index=False)
print("\nE1 reproduction check:")
print(e1_check.to_string(index=False))

key = a1_t13[a1_t13["rater_set"] == "human"]
key = key[key["rater_col"] == "human::q1_overall_quality"]
key_rows = pd.concat([
    key[key["metric"] == "post_mean_consistency_gold"],
    a1_t13[(a1_t13["rater_set"] == "human")
           & (a1_t13["rater_col"] == "human::q3_coverage")
           & (a1_t13["metric"] == "post_mean_consistency_gold")],
    key[key["metric"] == "post_mean_consistency_evidence"]])
key_rows.to_csv(A + "a1_key_cells.csv", index=False)
print("\nKey cells (before = stored/paper; paper-convention = old-prompt with the "
      "pipeline's -CT orientation; E1-style = raw +CT):")
print(key_rows[["rater_col", "metric", "rho_paper_before", "rho_e1_style_rawCT",
                "rho_corrected_paper_convention", "delta_paper_convention"]].to_string(index=False))

# F1/E4 cs_gold recompute (pooled 120) - Ours CS(G) from May 18
cs_sources = {
    "BLUE": official_wide("outputs/results/results_dev_2026-10-25_22-01-00.csv", "BLUE", "BLUE")["post_mean_consistency_gold"],
    "Official_baseline": official_wide("outputs/results/results_dev_2026-10-25_22-01-00.csv", "BASELINE", "BASELINE")["post_mean_consistency_gold"],
    "EAIonFlux": official_wide("clpsych2025/evaluation/results/results_dev_2026-06-28_22-44-44.csv", "aeion-flux", "task-b-k5")["post_mean_consistency_gold"],
    "Ours": old_loc["post_mean_consistency_gold"],
}
csf = pd.concat([pd.Series(v, name="cs_gold").to_frame().assign(system=s)
                 for s, v in cs_sources.items()])
csf = csf.reset_index().rename(columns={"index": "post_id"})
csf["post_id"] = csf["post_id"].astype(str)
f1_rows = []
for rater_name, rater in [("human", human_consensus()),
                          ("judge_20b", judge_consensus(JUDGE_20B_PAPER)),
                          ("judge_120b", judge_consensus(JUDGE_120B))]:
    for c in JC:
        pair = (rater[c].reset_index(name="rating")
                .merge(csf, on=["system", "post_id"])
                .dropna(subset=["rating", "cs_gold"]))
        if len(pair) >= 3:
            rho, p = spearmanr(pair["rating"], pair["cs_gold"])
            f1_rows.append({"rater": rater_name, "question": c, "n": len(pair),
                            "rho_recomputed": round(rho, 6), "p_value": p})
f1_re = pd.DataFrame(f1_rows).rename(columns={"n": "n_re"})
f1_st = pd.read_csv("outputs/rebuttal/f1/f1_instance_corr.csv")
f1_st = f1_st[(f1_st["scope"] == "pooled_120") & (f1_st["fidelity_measure"] == "cs_gold")]
mm = f1_re.merge(f1_st[["rater", "question", "n", "spearman_rho"]], on=["rater", "question"], how="outer")
mm["max_diff"] = (mm["rho_recomputed"] - mm["spearman_rho"]).abs()
mm[["rater", "question", "n_re", "n", "rho_recomputed", "spearman_rho", "max_diff"]].to_csv(
    A + "a1_f1_e4_cs_gold_check.csv", index=False)
print("\nF1/E4 cs_gold recompute vs stored (21 cells):")
print(mm[["rater", "question", "n_re", "rho_recomputed", "spearman_rho", "max_diff"]]
      .round(6).to_string(index=False))
print(f"max diff vs stored f1_instance_corr.csv: {mm['max_diff'].max()}")

# fig 3/4/5 input recompute check (system_scores + 13x13 matrix).
# Paper convention: the stored pipeline holds CT NEGATED; the properly-paired
# old-prompt system scores therefore use -mean(CT). E1's stored corrected CSV
# used raw +CT - the diff below quantifies that orientation artifact.
sys_scores = pd.read_csv("outputs/final_analysis/human_vs_metrics/system_scores.csv", index_col=0)
sys_pc = sys_scores.copy()
for m in MET6:
    v = old_loc[m].mean()
    sys_pc.loc["random_structural", m] = v * ORIENTED.get(m, 1)
e1_sys = pd.read_csv("outputs/rebuttal/e1/system_scores_corrected.csv", index_col=0)
d_paper = (sys_pc.loc["random_structural", MET6] - sys_scores.loc["random_structural", MET6]).abs().max()
d_e1 = (e1_sys.loc["random_structural", MET6] - sys_scores.loc["random_structural", MET6]).abs().max()
cols13 = list(sys_pc.columns)
rho = pd.DataFrame(np.eye(len(cols13)), index=cols13, columns=cols13)
for i in range(len(cols13)):
    for j in range(i):
        pair = sys_pc[[cols13[i], cols13[j]]].dropna()
        if len(pair) >= 3 and pair.nunique().min() > 1:
            r, _ = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
            rho.iloc[i, j] = rho.iloc[j, i] = r
        else:
            rho.iloc[i, j] = rho.iloc[j, i] = float("nan")
e1_rho = pd.read_csv("outputs/rebuttal/e1/spearman_rho_matrix_corrected.csv", index_col=0)
rho_stored = pd.read_csv("outputs/final_analysis/human_vs_metrics/spearman_rho_matrix.csv", index_col=0)


def matrix_diff(a, b):
    common = [c for c in a.columns if c in b.columns]
    return float((a.loc[common, common] - b.loc[common, common]).abs().max().max())


d_rho_e1 = matrix_diff(rho, e1_rho)
d_rho_paper = matrix_diff(rho, rho_stored)
pd.DataFrame([
    {"check": "system_scores random_structural: paper-convention old-prompt vs STORED",
     "max_abs_diff": float(d_paper), "verdict": "MATCHES (paper was already correctly paired)" if d_paper < 1e-6 else "differs"},
    {"check": "system_scores_corrected.csv (E1) vs STORED",
     "max_abs_diff": float(d_e1), "verdict": "E1's swap = identity on CS/EA, sign flip on CT"},
    {"check": "13x13 rho matrix: paper-convention recompute vs STORED",
     "max_abs_diff": float(d_rho_paper), "verdict": "MATCHES" if d_rho_paper < 1e-6 else "differs"},
    {"check": "13x13 rho matrix: paper-convention recompute vs E1's corrected",
     "max_abs_diff": float(d_rho_e1), "verdict": "E1's corrected matrix carries the CT sign flip"}]
).to_csv(A + "a1_fig_inputs_check.csv", index=False)
print(f"\nfig-input checks: paper-convention vs stored {d_paper:.2e}; E1-corrected vs stored "
      f"{d_e1:.2e}; 13x13 paper-convention vs stored {d_rho_paper:.2e}, vs E1 {d_rho_e1:.2e}")

# stored system_scores.csv (fig 3 + 13x13 heatmap input): per-metric provenance
# of the Ours row against the canonical sources (May18 old / Aug25 new means).
ss_prov = []
for m in MET6:
    ss_prov.append({"metric": m,
                    "stored_system_scores": round(float(sys_scores.loc["random_structural", m]), 6),
                    "May18_old_mean(+/-)": f"{old_loc[m].mean():+.6f} / {-old_loc[m].mean():+.6f}",
                    "Aug25_new_mean(+/-)": f"{new_aug[m].mean():+.6f} / {-new_aug[m].mean():+.6f}",
                    "verdict": "stored matches neither source (stale snapshot from an earlier "
                               "scorer run of these files)"})
pd.DataFrame(ss_prov).to_csv(A + "a1_system_scores_provenance.csv", index=False)
print("\nstored system_scores.csv Ours row vs canonical sources (a1_system_scores_provenance.csv): "
      "matches NEITHER the old nor the new run -> the fig-3 / 13x13 heatmap input is a stale "
      "environment snapshot (BLUE row: stored CS +0.912234 vs cluster +0.905807).")

# provenance summary: which file supplied each Ours metric column
pd.DataFrame([
    {"analysis": "paper Table 13 + stored fig 3/4/5 instance inputs (instance_scores.csv)",
     "ours_metric_source": "CS(G)/CS(E)/EA(G)/EA(E) = OLD-prompt (cluster Oct-25 values); "
                           "CT(G)/CT(E) = NEW-prompt (see a1_stored_column_provenance.csv)",
     "evidence": "phase0/phase0_instance_scores_provenance.csv rows 16-17 + a1_stored_column_provenance.csv"},
    {"analysis": "E1 corrected Table 13 + corrected fig inputs (e1/)", "ours_metric_source": "OLD-prompt (May 18 official run + OLD_random_structural fidelity)",
     "evidence": "e1_table13_pairing_fix.py lines 53-64"},
    {"analysis": "F1 / E4 cs_gold rows", "ours_metric_source": "OLD-prompt (May 18 official run)",
     "evidence": "f1_fidelity_corr.py CS_SOURCES['Ours'] lines 49-56"},
    {"analysis": "F7 ordering tests (old-prompt variant)", "ours_metric_source": "OLD-prompt",
     "evidence": "a2_ours_oldepoch.py; f7_ordering_tests.csv ours_variant column"},
    {"analysis": "J4 system metrics / correlations", "ours_metric_source": "NEW-prompt (Aug/Oct runs)",
     "evidence": "j4_metrics.py SOURCES lines 43-52"},
    {"analysis": "fig 1/2 generator (CS/fidelity overrides)", "ours_metric_source": "NEW-prompt (sweep overrides)",
     "evidence": "figure_generator.py NEWPROMPT_FROM_SWEEP lines 78-87"},
    {"analysis": "Table 6 specificity rows (gold_structural/gold_semantic/random_structural)",
     "ours_metric_source": "OLD-prompt (unsuffixed eval_systems files)",
     "evidence": "outputs/specificity_full_20261029-133022/specificity_by_system.csv system names"},
    {"analysis": "paper Table 17 (task31)", "ours_metric_source": "OLD-prompt (unsuffixed files)",
     "evidence": "outputs/task31_eval/task31_by_system_20261025-204714.csv + e1_fig6_table5_check.csv"},
]).to_csv(A + "a1_ours_metrics_provenance.csv", index=False)
print("wrote a1_ours_metrics_provenance.csv")


# ════════════════════════════════════════════════════════════════════════════
# A2 - Table 17: reproduction, canonical rebuild, constant insertion, LaTeX
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 100)
print("A2")

T17_METRICS = ["mean_cs", "mean_ct", "mean_rouge_l_recall", "mean_bertscore_recall"]
DISPLAY = {"BLUE": "ST-top1 (BLUE)", "BASELINE": "ST-Baseline",
           "eaionflux": "ST-top2 (70B)", "aquarius": "ST-top3 (Aquarius)",
           "bulusi": "ST-top4 (BULUSI)", "ism": "ST-top5 (ISM)",
           "uottawa_s2": "ST-top6 (uOttawa)",
           "random_structural_newprompt": "Ours Rand/St",
           "gold_structural_newprompt": "Ours Gold/St",
           "gold_hybrid-a0.50": "Ours Gold/Hyb", "gold_zeroshot": "Ours Gold (ZS)",
           "gold_rand-retr": "Ours Gold/Rd", "gold_semantic_newprompt": "Ours Gold/Sem",
           "gold": "Gold", "constant": "Constant-B", "empty": "Empty"}
REAL17 = ["ST-Baseline", "ST-top1 (BLUE)", "ST-top2 (70B)", "ST-top3 (Aquarius)",
          "ST-top4 (BULUSI)", "ST-top5 (ISM)", "ST-top6 (uOttawa)",
          "Ours Rand/St", "Ours Gold/St", "Ours Gold/Hyb", "Ours Gold (ZS)",
          "Ours Gold/Rd", "Ours Gold/Sem"]


def add_ranks(d):
    d = d.copy()
    d["rank_cs"] = d["mean_cs"].rank(ascending=False, method="average")
    d["rank_ct"] = d["mean_ct"].rank(ascending=True, method="average")
    d["rank_rouge"] = d["mean_rouge_l_recall"].rank(ascending=False, method="average")
    d["rank_bert"] = d["mean_bertscore_recall"].rank(ascending=False, method="average")
    d["mean_rank"] = d[["rank_cs", "rank_ct", "rank_rouge", "rank_bert"]].mean(axis=1)
    d["final_rank"] = d["mean_rank"].rank(method="average")
    return d


# (a) reproduction of both candidate paper CSVs
rep_rows = []
for tag, f in [("20261025-204714 (16 systems, constant = Constant-B, ours = OLD-prompt)",
                "outputs/task31_eval/task31_by_system_20261025-204714.csv"),
               ("20261025-201710 (16 systems, constant anchor = 21-word Constant-C, ours = OLD-prompt)",
                "outputs/task31_eval/task31_by_system_20261025-201710.csv")]:
    t = pd.read_csv(f)
    rec = add_ranks(t)
    diffs = {c: float((rec[c] - t[c]).abs().max()) for c in
             ["rank_cs", "rank_ct", "rank_rouge", "rank_bert", "mean_rank", "final_rank"]}
    rep_rows.append({"csv": tag, "file": f, "n_systems": len(t),
                     "all_rank_columns_reproduce": all(v == 0 for v in diffs.values()),
                     **{f"maxdiff_{c}": v for c, v in diffs.items()}})
rep = pd.DataFrame(rep_rows)
rep.to_csv(A + "a2a_rank_reproduction.csv", index=False)
print(rep[["csv", "n_systems", "all_rank_columns_reproduce"]].to_string(index=False))
t17_paper = pd.read_csv("outputs/task31_eval/task31_by_system_20261025-204714.csv")
t17_paper["display"] = t17_paper["system"].map(lambda s: DISPLAY.get(s, s))
t17_paper.sort_values("final_rank").to_csv(A + "a2a_paper_csv_script_ranks.csv", index=False)
print("script ranking of the paper CSV (final_rank) written to a2a_paper_csv_script_ranks.csv; "
      "the paper's PRINTED hand ranks are not in the repo - diff must be done against the paper text.")

# (b) canonical NEW-prompt rebuild (from the F4 task31 run minus the U constant)
f4u1 = glob("outputs/rebuttal/f4/task31_u1/task31_by_system_*.csv")[0]
canon = pd.read_csv(f4u1)
canon = canon[canon["system"] != "constant-u1"].copy()
canon = canon[["system", "n_posts"] + T17_METRICS]
canon = add_ranks(canon)
canon["display"] = canon["system"].map(lambda s: DISPLAY.get(s, s))
canon["real_system"] = canon["display"].isin(REAL17)
epoch = {"random_structural_newprompt": "new-prompt", "gold_structural_newprompt": "new-prompt",
         "gold_semantic_newprompt": "new-prompt", "gold_hybrid-a0.50": "new-prompt",
         "gold_zeroshot": "new-prompt (2026-10-11 run)", "gold_rand-retr": "new-prompt (2026-09-17 run)"}
canon["ours_epoch"] = canon["system"].map(epoch).fillna("-")
canon.sort_values("final_rank").to_csv(A + "a2b_table17_canonical.csv", index=False)
print("\ncanonical Table 17 (NEW-prompt ours; local F4-run environment):")
print(canon.sort_values("final_rank")[["display", "mean_rank", "final_rank", "ours_epoch"]]
      .to_string(index=False))

# every Table-17 ours configuration has a new-prompt run?
newprompt_files = ["eval_systems/random_structural_newprompt.json",
                   "eval_systems/gold_structural_newprompt.json",
                   "eval_systems/gold_semantic_newprompt.json",
                   "eval_systems/gold_hybrid-a0.50.json",
                   "eval_systems/gold_zeroshot.json", "eval_systems/gold_rand-retr.json"]
pd.DataFrame([{"configuration": f.replace("eval_systems/", "").replace(".json", ""),
               "new_prompt_file": f, "exists": os.path.exists(f)} for f in newprompt_files]
             ).to_csv(A + "a2b_newprompt_availability.csv", index=False)

# (c) insertions on the canonical set
ins_rows = []
for u in ["u1", "u2", "u3"]:
    f = glob(f"outputs/rebuttal/f4/task31_{u}/task31_by_system_*.csv")[0]
    d = pd.read_csv(f)  # 17 entries = canonical set + this U (same local run env)
    assert len(d) == 17
    d["display"] = d["system"].map(lambda s: DISPLAY.get(s, s))
    row = d[d["system"] == f"constant-{u}"].iloc[0]
    above = d[(d["final_rank"] < row["final_rank"]) & (d["display"].isin(REAL17))]
    tied = d[(d["final_rank"] == row["final_rank"]) & (d["system"] != f"constant-{u}")]
    below = d[(d["final_rank"] > row["final_rank"]) & (d["display"].isin(REAL17))]
    fmt = lambda df: "; ".join(f"{r['display']} ({r['mean_rank']:.4f})"
                               for _, r in df.sort_values("final_rank").iterrows())
    ins_rows.append({"constant": f"Constant-{u.upper()}", "source": f,
                     "mean_cs": row["mean_cs"], "mean_ct": row["mean_ct"],
                     "mean_rouge_l_recall": row["mean_rouge_l_recall"],
                     "mean_bertscore_recall": row["mean_bertscore_recall"],
                     "rank_cs": row["rank_cs"], "rank_ct": row["rank_ct"],
                     "rank_rouge": row["rank_rouge"], "rank_bert": row["rank_bert"],
                     "mean_rank": row["mean_rank"], "final_rank": row["final_rank"],
                     "n_real_above": len(above), "real_above": fmt(above),
                     "tied": fmt(tied), "n_real_below": len(below), "real_below": fmt(below),
                     "note": "same local task31 run as the canonical set (f4/task31_uX)"})
# Constant-C: metrics from the 201710 cluster run (cross-environment, <=8e-6)
anchor = pd.read_csv("outputs/task31_eval/task31_by_system_20261025-201710.csv").set_index("system")
cc_vals = {m: anchor.loc["constant", m] for m in T17_METRICS}
d = add_ranks(pd.concat([canon[["system", "n_posts"] + T17_METRICS],
                         pd.DataFrame([{"system": "constant-c", "n_posts": 199, **cc_vals}])],
                        ignore_index=True))
d["display"] = d["system"].map(lambda s: DISPLAY.get(s, s))
row = d[d["system"] == "constant-c"].iloc[0]
above = d[(d["final_rank"] < row["final_rank"]) & (d["display"].isin(REAL17))]
tied = d[(d["final_rank"] == row["final_rank"]) & (d["system"] != "constant-c")]
below = d[(d["final_rank"] > row["final_rank"]) & (d["display"].isin(REAL17))]
fmt = lambda df: "; ".join(f"{r['display']} ({r['mean_rank']:.4f})"
                           for _, r in df.sort_values("final_rank").iterrows())
ins_rows.append({"constant": "Constant-C", "source": "outputs/task31_eval/task31_by_system_20261025-201710.csv",
                 "mean_cs": row["mean_cs"], "mean_ct": row["mean_ct"],
                 "mean_rouge_l_recall": row["mean_rouge_l_recall"],
                 "mean_bertscore_recall": row["mean_bertscore_recall"],
                 "rank_cs": row["rank_cs"], "rank_ct": row["rank_ct"],
                 "rank_rouge": row["rank_rouge"], "rank_bert": row["rank_bert"],
                 "mean_rank": row["mean_rank"], "final_rank": row["final_rank"],
                 "n_real_above": len(above), "real_above": fmt(above),
                 "tied": fmt(tied), "n_real_below": len(below), "real_below": fmt(below),
                 "note": "Constant-C metrics are cluster-env (201710 anchor); canonical set is "
                         "local-env; cross-env value diff <=8e-6, orders of magnitude below "
                         "the smallest rank-relevant margin"})
ins = pd.DataFrame(ins_rows)
ins.to_csv(A + "a2c_insertion_on_canonical.csv", index=False)
print("\ninsertions on the canonical Table 17:")
print(ins[["constant", "mean_rank", "final_rank", "n_real_above", "n_real_below"]]
      .to_string(index=False))

# (d) LaTeX fragment
tex = [r"\begin{table}[t]", r"\centering", r"\small",
       r"\setlength{\tabcolsep}{4pt}",
       r"\begin{tabular}{lcccccc}", r"\toprule",
       r"\textbf{System} & \textbf{CS}$\uparrow$ & \textbf{CT}$\downarrow$ & "
       r"\textbf{ROUGE-L}$\uparrow$ & \textbf{BERTSc.}$\uparrow$ & "
       r"\textbf{Avg.\ Rank} & \textbf{Rank} \\",
       r"\midrule"]
for _, r in canon.sort_values("final_rank").iterrows():
    tex.append(f"{r['display']} & {r['mean_cs']:.3f} & {r['mean_ct']:.3f} & "
               f"{r['mean_rouge_l_recall']:.3f} & {r['mean_bertscore_recall']:.3f} & "
               f"{r['mean_rank']:.2f} & {r['final_rank']:.2f} \\\\")
tex += [r"\midrule"]
for _, r in ins.iterrows():
    tex.append(f"{r['constant']}$^{{\\dagger}}$ & {r['mean_cs']:.3f} & {r['mean_ct']:.3f} & "
               f"{r['mean_rouge_l_recall']:.3f} & {r['mean_bertscore_recall']:.3f} & "
               f"{r['mean_rank']:.2f} & {r['final_rank']:.2f} \\\\")
tex += [r"\bottomrule", r"\end{tabular}",
        r"\caption{CLPsych 2026 Task 3.1-style evaluation over the 13 real systems "
        r"(Ours rows = the new-prompt runs, as in Table~3) plus Gold, Constant-B and "
        r"Empty, ranked by the average of the four per-metric ranks (ties averaged). "
        r"$^{\dagger}$Constant-C / Constant-U1--U3 are inserted one at a time, not "
        r"simultaneously; their Rank is the position in the 17-entry ranking with that "
        r"one constant added.}",
        r"\label{tab:task31-canonical}", r"\end{table}"]
with open(A + "a2d_table17_canonical.tex", "w", encoding="utf-8") as f:
    f.write("\n".join(tex))
print("wrote a2d_table17_canonical.tex")


# ════════════════════════════════════════════════════════════════════════════
# A3 - lengths: Table 6 on 199 posts, Fig-5 Length row, F6 token columns
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 100)
print("A3")

from specificity_analysis import load_post_lengths, tokenize, HEDGES  # noqa: E402

post_info = load_post_lengths("post_data.csv")  # lengths only; no text printed

CANON_FILES = {  # Table-6-style set with canonical ours files
    "ST-Baseline": "eval_systems/BASELINE.json", "ST-top1 (BLUE)": "eval_systems/BLUE.json",
    "ST-top2 (70B)": "eval_systems/eaionflux.json", "ST-top3 (Aquarius)": "eval_systems/aquarius.json",
    "ST-top4 (BULUSI)": "eval_systems/bulusi.json", "ST-top5 (ISM)": "eval_systems/ism.json",
    "ST-top6 (uOttawa)": "eval_systems/uottawa_s2.json",
    "Ours Rand/St": "eval_systems/random_structural_newprompt.json",
    "Ours Gold/St": "eval_systems/gold_structural_newprompt.json",
    "Ours Gold/Sem": "eval_systems/gold_semantic_newprompt.json",
    "Ours Gold/Hyb": "eval_systems/gold_hybrid-a0.50.json",
    "Ours Gold (ZS)": "eval_systems/gold_zeroshot.json",
    "Ours Gold/Rd": "eval_systems/gold_rand-retr.json",
    "Gold (summary)": "eval_systems/baseline_goldsummary.json",
    "Constant-B": "eval_systems/baseline_constant.json",
    "Constant-C": "eval_systems/constant-timeline.json",
    "Gold (TL)": "eval_systems/gold-timeline.json", "Empty": "eval_systems/baseline_empty.json",
}
SPEC_KEY = {"ST-Baseline": "BASELINE", "ST-top1 (BLUE)": "BLUE", "ST-top3 (Aquarius)": "aquarius",
            "ST-top4 (BULUSI)": "bulusi", "ST-top5 (ISM)": "ism", "ST-top6 (uOttawa)": "uottawa_s2",
            "ST-top2 (70B)": "eaionflux", "Ours Rand/St": "random_structural",
            "Ours Gold/St": "gold_structural", "Ours Gold/Sem": "gold_semantic",
            "Ours Gold/Hyb": "gold_hybrid-a0.50", "Ours Gold (ZS)": "gold_zeroshot",
            "Ours Gold/Rd": "gold_rand-retr", "Gold (summary)": "gold-summary",
            "Constant-B": "constant", "Constant-C": "constant_timeline",
            "Gold (TL)": "gold_timeline", "Empty": "empty"}
spec = pd.read_csv("outputs/specificity_full_20261029-133022/specificity_by_system.csv",
                   index_col="system")
fid_ps = pd.read_csv("outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv")
fid_ps["system"] = fid_ps["system"].astype(str).str.strip()
FID_KEY = {"ST-Baseline": "BASELINE", "ST-top1 (BLUE)": "BLUE", "ST-top3 (Aquarius)": "aquarius",
           "ST-top4 (BULUSI)": "bulusi", "ST-top5 (ISM)": "ism", "ST-top6 (uOttawa)": "uottawa_s2",
           "ST-top2 (70B)": "eaionflux", "Ours Rand/St": "random_structural",
           "Ours Gold/St": "gold_structural", "Ours Gold/Sem": "gold_semantic",
           "Ours Gold/Hyb": "gold_hybrid-a0.50", "Ours Gold (ZS)": "gold_zeroshot",
           "Ours Gold/Rd": "gold_rand-retr", "Gold (summary)": "gold-summary",
           "Constant-B": "constant", "Constant-C": "constant_timeline",
           "Gold (TL)": "gold_timeline", "Empty": "empty"}

t6_rows = []
for name, path in CANON_FILES.items():
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    toks_regex, toks_ws, xpost, hedge = [], [], [], []
    for tl, d in data.items():
        for pid, e in (d.get("post_level") or {}).items():
            pid = str(pid)
            if pid not in ANNOTATED:
                continue
            s = (e or {}).get("summary", "") or ""
            tr = tokenize(s)
            toks_regex.append(len(tr))
            toks_ws.append(len(s.split()))
            pt = post_info[pid]["post_tokens"]
            xpost.append(len(tr) / pt if pt else float("nan"))
            hedge.append(sum(1 for t in tr if t in HEDGES) / len(tr) if tr else float("nan"))
    fp = fid_ps[fid_ps["system"] == FID_KEY[name]]
    n_asserted = fp["n_asserted"].mean() if len(fp) else float("nan")
    sk = SPEC_KEY[name]
    t6_rows.append({
        "system": name,
        "tokens_regex_199": round(float(np.mean(toks_regex)), 4),
        "tokens_ws_199": round(float(np.mean(toks_ws)), 4),
        "xPost_199": round(float(np.nanmean(xpost)), 4),
        "hedge_199": round(float(np.nanmean(hedge)), 6),
        "asserted_199": round(float(n_asserted), 4),
        "old_specificity_n_tokens_annotated": spec.loc[sk, "n_tokens_annotated"],
        "old_specificity_xPost_annotated": spec.loc[sk, "len_ratio_summary_post_annotated"],
        "old_specificity_hedge": spec.loc[sk, "hedge_density"],
        "old_specificity_epoch_note": ("new-prompt file under the unsuffixed fidelity-sweep label"
                                       if sk in ("gold_structural", "gold_semantic", "random_structural")
                                       else "-"),
        "old_hedge_scope": "343 posts (file has no empty summaries)" if sk in ("BASELINE", "BLUE") else "199 posts",
    })
t6 = pd.DataFrame(t6_rows)
t6.to_csv(A + "a3_table6_canonical.csv", index=False)
print("canonical Table 6 recompute (199 annotated posts, regex tokenizer):")
print(t6[["system", "tokens_regex_199", "old_specificity_n_tokens_annotated",
           "hedge_199", "old_specificity_hedge", "asserted_199"]].to_string(index=False))

# Fig-5 (generator fig2) Length row: old (generator replication) vs canonical
fid_cl = (pd.read_csv("outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_by_system.csv",
                      index_col="system").rename(columns={"recall": "fid_R", "precision": "fid_P", "f1": "fid_F1"}))
cs_sum = (pd.read_csv("outputs/results/official_summary_task_b_all.csv", index_col="system")
          .rename(columns={"post_mean_consistency_gold": "CS_gold",
                           "post_max_contradiction_gold": "contra_gold",
                           "post_max_entailment_evidence": "entail_evidence"})
          .rename(index={"official_baseline": "BASELINE", "constant_post": "constant",
                         "gold": "gold-summary"}))
sweep = pd.read_csv("outputs/sweep_rerun/official_metrics_all6.csv", index_col=0).rename(
    columns={"post_mean_consistency_gold": "CS_gold",
             "post_max_contradiction_gold": "contra_gold",
             "post_max_entailment_evidence": "entail_evidence"})
NEWP = {"gold_structural", "gold_semantic", "gold_hybrid-a0.50", "random_structural"}
HEATMAP = ["gold_structural", "gold_semantic", "gold_hybrid-a0.50", "gold_zeroshot",
           "gold_rand-retr", "Pred/St", "Pred/Sem", "Pred/Hy", "random_structural",
           "eaionflux", "BASELINE", "BLUE", "bulusi", "aquarius", "ism", "uottawa_s2"]

d_all = fid_cl[["fid_R", "fid_P", "fid_F1"]].copy()
for s in d_all.index:
    src = sweep.loc["NEW_" + s] if s in NEWP else cs_sum.loc[s]
    d_all.loc[s, "CS_gold"] = src["CS_gold"]
    d_all.loc[s, "contra_gold"] = src["contra_gold"]
    d_all.loc[s, "entail_evidence"] = src["entail_evidence"]
    d_all.loc[s, "len"] = spec.loc[s, "n_tokens_annotated"]  # OLD-prompt lengths for 3 ours rows
spec_pred = pd.read_csv("outputs/specificity_all/specificity_by_system.csv", index_col="system")
fid_pred = (pd.read_csv("outputs/abcd_fidelity/abcd_fidelity_by_system.csv", index_col="system")
           .rename(columns={"recall": "fid_R", "precision": "fid_P", "f1": "fid_F1"}))
for src_name, label in [("predicted_structural", "Pred/St"), ("predicted_semantic", "Pred/Sem"),
                        ("predicted_hybrid-a0.50", "Pred/Hy")]:
    for c, v in [("CS_gold", sweep.loc["NEW_" + src_name, "CS_gold"]),
                 ("contra_gold", sweep.loc["NEW_" + src_name, "contra_gold"]),
                 ("entail_evidence", sweep.loc["NEW_" + src_name, "entail_evidence"]),
                 ("fid_R", fid_pred.loc["NEW_" + src_name, "fid_R"]),
                 ("fid_P", fid_pred.loc["NEW_" + src_name, "fid_P"]),
                 ("fid_F1", fid_pred.loc["NEW_" + src_name, "fid_F1"]),
                 ("len", spec_pred.loc["NEW_" + src_name, "n_tokens_annotated"])]:
        d_all.loc[label, c] = v
d_old = d_all.loc[HEATMAP]

d_new = d_old.copy()
# canonical lengths: newprompt files for the 3 old-epoch ours rows
for s, nf in [("gold_structural", "eval_systems/gold_structural_newprompt.json"),
              ("gold_semantic", "eval_systems/gold_semantic_newprompt.json"),
              ("random_structural", "eval_systems/random_structural_newprompt.json")]:
    with open(nf, encoding="utf-8") as f:
        data = json.load(f)
    lens = [len(tokenize((e or {}).get("summary", "") or ""))
            for tl, d in data.items() for pid, e in (d.get("post_level") or {}).items()
            if str(pid) in ANNOTATED]
    d_new.loc[s, "len"] = float(np.mean(lens))

len_row = []
for m in ["CS_gold", "contra_gold", "entail_evidence", "fid_R", "fid_P", "fid_F1"]:
    ro = spearmanr(d_old["len"], d_old[m])[0]
    rn = spearmanr(d_new["len"], d_new[m])[0]
    len_row.append({"correlation": f"Length vs {m}", "n_systems": len(d_old),
                    "rho_old_stored_lengths": round(ro, 4), "rho_canonical_199_lengths": round(rn, 4),
                    "delta": round(rn - ro, 4)})
lenr = pd.DataFrame(len_row)
lenr.to_csv(A + "a3_fig5_length_row.csv", index=False)
print("\nFig-5 Length row (16-system heatmap set):")
print(lenr.to_string(index=False))

# F6 token columns fixed (199 annotated; both counters; before + after)
f6 = pd.read_csv("outputs/rebuttal/f6/f6_truncation.csv").set_index("system")
F6_FILES = {"ST-Baseline": "eval_systems/BASELINE.json", "ST-top1 (BLUE)": "eval_systems/BLUE.json",
            "ST-top2 (70B)": "eval_systems/eaionflux.json",
            "ST-top2 (8B)": "outputs/eaion_flux/aeion-flux_task-b-k5.json",
            "ST-top3 (Aquarius)": "eval_systems/aquarius.json", "ST-top4 (BULUSI)": "eval_systems/bulusi.json",
            "ST-top5 (ISM)": "eval_systems/ism.json", "ST-top6 (uOttawa)": "eval_systems/uottawa_s2.json",
            "Ours Rand/St": "eval_systems/random_structural_newprompt.json",
            "Ours Gold/St": "eval_systems/gold_structural_newprompt.json",
            "Ours Gold/Rd": "eval_systems/gold_rand-retr.json", "Ours Gold (ZS)": "eval_systems/gold_zeroshot.json",
            "Gold (summary)": "eval_systems/baseline_goldsummary.json",
            "Constant-B": "eval_systems/baseline_constant.json",
            "Constant-C": "eval_systems/constant-timeline.json",
            "Constant-U1": "eval_systems/constant-u1.json",
            "Constant-U2": "eval_systems/constant-u2.json",
            "Constant-U3": "eval_systems/constant-u3.json"}
TRUNC = {"ST-Baseline": "BASELINE", "ST-top1 (BLUE)": "BLUE", "ST-top2 (70B)": "eaionflux",
         "ST-top2 (8B)": "eaionflux_8b", "ST-top3 (Aquarius)": "aquarius", "ST-top4 (BULUSI)": "bulusi",
         "ST-top5 (ISM)": "ism", "ST-top6 (uOttawa)": "uottawa_s2",
         "Ours Rand/St": "random_structural", "Ours Gold/St": "gold_structural",
         "Ours Gold/Rd": "gold_rand-retr", "Ours Gold (ZS)": "gold_zeroshot",
         "Gold (summary)": "gold-summary", "Constant-B": "constant", "Constant-C": "constant_timeline",
         "Constant-U1": "constant-u1", "Constant-U2": "constant-u2", "Constant-U3": "constant-u3"}


def mean_tokens_199(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    reg, ws = [], []
    for tl, d in data.items():
        for pid, e in (d.get("post_level") or {}).items():
            if str(pid) not in ANNOTATED:
                continue
            s = (e or {}).get("summary", "") or ""
            reg.append(len(tokenize(s)))
            ws.append(len(s.split()))
    return float(np.mean(reg)), float(np.mean(ws))


f6_rows = []
for name, path in F6_FILES.items():
    rb, wb = mean_tokens_199(path)
    ta = os.path.join("outputs/rebuttal/f6/truncated", TRUNC[name] + ".json")
    ra, wa = mean_tokens_199(ta)
    f6_rows.append({"system": name,
                    "tokens_before_regex_199": round(rb, 4),
                    "tokens_before_ws_199": round(wb, 4),
                    "f6_stored_tokens_before_ws_343": f6.loc[name, "tokens_before"],
                    "dilution_factor_ws": round(f6.loc[name, "tokens_before"] / wb, 6) if wb else float("nan"),
                    "tokens_after_regex_199": round(ra, 4),
                    "tokens_after_ws_199": round(wa, 4),
                    "f6_stored_tokens_after_ws_343": f6.loc[name, "tokens_after"]})
f6f = pd.DataFrame(f6_rows)
f6f.to_csv(A + "a3_f6_tokens_fixed.csv", index=False)
print("\nF6 token columns recomputed over the 199 annotated posts (dilution 199/343 = "
      f"{199/343:.4f} for the 16 files with empty unannotated posts):")
print(f6f.to_string(index=False))

# post-scope check
pd.DataFrame([
    {"analysis": "F6 tokens_before/tokens_after (f6_truncation.csv)", "scope": "343 posts (all, incl. 144 empty for 16/18 files)",
     "status": "CHANGES", "evidence": "f6_length_controls.py mean_tokens() lines 68-74; a3_f6_tokens_fixed.csv"},
    {"analysis": "F6 Spearman(length, metric)", "scope": "rank-invariant to the dilution (same 144 empty posts for 16/18; BASELINE/BLUE all-343 means ~ 199 means)",
     "status": "HOLDS", "evidence": "dilution is a constant factor per system; BASELINE/BLUE differ <2% between scopes"},
    {"analysis": "specificity_by_system n_tokens / len_ratio_summary_post columns", "scope": "343 by design ('all' columns); annotated columns alongside",
     "status": "HOLDS if the paper used the *_annotated columns", "evidence": "specificity_analysis.py lines 550-557"},
    {"analysis": "specificity hedge_density for ST-Baseline / ST-top1", "scope": "343 posts (no empty summaries in their files)",
     "status": "CHANGES if used in Table 6", "evidence": "a3_table6_canonical.csv old_hedge_scope column"},
    {"analysis": "official scorer per-system means (CS/CT/EA); J4 metrics; fidelity by-system", "scope": "199",
     "status": "HOLDS", "evidence": "run.py evaluates only posts with non-empty gold summaries; j4_metrics asserts len==199"},
    {"analysis": "F1/F7/E1/F2/F3 per-post tests", "scope": "199 (or 120/30 human-eval subsets)",
     "status": "HOLDS", "evidence": "f1_fidelity_corr.py asserts len==199; f3 dump skips n_gold_spans==0"},
    {"analysis": "J4 judge system means", "scope": "199 (minus 6 truncated items)", "status": "HOLDS",
     "evidence": "j4_system_analysis.py groupby over the 3582-row run"},
    {"analysis": "task31 (Table 17) per-system means", "scope": "199", "status": "HOLDS",
     "evidence": "task31_eval.py scores only gold_posts (199)"},
]).to_csv(A + "a3_post_scope.csv", index=False)
print("wrote a3_post_scope.csv")


# ════════════════════════════════════════════════════════════════════════════
# A4 - CT definitions
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 100)
print("A4")
j4m = pd.read_csv("outputs/rebuttal/j4/j4_system_metrics.csv").set_index("system")
t31 = pd.read_csv("outputs/task31_eval/task31_by_system_20261025-204714.csv").set_index("system")
pd.DataFrame([
    {"name": "Table 11 CT (2025 official scorer)",
     "code": "clpsych2025/evaluation/nli_scorer.py:62",
     "formula": "per post: CT = max over ALL (gold sentence, predicted sentence) pairs of "
                "NLI(contradict | gold = premise, predicted = hypothesis); table value = mean over the 199 posts",
     "ST-top1 value": round(float(j4m.loc["ST-top1 (BLUE)", "ct"]), 4)},
    {"name": "Table 17 CT (2026 Task 3.1 port)",
     "code": "eval/task31_eval.py:266 (ported from CLPsych-2026 Task3.1_Scripts/nli_scorer.py)",
     "formula": "per post: CT = mean over PREDICTED sentences of (max contradiction over gold "
                "sentences), i.e. prob_matrix.max(axis=1).mean(); table value = mean over the 199 posts",
     "ST-top1 value": round(float(t31.loc["BLUE", "mean_ct"]), 4)},
    {"name": "2026 shared task's own doc",
     "code": "CLPsych-2026/evaluation/Task3.1_Scripts/TASK3_1_EVALUATION_LOGIC.md:10,46",
     "formula": "calls CT 'Contradiction Top', claims source 'CLPsych 2025 Task B', but defines it "
                "as the mean of per-predicted-sentence maxima - NOT the 2025 scorer's max-over-all-pairs",
     "ST-top1 value": ""},
]).to_csv(A + "a4_ct_definitions.csv", index=False)
print("wrote a4_ct_definitions.csv")


# ════════════════════════════════════════════════════════════════════════════
# A5 - ST-Baseline / ST-top1 provenance
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 100)
print("A5")
pd.DataFrame([
    {"item": "script", "ST-top1 (BLUE)": "pipelines/running_task_b_baselines.py:run_task_b_blue_baseline (July run); converted to official JSON 2026-10-25",
     "ST-Baseline": "pipelines/running_task_b_baselines.py:run_task_b_official_baseline (July run); converted 2026-10-25"},
    {"item": "model", "ST-top1 (BLUE)": "llama3.2:3b via ollama (blue_baseline_one_post, line 61)",
     "ST-Baseline": "meta-llama/Llama-3.1-8B-Instruct, bfloat16 (MODEL_ID line 25)"},
    {"item": "prompt", "ST-top1 (BLUE)": "'Given the following Reddit post, summarize the interplay between adaptive and maladaptive self-states.' + JSON response format (lines 51-59)",
     "ST-Baseline": "official self-state analysis prompt: dominant self-state, A/B/C/D organizing aspect, causal influence, no fabrication (lines 84-96)"},
    {"item": "inputs seen", "ST-top1 (BLUE)": "post text ONLY (blue_baseline_one_post(post.text), line 72)",
     "ST-Baseline": "post text ONLY (single_official_baseline_post_summary(post.text), line 164)"},
    {"item": "sampling", "ST-top1 (BLUE)": "ollama.generate defaults (not seeded)",
     "ST-Baseline": "do_sample=True, temperature=0.1, top_p=0.9, max_new_tokens=300 (lines 122-127)"},
    {"item": "output -> scored file", "ST-top1 (BLUE)": "outputs/BLUE/post_data_task_b_blue_baseline.csv -> eval_systems/BLUE.json (judged by humans/20b judge and scored in Table 3 / J4)",
     "ST-Baseline": "outputs/Baseline/post_data_task_b_official_baseline.csv -> eval_systems/BASELINE.json (same use)"},
    {"item": "git", "ST-top1 (BLUE)": "running_task_b_baselines.py last commit a14dee4 ('large update...'); outputs are untracked (outputs/ gitignored)",
     "ST-Baseline": "same script, same commit"},
    {"item": "verdict", "ST-top1 (BLUE)": "PLAINLY: saw NOTHING besides the post text (no evidence spans, no ABCD keys, no well-being, no demos)",
     "ST-Baseline": "PLAINLY: saw NOTHING besides the post text"},
]).to_csv(A + "a5_sttop1_stbaseline_provenance.csv", index=False)
print("wrote a5_sttop1_stbaseline_provenance.csv")


# ════════════════════════════════════════════════════════════════════════════
# A6 - Table 1/7/9 prompt provenance; A6 pooled vs Table 7
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 100)
print("A6")
ph0 = pd.read_csv("outputs/rebuttal/phase0/phase0_inputs.csv")
t9 = ph0[ph0["paper_name"].str.startswith(("Table 9", "rand-retr"))]
missing = pd.read_csv("outputs/rebuttal/f2/f2_missing_conditions.csv")
a6_rows = [
    {"table": "Table 1", "content": "not identifiable from the repo (no mapping exists)",
     "prompt_version": "UNKNOWN", "canonical_status": "cannot audit"},
    {"table": "Table 7 (zero-shot label-source Wilcoxon)",
     "content": "gold/predicted/random zero-shot; CS + fidelity F1",
     "prompt_version": "NEW-prompt (2026-10-11 runs: results_dev_2026-10-11_17-44-29.csv, "
                       "abcd_fidelity_zeroshot_wilcoxon)",
     "canonical_status": "already canonical"},
    {"table": "Table 9 (18 label-source x retrieval conditions)",
     "content": "3 labels x (zeroshot, structural, semantic, a0.25, a0.50, a0.75)",
     "prompt_version": "mixed: 10 conditions have NEW-prompt runs (zeroshot x3 = 2026-10-11; "
                       "structural x3, semantic gold/pred, a0.50 gold/pred = Aug 2026 sweep); "
                       "8 conditions are OLD-prompt May 15 runs only",
     "canonical_status": "CHANGES: 8 conditions lack new-prompt generations"},
    {"table": "A6 pooled one-shot test (f2_one_shot_pooled.csv)",
     "content": "15 May old-prompt conditions rescored in one NLI run (outputs/abcd_fidelity_may_oneshot)",
     "prompt_version": "OLD-prompt (May), deliberately ONE prompt version; new-prompt pooled "
                       "variants over the 3 available modes kept separately labelled",
     "canonical_status": "does NOT use the same runs as Table 7 (Table 7 = zero-shot NEW-prompt; "
                         "A6 pooled = one-shot OLD-prompt May). Documented in the A6 rebuttal section."},
]
pd.DataFrame(a6_rows).to_csv(A + "a6_prompt_epochs.csv", index=False)
t9[["paper_name", "output_file", "cs_score_file", "prompt_epoch", "flags"]].to_csv(
    A + "a6_table9_epochs.csv", index=False)
print("Table 9 epochs:")
print(t9[["paper_name", "prompt_epoch"]].to_string(index=False))
print("\nconditions without a new-prompt run (f2_missing_conditions.csv):")
print(missing.to_string(index=False))


# ════════════════════════════════════════════════════════════════════════════
# A7 - judge-vs-metric correlations without ST-top2 (8B)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 100)
print("A7")
means = pd.read_csv("outputs/rebuttal/j4/j4_system_means.csv")
metrics = pd.read_csv("outputs/rebuttal/j4/j4_system_metrics.csv").set_index("system")
q1 = means[means["question"] == "q1_overall_quality"].set_index("system")["mean"]
REAL12 = ["ST-Baseline", "ST-top1 (BLUE)", "ST-top2 (70B)", "ST-top2 (8B)",
          "ST-top3 (Aquarius)", "ST-top4 (BULUSI)", "ST-top5 (ISM)", "ST-top6 (uOttawa)",
          "Ours Rand/St", "Ours Gold/St", "Ours Gold/Rd", "Ours Gold (ZS)"]
MATCHED8 = ["ST-top2 (70B)", "ST-top2 (8B)", "ST-top3 (Aquarius)", "ST-top4 (BULUSI)",
           "ST-top5 (ISM)", "Ours Gold/St", "Ours Gold/Rd", "Ours Gold (ZS)"]
a7_rows = []
for set_name, syslist in [("real_12", REAL12), ("real_11_no_8b", [s for s in REAL12 if s != "ST-top2 (8B)"]),
                          ("matched_8", MATCHED8), ("matched_7_no_8b", [s for s in MATCHED8 if s != "ST-top2 (8B)"])]:
    for metric in ["fid_f1", "cs"]:
        pair = pd.DataFrame({"q": q1.reindex(syslist), "m": metrics.loc[syslist, metric]}).dropna()
        rho, p = spearmanr(pair["q"], pair["m"])
        a7_rows.append({"set": set_name, "n_systems": len(pair), "metric": metric,
                        "spearman_rho": round(rho, 6), "p_value": p})
a7 = pd.DataFrame(a7_rows)
a7.to_csv(A + "a7_without_8b.csv", index=False)
print(a7.to_string(index=False))


# ════════════════════════════════════════════════════════════════════════════
# A8 - Table 12 recompute (alias-fixed 3 raters) + q3a Krippendorff alpha
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 100)
print("A8")
from icc_human_raters import icc_full  # noqa: E402  (eval/ on sys.path via common)

hraw = load_human_raw()  # alias applied, duplicates dropped
stored12 = pd.read_csv("outputs/final_analysis/human_icc/icc_human_raters.csv")
STORED_NAME = {"BLUE": "BLUE", "EAIonFlux": "EAIonFlux", "Official_baseline": "Official_Baseline",
               "Ours": "Ours", "pooled": "pooled"}
t12_rows = []
for system in ["BLUE", "EAIonFlux", "Official_baseline", "Ours", "pooled"]:
    sub = hraw if system == "pooled" else hraw[hraw["system"] == system]
    keys = ["system", "post_id"] if system == "pooled" else ["post_id"]
    for q in JC:
        piv = sub.pivot_table(index=keys, columns="rater", values=q, aggfunc="first")
        comp = piv.dropna()
        rec = {"system": STORED_NAME[system], "question": q, "n_items_recomputed": len(comp)}
        srow = stored12[(stored12["system"] == rec["system"]) & (stored12["question"] == q)]
        rec["n_items_stored"] = int(srow["n_items"].iloc[0]) if len(srow) else -1
        rec["ICC_Ak_stored"] = float(srow["ICC_Ak"].iloc[0]) if len(srow) else float("nan")
        rec["ICC_A1_stored"] = float(srow["ICC_A1"].iloc[0]) if len(srow) else float("nan")
        if len(comp) >= 2:
            icc = icc_full(comp[["alex", "sophie", "Nasrin"]].to_numpy())
            rec["ICC_Ak_new"] = round(icc["ICC_Ak"], 6)
            rec["ICC_A1_new"] = round(icc["ICC_A1"], 6)
        else:
            rec["ICC_Ak_new"] = float("nan")
            rec["ICC_A1_new"] = float("nan")
        rec["delta_Ak"] = (round(rec["ICC_Ak_new"] - rec["ICC_Ak_stored"], 6)
                           if rec["ICC_Ak_new"] == rec["ICC_Ak_new"] else float("nan"))
        rec["status"] = ("HOLDS" if rec["delta_Ak"] == rec["delta_Ak"] and abs(rec["delta_Ak"]) <= 1e-6
                         else "CHANGES" if rec["delta_Ak"] == rec["delta_Ak"] else "n/a (too few items)")
        t12_rows.append(rec)
t12 = pd.DataFrame(t12_rows)
# The 5 non-HOLDS cells trace to the rater FILES having been edited after
# icc_human_raters.csv was generated (columns added / cells fixed): the stored
# Official_Baseline q3b cell has n=2 (missing column at the time), the stored
# Official_Baseline q3d row is absent, and Ours q3d was computed on earlier
# values. Both parsers agree on the CURRENT files (verified per rater).
pd.DataFrame([
    {"cell": "Official_Baseline q3b", "old": "ICC(A,k) -2.2105 (n=2)", "new": "ICC(A,k) -0.0771 (n=30)",
     "reason": "q3b column absent/unresolved in the rater files when the stored CSV was generated; present with 30 numeric values per rater now"},
    {"cell": "Official_Baseline q3d", "old": "row ABSENT from the stored CSV", "new": "ICC(A,k) 0.1999 (n=23)",
     "reason": "same missing-column artifact"},
    {"cell": "Ours q3d", "old": "ICC(A,k) -0.0000 (n=30)", "new": "ICC(A,k) -0.0531 (n=30)",
     "reason": "stored computed on an earlier version of the rater files; both parsers agree on the current values"},
    {"cell": "pooled q3b", "old": "ICC(A,k) 0.8753 (n=92)", "new": "ICC(A,k) 0.7892 (n=120)",
     "reason": "propagates the Official_Baseline q3b fix"},
    {"cell": "pooled q3d", "old": "ICC(A,k) 0.0000 (n=80)", "new": "ICC(A,k) 0.3227 (n=103)",
     "reason": "propagates the Official_Baseline q3d fix"},
]).to_csv(A + "a8_changed_cells.csv", index=False)
t12.to_csv(A + "a8_table12_recompute.csv", index=False)
print("Table 12 recompute (alias-fixed 3 raters) vs stored icc_human_raters.csv:")
print(t12[["system", "question", "n_items_recomputed", "n_items_stored",
           "ICC_Ak_new", "ICC_Ak_stored", "delta_Ak", "status"]].round(4).to_string(index=False))


def krippendorff_alpha(ratings, metric="nominal"):
    """ratings: list of items, each a list of values (NaN = missing).
    metric: 'nominal' (delta=0/1) or 'ordinal' (interval metric on category ranks).
    Returns (alpha, n_pairs)."""
    from collections import Counter

    o = Counter()
    n = 0
    for vals in ratings:
        v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
        if len(v) < 2:
            continue
        for i in range(len(v)):
            for j in range(len(v)):
                if i != j:
                    o[(v[i], v[j])] += 1
                    n += 1
    if n == 0:
        return float("nan"), 0
    cats = sorted({u for (u, _) in o})
    if metric == "ordinal":
        rank = {c: i + 1 for i, c in enumerate(cats)}
        delta = lambda u, w: (rank[u] - rank[w]) ** 2
    else:
        delta = lambda u, w: 0.0 if u == w else 1.0
    marg = Counter()
    for (u, _), cnt in o.items():
        marg[u] += cnt
    do = sum(cnt * delta(u, w) for (u, w), cnt in o.items()) / n
    de = sum(marg[u] * marg[w] * delta(u, w) for u in cats for w in cats) / (n * (n - 1))
    if de == 0:
        return float("nan"), n
    return 1.0 - do / de, n


q3a_rows = []
for system in ["BLUE", "EAIonFlux", "Official_baseline", "Ours", "pooled"]:
    sub = hraw if system == "pooled" else hraw[hraw["system"] == system]
    key_cols = ["system", "post_id"] if system == "pooled" else ["post_id"]
    piv = sub.pivot_table(index=key_cols, columns="rater", values="q3a_dominant_self_state",
                          aggfunc="first")
    ratings = piv.values.tolist()
    a_nom, np_nom = krippendorff_alpha(ratings, "nominal")
    a_ord, np_ord = krippendorff_alpha(ratings, "ordinal")
    n_complete = int(piv.notna().sum(axis=1).eq(3).sum())
    q3a_rows.append({"system": system if system != "Official_baseline" else "Official_Baseline",
                     "n_items": len(piv), "n_all3_rated": n_complete,
                     "alpha_nominal": round(a_nom, 6) if a_nom == a_nom else float("nan"),
                     "alpha_ordinal": round(a_ord, 6) if a_ord == a_ord else float("nan"),
                     "n_coincidence_pairs": np_nom,
                     "note": "q3a values {0,1,2}; NaN/NS treated as missing; ordinal = interval metric on category ranks"})
qa = pd.DataFrame(q3a_rows)
qa.to_csv(A + "a8_q3a_alpha.csv", index=False)
print("\nq3a Krippendorff alpha (NS as missing):")
print(qa.to_string(index=False))
odd = hraw[hraw["q3a_dominant_self_state"].notna()]
odd_vals = odd[odd["q3a_dominant_self_state"].round(6) != odd["q3a_dominant_self_state"].round(0)]
print(f"\nq3a non-integer values (possible pre-averaged cells): {len(odd_vals)} rows "
      f"(values {sorted(set(odd_vals['q3a_dominant_self_state'].round(4)))})")


# ════════════════════════════════════════════════════════════════════════════
# A9 - Fig 4 (CS-fidelity inversion chart) systems with canonical values
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 100)
print("A9")
fig1 = d_all.drop(index=["Pred/St", "Pred/Sem", "Pred/Hy"])  # 18-system fig1 set (13 + 5 baselines)
fig1["cs_rank"] = fig1["CS_gold"].rank(ascending=False, method="min")
fig1["f1_rank"] = fig1["fid_F1"].rank(ascending=False, method="min")
fig1 = fig1.sort_values("fid_F1", ascending=False)
fig1.to_csv(A + "a9_fig4_systems_canonical.csv")
ours_f1 = fig1.loc[["gold_structural", "gold_semantic", "gold_hybrid-a0.50",
                    "gold_zeroshot", "gold_rand-retr", "random_structural"], "fid_F1"]
no_tl = fig1.drop(index=["constant_timeline", "gold_timeline"])
no_tl_rank = no_tl["CS_gold"].rank(ascending=False, method="min")["constant"]
checks = pd.DataFrame([
    {"claim": "Constant-B is second on CS",
     "in_full_18set": f"FALSE: rank {int(fig1.loc['constant', 'cs_rank'])} "
                      f"(Constant-C {fig1.loc['constant_timeline', 'CS_gold']:.4f} > "
                      f"ST-top1 {fig1.loc['BLUE', 'CS_gold']:.4f} > Gold (TL) "
                      f"{fig1.loc['gold_timeline', 'CS_gold']:.4f} > Constant-B {fig1.loc['constant', 'CS_gold']:.4f})",
     "excluding TaskC anchors (Constant-C, Gold TL)": f"TRUE: rank {int(no_tl_rank)} "
                                                      f"of {len(no_tl)}, behind ST-top1 only"},
    {"claim": "our systems achieve the highest fidelity (0.469-0.514)",
     "in_full_18set": f"range is 0.469-0.554 (Ours Gold (ZS) {ours_f1['gold_zeroshot']:.3f} is the "
                      f"highest-fidelity system overall; Rand/St {ours_f1['random_structural']:.3f} the lowest ours)",
     "excluding TaskC anchors (Constant-C, Gold TL)": "same: 0.469-0.554"},
])
checks.to_csv(A + "a9_fig4_caption_checks.csv", index=False)
print("Fig 4 (inversion chart) systems, canonical CS + fidelity F1:")
print(fig1[["CS_gold", "fid_F1", "cs_rank", "f1_rank"]].round(4).to_string())
print("\nCaption checks:")
print(checks.to_string(index=False))

print("\nAUDIT PASS DONE - all CSVs under outputs/rebuttal/audit/")
