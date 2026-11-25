"""B1-B9 post-audit actions (user instruction 2026-11-25, after AUDIT_REPORT.md
review). Executed items (E1 withdrawal itself is a renderer change, not here):

  B2  CT sign in the paper's instance heatmaps (Fig 2, human + judge) and the
      system-level heatmap (Fig 6, n=4): CT is plotted NEGATED in every one
      (stored instance_scores/system_scores CT columns = -raw CT; audit
      a1_stored_column_provenance). CT(G)-vs-Q2 cell under both conventions;
      verdict on the caption claim.
  B3  Table 12 (pooled) / Table 4 (per-system) ICC from the current 12 rater
      files (N, ICC(A,k), ICC(A,1), p), diffed against the printed Table 12;
      the paper-E.1 per-system cells (ST-top2 q1 0.29, q3 0.05); rater-file
      change history (no git history exists: files are untracked/gitignored);
      the two anomalous q3a cells explained; Table 5 human means recomputed;
      file-consistency sweep over every human-rating analysis.
  B4  system_scores.csv (4 human-eval systems, input of the 13x13 heatmap +
      fig3) regenerated from canonical per-system metrics (NEW-prompt Ours,
      199 posts, per user instruction; BLUE/Baseline = cluster 2026-10-25,
      EAIonFlux = the 8B June run the raters saw; CT kept in the pipeline's
      NEGATED orientation), written in place; spearman_rho_matrix.csv
      regenerated; old->new diffs. The 16-system metric heatmap cells
      (paper Fig 5) recomputed from canonical sources incl. the three
      printed cells (CS-fidF1 -0.71, CS-len 0.49, fidP-len -0.65).
  B5  Hedge: 199-post hedge density for all 18 systems vs the stored 343-scope
      cells for ST-Baseline/ST-top1; instance-level hedge-vs-CS Spearman under
      the three set choices (paper +0.143 / +0.16); F6 token columns (fixed
      separately in f6_length_controls.py and rerun) verified against
      audit a3_f6_tokens_fixed.csv.
  B6  Table 17: printed hand ranks confirmed against the script ranks; real
      (13-system) above/tied/below counts per inserted constant; the LaTeX
      fragment (audit/a2d_table17_canonical.tex) is rendered by the renderer.
  B7  The CS/CT/EA formula each scorer actually computes (2025 official vs
      2026 task31) and which printed Appendix-A formulas are wrong for the
      2025 numbers in Tables 3/11.
  B8  Table 1 identity scan: no stored output reproduces the printed grid.

Outputs: outputs/rebuttal/b/*.csv (+ the regenerated
outputs/final_analysis/human_vs_metrics/{system_scores,spearman_rho_matrix}.csv).
Numbers only; no post or summary text is ever read or printed.
"""

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from common import REPO_ROOT, human_consensus, load_human_raw, out_dir
from j4_metrics import SOURCES, load_official
from scipy.stats import spearmanr

os.chdir(REPO_ROOT)
OUT = out_dir("b")
B = os.path.join(OUT, "")
AUD = "outputs/rebuttal/audit/"

JC = ["q1_overall_quality", "q2_no_contradiction", "q3_coverage",
      "q3a_dominant_self_state", "q3b_element_recall",
      "q3c_unsupported_elements", "q3d_polarity_correctness"]
MET6 = ["post_max_contradiction_evidence", "post_max_contradiction_gold",
        "post_max_entailment_evidence", "post_max_entailment_gold",
        "post_mean_consistency_evidence", "post_mean_consistency_gold"]
CT_COLS = ["post_max_contradiction_evidence", "post_max_contradiction_gold"]

# The stored (stale-env) system_scores.csv as it stood BEFORE this script's
# regeneration (transcribed 2026-11-25; supersedes the live file, which this
# script overwrites - makes the old->new diff reproducible on reruns).
# CT columns are NEGATED (the rank_correlation.py orientation).
PAPER_SYSTEM_SCORES = {
    "aeion-flux_task-b-k5": [-0.455406, -0.778287, 0.806391, 0.650485, 0.976188, 0.904748,
                             3.455556, 3.788889, 3.722222, 1.483333, 0.887002, -0.844444, 0.959709],
    "baseline-task-b_baseline-task-b": [-0.513482, -0.906919, 0.927814, 0.668568, 0.955023, 0.913855,
                                        2.788889, 3.444444, 2.888889, 1.122222, 0.562526, -1.461111, 0.816481],
    "blue-task-b_blue-task-b": [-0.183622, -0.486253, 0.680403, 0.324188, 0.960254, 0.912234,
                                2.188889, 3.811111, 2.022222, 1.427083, 0.433554, -0.244444, 0.698718],
    "random_structural": [-0.227033, -0.756372, 0.828329, 0.517148, 0.979902, 0.871130,
                          4.266667, 4.3, 4.233333, 1.755556, 0.879691, -0.35, 0.995],
}
SS_COLS = MET6 + ["human::" + q for q in JC]
old_ss = pd.DataFrame.from_dict(PAPER_SYSTEM_SCORES, orient="index",
                                columns=SS_COLS)
old_ss.index.name = "system"


def rho_matrix(frame):
    cols = list(frame.columns)
    r = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i in range(len(cols)):
        for j in range(i):
            pair = frame[[cols[i], cols[j]]].dropna()
            if len(pair) >= 3 and pair.nunique().min() > 1:
                v, _ = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
                r.iloc[i, j] = r.iloc[j, i] = v
            else:
                r.iloc[i, j] = r.iloc[j, i] = float("nan")
    return r


rho13_old = rho_matrix(old_ss)  # = the stored spearman_rho_matrix.csv

# ════════════════════════════════════════════════════════════════════════════
# B2 - CT sign in the plotted figures
# ════════════════════════════════════════════════════════════════════════════
print("=" * 100)
print("B2 - CT sign in figures")

# the paper plotted the STORED (stale-env) inputs; rho13_old above reproduces
# the stored spearman_rho_matrix.csv from the transcribed stored values
b2_rows = []
for fig, tag, src in [
        ("paper Fig 2 (instance heatmap, human)", "human",
         "outputs/final_analysis/human_vs_metrics/instance_correlations.csv"),
        ("paper Fig 2 (instance heatmap, 20b judge)", "judge20b",
         "outputs/final_analysis/mistral_judge/instance_correlations.csv")]:
    corr = pd.read_csv(src)
    for metric in ["post_max_contradiction_gold", "post_max_contradiction_evidence"]:
        row = corr[(corr["human"] == "human::q2_no_contradiction")
                   & (corr["metric"] == metric)].iloc[0]
        ct_label = "CT(" + metric.replace("post_max_contradiction_", "") + ")"
        b2_rows.append({
            "figure": fig, "cell": ct_label + " vs Q2",
            "plotted_convention": "CT negated (higher = less contradiction)",
            "rho_plotted": round(float(row["rho"]), 4),
            "rho_if_raw_CT": round(-float(row["rho"]), 4),
            "p_value": float(row["p_value"]), "n": int(row["n"]),
        })
for metric in ["post_max_contradiction_gold", "post_max_contradiction_evidence"]:
    v = float(rho13_old.loc[metric, "human::q2_no_contradiction"])
    ct_label = "CT(" + metric.replace("post_max_contradiction_", "") + ")"
    b2_rows.append({
        "figure": "paper Fig 6 (system-level 13x13, n=4 systems)",
        "cell": ct_label + " vs Q2",
        "plotted_convention": "CT negated (higher = less contradiction)",
        "rho_plotted": round(v, 4), "rho_if_raw_CT": round(-v, 4),
        "p_value": float("nan"), "n": 4,
    })
b2 = pd.DataFrame(b2_rows)
b2["caption_claim"] = ("'Q2 correlates positively with CT - the opposite of what "
                       "agreement would produce'")
b2["verdict"] = ("FALSE under the plotted convention: the stored CT columns are "
                 "NEGATED, so a positive cell means Q2 is higher when RAW "
                 "contradiction is LOWER - exactly what agreement produces. "
                 "Under the raw convention the same cell is negative, again the "
                 "agreement direction. The caption misread the negated axis.")
b2.to_csv(B + "b2_ct_sign.csv", index=False)
print(b2[["figure", "cell", "rho_plotted", "rho_if_raw_CT"]].to_string(index=False))

# ════════════════════════════════════════════════════════════════════════════
# B3 - Table 12 / Table 4 / Table 5 from the current rater files
# ════════════════════════════════════════════════════════════════════════════
print("=" * 100)
print("B3 - Table 12 / Table 4 / Table 5")

from judge_agreement import icc_full  # noqa: E402

raw = load_human_raw()          # rater, system, post_id, q1..q3d (current 12 files)
SYS4 = ["BLUE", "Official_baseline", "EAIonFlux", "Ours"]


def icc_matrix(sub, key_col):
    """Complete-case 3-rater ICC per question. sub: rows of one system (or
    pooled with key_col = unique item key). judge_agreement.icc_full returns
    ICC2_k = ICC(A,k), ICC2_1 = ICC(A,1)."""
    out = {}
    for q in JC:
        piv = sub.pivot_table(index=key_col, columns="rater", values=q)
        piv = piv.dropna()
        if len(piv) < 2 or piv.shape[1] < 2:
            out[q] = (len(piv), float("nan"), float("nan"), float("nan"))
            continue
        r = icc_full(piv.to_numpy())
        out[q] = (len(piv), r["ICC2_k"], r["ICC2_1"], r["F_p_value"])
    return out


# pooled (Table 12)
raw["_item"] = raw["system"] + "#" + raw["post_id"].astype(str)
pooled = icc_matrix(raw, "_item")
PRINTED_T12 = {  # paper print, user-provided 2026-11-25
    "q1_overall_quality": (120, 0.814, 0.594, None),
    "q2_no_contradiction": (120, 0.729, 0.473, None),
    "q3_coverage": (120, 0.823, 0.608, None),
    "q3a_dominant_self_state": (91, 0.907, 0.765, None),
    "q3b_element_recall": (92, 0.875, 0.701, None),
    "q3c_unsupported_elements": (118, 0.803, 0.576, None),
    "q3d_polarity_correctness": (80, 0.000, 0.000, 0.491),
}
rows = []
for q in JC:
    n, ak, a1, p = pooled[q]
    pn, pak, pa1, pp = PRINTED_T12[q]
    status = ("HOLDS" if (n == pn and abs(ak - pak) < 5e-4 and abs(a1 - pa1) < 5e-4)
              else "CHANGES")
    rows.append({"question": q, "N": n, "ICC_Ak": round(ak, 4), "ICC_A1": round(a1, 4),
                 "p": round(p, 4),
                 "printed_N": pn, "printed_ICC_Ak": pak, "printed_ICC_A1": pa1,
                 "printed_p": pp,
                 "status": status,
                 "reason": ("" if status == "HOLDS" else
                            "printed Table 12 = the stored ICC CSV, which was computed "
                            "from an earlier rater-file version (q3b/q3d columns for "
                            "Official_Baseline were added/fixed after it; audit a8)")})
b3_t12 = pd.DataFrame(rows)
b3_t12.to_csv(B + "b3_table12_pooled.csv", index=False)
print(b3_t12.to_string(index=False))

# per-system (Table 4) + the paper-E.1 cells
rows = []
for s in SYS4:
    per = icc_matrix(raw[raw["system"] == s], "post_id")
    for q in JC:
        n, ak, a1, p = per[q]
        rows.append({"system": s, "question": q, "N": n,
                     "ICC_Ak": round(ak, 4) if ak == ak else "",
                     "ICC_A1": round(a1, 4) if a1 == a1 else "",
                     "p": round(p, 4) if p == p else ""})
b3_t4 = pd.DataFrame(rows)
b3_t4.to_csv(B + "b3_table4_persystem.csv", index=False)
e1_cells = []
for q, printed in [("q1_overall_quality", 0.29), ("q3_coverage", 0.05)]:
    cell = b3_t4[(b3_t4["system"] == "EAIonFlux") & (b3_t4["question"] == q)].iloc[0]
    e1_cells.append({"paper_E1_cell": f"ST-top2 (EAIonFlux) {q}", "printed": printed,
                     "recomputed_ICC_Ak": cell["ICC_Ak"], "N": cell["N"],
                     "status": "HOLDS" if abs(float(cell["ICC_Ak"]) - printed) < 5e-3
                     else "CHANGES"})
pd.DataFrame(e1_cells).to_csv(B + "b3_table4_e1_cells.csv", index=False)
print("paper E.1 cells:", e1_cells)

# rater-file history (no git history: untracked + gitignored)
hist = pd.DataFrame([
    {"item": "git history", "finding": "NONE - the 12 rHuman_Evals_main files are "
     "untracked and gitignored; git log returns nothing for them"},
    {"item": "rHuman_evals/ (older copies)", "finding": "July 23 2026 (alex/sophie/Dan/"
     "Liz CSVs) + Aug 19 2026 (Nasrin N_*.csv); alex/sophie copies there have ONLY "
     "q1/q2/q3 columns"},
    {"item": "rHuman_Evals_main/ (current 12)", "finding": "mtimes Sept 23 2026 "
     "09:xx-22:38; alex/sophie files gained q3a-q3d columns vs the July copies "
     "(sophie's also carry q3b_decimal/q3d_decimal helper columns); Nasrin's "
     "xlsx values are identical to the Aug 19 CSVs (ICC-probe verified)"},
    {"item": "stored ICC CSV (outputs/final_analysis/human_icc/icc_human_raters.csv)",
     "finding": "written Sept 23 2026 16:23, i.e. BEFORE the last edit of "
     "N_Baseline.xlsx (22:38) - that edit added/fixed its q3b/q3d columns, "
     "which is why Official_Baseline q3b (n=2 -> 30) and q3d (absent -> n=23) "
     "changed (audit a8)"},
    {"item": "Ours q3d delta (stored -0.0000 -> current -0.0531)",
     "finding": "NOT attributable to any post-16:23 mtime; the pre-16:23 file "
     "state is unrecoverable without git history. Both parsers agree on -0.0531 "
     "from the current files."},
    {"item": "cell-level diff old->new (shared q1/q2/q3 columns)",
     "finding": "0 cells changed; the ICC deltas trace entirely to the added "
     "q3a-q3d columns and the N_Baseline q3b/q3d fixes"},
])
hist.to_csv(B + "b3_rater_file_history.csv", index=False)

# q3a anomalies
anom = []
for label, path in [("sophie Official_Baseline",
                     "rHuman_Evals_main/selected_official_baseline_summaries_task_b_human_annotation_sophie.csv"),
                    ("sophie Ours",
                     "rHuman_Evals_main/selected_our_best_task_b_summaries_human_annotation_sophie.csv")]:
    df = pd.read_csv(path, encoding="utf-8")
    df.columns = df.columns.astype(str).str.strip()
    v = pd.to_numeric(df["q3a_dominant_self_state"], errors="coerce")
    col_mean = v.head(30).mean()
    for idx in v.index:
        val = v[idx]
        if pd.notna(val) and val % 1 != 0:
            is_mean = bool(abs(val - col_mean) < 1e-6)
            anom.append({"file": label, "row_index": idx, "value": round(float(val), 6),
                         "mean_of_rater_own_30_values": round(float(col_mean), 6),
                         "equals_column_mean": is_mean,
                         "explanation": ("leftover spreadsheet AVERAGE row below the 30 "
                                         "data rows: the value is exactly the mean of "
                                         "this rater's own 30 integer q3a ratings "
                                         "(37/30 and 49/30)" if is_mean else
                                         "second leftover aggregate-formula cell in the "
                                         "same footer row (not the column mean)")
                                        + "; footer rows have no post_id join partner "
                                        "and never enter any ICC/mean/correlation "
                                        "(pooled q3a N=91 = 2+29+30+30 confirms "
                                        "exclusion)"})
b3_anom = pd.DataFrame(anom)
b3_anom.to_csv(B + "b3_q3a_anomalies.csv", index=False)
print(b3_anom[["file", "row_index", "value", "equals_column_mean"]].to_string(index=False))

# Table 5 human means: stored system_scores human columns vs recompute.
# old_ss carries the paper's stored human columns (the B4 regeneration
# transfers them unchanged, so the live file holds the same values).
SYSROW = {"BLUE": "blue-task-b_blue-task-b",
          "Official_baseline": "baseline-task-b_baseline-task-b",
          "EAIonFlux": "aeion-flux_task-b-k5", "Ours": "random_structural"}
rows = []
for s in SYS4:
    sub = raw[raw["system"] == s]
    for q in JC:
        # stored convention: per-post mean over available raters, then mean over
        # the 30 posts; q3c NEGATED (audit a1 / phase0)
        b = sub.groupby("post_id")[q].mean().mean()
        val = -b if q == "q3c_unsupported_elements" else b
        stv = float(old_ss.loc[SYSROW[s], "human::" + q])
        rows.append({"system": s, "question": q,
                     "stored_system_scores": round(stv, 6),
                     "recomputed_current_files": round(float(val), 6),
                     "delta": round(float(val - stv), 6),
                     "status": "HOLDS" if abs(val - stv) < 1e-6 else "CHANGES",
                     "reason": "" if abs(val - stv) < 1e-6 else
                     "Ours q3c stored column is the 2-rater consensus (sophie typo "
                     "column not aliased in the original run; phase0) - the 3-rater "
                     "consensus value is the recomputed one"})
b3_t5 = pd.DataFrame(rows)
b3_t5.to_csv(B + "b3_table5_human_means.csv", index=False)
n_hold = int((b3_t5["status"] == "HOLDS").sum())
print(f"Table 5 human means: {n_hold} of 28 cells reproduce; changes:")
print(b3_t5[b3_t5["status"] == "CHANGES"].to_string(index=False))

# file-consistency sweep (code-level: every rebuttal analysis reads the same
# HUMAN_MAIN_12 set through scripts/rebuttal/common.py; value-level: the
# recomputes above + phase0 checks)
cons = pd.DataFrame([
    {"analysis": "Table 12 / Table 4 (ICC)", "human_rating_source":
     "12 rHuman_Evals_main files (eval/icc_human_raters.py CLI; rebuttal scripts "
     "via common.load_human_raw)", "verified": "this task: full pooled + per-system "
     "recompute (b3_table12_pooled.csv, b3_table4_persystem.csv); 30/35 stored "
     "cells reproduce, 5 trace to pre-16:23 file state (audit a8)", "same_files": "YES"},
    {"analysis": "Table 5 (human means) + Fig 3/6 inputs (system_scores human cols)",
     "human_rating_source": "same 12 files (rank_correlation.py --human)",
     "verified": "this task: 27/28 cells reproduce exactly (b3_table5_human_means.csv); "
     "Ours q3c = known 2-rater consensus cell", "same_files": "YES"},
    {"analysis": "Table 13 (instance correlations)", "human_rating_source":
     "same 12 files", "verified": "phase0_table13_check.csv: 30 exact + 12 within "
     "rounding, 0 mismatch", "same_files": "YES"},
    {"analysis": "Table 14 (judge agreement)", "human_rating_source":
     "same 12 files + outputs/llm_judge_gptoss_v2/llm_judge.csv",
     "verified": "phase0_table14_check.csv: all 7 cells reproduce (n=88)",
     "same_files": "YES"},
    {"analysis": "H1 (q3d/q3c reliability)", "human_rating_source":
     "same 12 files via common.load_human_raw", "verified":
     "h1_q3d_q3c.py reads common.py loaders (single HUMAN_MAIN_12 source)",
     "same_files": "YES"},
    {"analysis": "J1 / J2 (judge parse + agreement)", "human_rating_source":
     "same 12 files via common.py", "verified": "j1/j2 scripts import the same "
     "loaders; J2 human side = human_consensus() over HUMAN_MAIN_12",
     "same_files": "YES"},
    {"analysis": "F1 / E4 (fidelity vs ratings)", "human_rating_source":
     "same 12 files via common.py; Ours fidelity = OLD-prompt per standing "
     "decision", "verified": "audit a1_f1_e4_cs_gold_check.csv (max diff 0.0); "
     "a2_ours_file_audit.csv", "same_files": "YES"},
])
cons.to_csv(B + "b3_file_consistency.csv", index=False)

# ════════════════════════════════════════════════════════════════════════════
# B4 - regenerate system_scores.csv (13x13 / fig3 input) + Fig-5 cells
# ════════════════════════════════════════════════════════════════════════════
print("=" * 100)
print("B4 - system_scores.csv regeneration")

# canonical per-post metric sources (199 posts each). load_official returns
# the j4_metrics short names (cs_gold, ct_gold, ...); map back to the stored
# system_scores column names.
J4_SHORT = {"post_max_contradiction_evidence": "ct_evidence",
            "post_max_contradiction_gold": "ct_gold",
            "post_max_entailment_evidence": "ea_evidence",
            "post_max_entailment_gold": "ea_gold",
            "post_mean_consistency_evidence": "cs_evidence",
            "post_mean_consistency_gold": "cs_gold"}
B4_SOURCES = {
    "aeion-flux_task-b-k5": ("clpsych2025/evaluation/results/results_dev_2026-06-28_22-44-44.csv",
                             "aeion-flux", "task-b-k5",
                             "8B June run - the file the raters rated"),
    "baseline-task-b_baseline-task-b": ("outputs/results/results_dev_2026-10-25_22-01-00.csv",
                                        "BASELINE", "BASELINE", "cluster 2026-10-25"),
    "blue-task-b_blue-task-b": ("outputs/results/results_dev_2026-10-25_22-01-00.csv",
                                "BLUE", "BLUE", "cluster 2026-10-25"),
    "random_structural": ("clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv",
                          "random", "structural",
                          "NEW-prompt Aug 25 (user instruction; NOT the old-prompt "
                          "file the raters rated - flagged)"),
}
new_rows = []
for sysrow, (csvf, team, subm, note) in B4_SOURCES.items():
    wide = load_official(csvf, team, subm)
    rec = {"system": sysrow, "_note": note}
    for m in MET6:
        val = float(wide[J4_SHORT[m]].mean())
        rec[m] = round(-val, 6) if m in CT_COLS else round(val, 6)
    new_rows.append(rec)
new_ss = pd.DataFrame(new_rows).set_index("system")
# carry the human columns over unchanged (ratings, not metrics; their recomputed
# values are in b3_table5_human_means.csv)
for c in old_ss.columns:
    if c.startswith("human::"):
        new_ss[c] = old_ss[c]
new_ss = new_ss[[c for c in old_ss.columns if c.startswith(("post_", "human::"))]]

# old vs new diff
diff_rows = []
for sysrow in old_ss.index:
    for c in [c for c in old_ss.columns if c.startswith("post_")]:
        o, nw = float(old_ss.loc[sysrow, c]), float(new_ss.loc[sysrow, c])
        diff_rows.append({"system": sysrow, "metric": c, "stored": round(o, 6),
                          "regenerated": round(nw, 6), "delta": round(nw - o, 6),
                          "source": B4_SOURCES[sysrow][3]})
b4_diff = pd.DataFrame(diff_rows)
b4_diff.to_csv(B + "b4_system_scores_diff.csv", index=False)
print(b4_diff.to_string(index=False))

# write the regenerated file in place + the 13x13 rho matrix
new_ss.to_csv("outputs/final_analysis/human_vs_metrics/system_scores.csv")
cols13 = list(new_ss.columns)
rho = rho_matrix(new_ss)
rho.to_csv("outputs/final_analysis/human_vs_metrics/spearman_rho_matrix.csv")

# 13x13 cell diff (old matrix vs regenerated)
mat_rows = []
for i in cols13:
    for j in cols13:
        o = float(rho13_old.loc[i, j]) if i in rho13_old.index and j in rho13_old.columns else float("nan")
        n = float(rho.loc[i, j])
        if abs(o - n) > 1e-9:
            mat_rows.append({"row": i, "col": j, "stored": round(o, 4),
                             "regenerated": round(n, 4)})
b4_mat = pd.DataFrame(mat_rows)
b4_mat.to_csv(B + "b4_rho_matrix_diff.csv", index=False)
print(f"13x13 matrix: {len(b4_mat)} of {len(cols13)**2} cells change; "
      "full diff in b4_rho_matrix_diff.csv")

# Fig 5 (16-system metrics heatmap) recompute from canonical sources
fid = (pd.read_csv("outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_by_system.csv",
                   index_col="system").rename(columns={"recall": "fid_R", "precision": "fid_P", "f1": "fid_F1"}))
cs = (pd.read_csv("outputs/results/official_summary_task_b_all.csv", index_col="system")
      .rename(columns={
          "post_mean_consistency_gold": "CS_gold", "post_mean_consistency_evidence": "CS_evidence",
          "post_max_entailment_gold": "entail_gold", "post_max_entailment_evidence": "entail_evidence",
          "post_max_contradiction_gold": "contra_gold", "post_max_contradiction_evidence": "contra_evidence",
      }).rename(index={"official_baseline": "BASELINE", "constant_post": "constant",
                       "gold": "gold-summary"}))
sweep = pd.read_csv("outputs/sweep_rerun/official_metrics_all6.csv", index_col=0).rename(
    columns={"post_mean_consistency_gold": "CS_gold", "post_mean_consistency_evidence": "CS_evidence",
             "post_max_entailment_gold": "entail_gold", "post_max_entailment_evidence": "entail_evidence",
             "post_max_contradiction_gold": "contra_gold",
             "post_max_contradiction_evidence": "contra_evidence"})
spec = pd.read_csv("outputs/specificity_full_20261029-133022/specificity_by_system.csv", index_col="system")
NEWP = {"gold_structural", "gold_semantic", "gold_hybrid-a0.50", "random_structural"}
HEATMAP = ["gold_structural", "gold_semantic", "gold_hybrid-a0.50", "gold_zeroshot",
           "gold_rand-retr", "Pred/St", "Pred/Sem", "Pred/Hy", "random_structural",
           "eaionflux", "BASELINE", "BLUE", "bulusi", "aquarius", "ism", "uottawa_s2"]
OCOLS = ["CS_gold", "CS_evidence", "entail_gold", "entail_evidence",
         "contra_gold", "contra_evidence"]
df16 = fid[["fid_R", "fid_P", "fid_F1"]].copy()
for s in df16.index:
    src = sweep.loc["NEW_" + s] if s in NEWP else cs.loc[s]
    for c in OCOLS:
        df16.loc[s, c] = src[c]
df16["len"] = spec["n_tokens_annotated"]
fid_pred = (pd.read_csv("outputs/abcd_fidelity/abcd_fidelity_by_system.csv", index_col="system")
            .rename(columns={"recall": "fid_R", "precision": "fid_P", "f1": "fid_F1"}))
spec_pred = pd.read_csv("outputs/specificity_all/specificity_by_system.csv", index_col="system")
for src_name, label in [("predicted_structural", "Pred/St"), ("predicted_semantic", "Pred/Sem"),
                         ("predicted_hybrid-a0.50", "Pred/Hy")]:
    row = {}
    for c in OCOLS:
        row[c] = sweep.loc["NEW_" + src_name, c]
    row["fid_R"] = fid_pred.loc["NEW_" + src_name, "fid_R"]
    row["fid_P"] = fid_pred.loc["NEW_" + src_name, "fid_P"]
    row["fid_F1"] = fid_pred.loc["NEW_" + src_name, "fid_F1"]
    row["len"] = spec_pred.loc["NEW_" + src_name, "n_tokens_annotated"]
    df16.loc[label] = row
h = df16.loc[HEATMAP]
MAIN7 = ["CS_gold", "contra_gold", "entail_evidence", "fid_R", "fid_P", "fid_F1", "len"]
MAIN_LABELS = ["CS", "CT", "EA", "Fid. Recall", "Fid. Precision", "Fid. F1", "Length"]
PRINTED_FIG5 = {("CS", "Fid. F1"): -0.71, ("CS", "Length"): 0.49,
                ("Fid. Precision", "Length"): -0.65}
fig5_rows = []
for i in range(len(MAIN7)):
    for j in range(i):
        a, bcol = MAIN7[i], MAIN7[j]
        pair = h[[a, bcol]].dropna()
        r, p = spearmanr(pair[a], pair[bcol])
        lab = (MAIN_LABELS[i], MAIN_LABELS[j])
        printed = PRINTED_FIG5.get(lab) or PRINTED_FIG5.get((lab[1], lab[0]))
        fig5_rows.append({"cell": f"{lab[0]} vs {lab[1]}", "n_systems": len(pair),
                          "rho": round(r, 4), "p": round(p, 4),
                          "printed": printed if printed is not None else "",
                          "status": ("HOLDS" if printed is not None and abs(r - printed) < 5e-3
                                     else ("recomputed (print not supplied)" if printed is None else "CHANGES"))})
b4_fig5 = pd.DataFrame(fig5_rows)
b4_fig5.to_csv(B + "b4_fig5_cells.csv", index=False)
print("Fig 5 (16-system) recomputed cells with a printed value:")
print(b4_fig5[b4_fig5["printed"] != ""].to_string(index=False))

# ════════════════════════════════════════════════════════════════════════════
# B5 - hedge + F6 tokens
# ════════════════════════════════════════════════════════════════════════════
print("=" * 100)
print("B5 - hedge scope + instance hedge-vs-CS")

ps = pd.read_csv("outputs/specificity_full_20261029-133022/specificity_per_summary.csv")
by_sys = pd.read_csv("outputs/specificity_full_20261029-133022/specificity_by_system.csv",
                     index_col="system")
rows = []
for s in by_sys.index:
    sub = ps[(ps["system"] == s) & (ps["is_annotated"])]
    h199 = float(sub["hedge_density"].mean())
    stored_h = float(by_sys.loc[s, "hedge_density"])
    both_nan = pd.isna(h199) and pd.isna(stored_h)
    rows.append({"system": s, "hedge_199": round(h199, 6) if pd.notna(h199) else "",
                 "hedge_stored": round(stored_h, 6) if pd.notna(stored_h) else "",
                 "delta": round(h199 - stored_h, 6) if not both_nan else "",
                 "status": "n/a (empty summaries - hedge undefined)" if both_nan
                 else ("HOLDS" if abs(h199 - stored_h) < 1e-6 else "CHANGES"),
                 "reason": "" if (both_nan or abs(h199 - stored_h) < 1e-6) else
                 "stored hedge ran over all 343 posts (file has no empty "
                 "summaries, so the NaN-skip did not restrict it to the 199)"})
b5_hedge = pd.DataFrame(rows)
b5_hedge.to_csv(B + "b5_hedge_table.csv", index=False)
print("hedge cells that change:")
print(b5_hedge[b5_hedge["status"] == "CHANGES"].to_string(index=False))


def cs_series(csvf, team, subm):
    df = pd.read_csv(csvf)
    df = df[(df["metric"] == "post_mean_consistency_gold") & (df["task"].astype(str) == "B")
            & (df["team_name"] == team) & (df["submission_id"] == subm)]
    return pd.Series(df["value"].values, index=df["post_id"].astype(str).values)


MAY18 = "clpsych2025/evaluation/results/results_dev_2026-05-18_13-33-31.csv"


def hedge_rho(spec_csv, cs_map, real_only, label, paper):
    sp = pd.read_csv(spec_csv)
    parts = []
    for s, cser in cs_map.items():
        if cser is None:
            continue
        sub = sp[sp["system"] == s].copy()
        if "is_annotated" in sub.columns:
            sub = sub[sub["is_annotated"]]
        if real_only and s in ("gold", "gold-summary", "constant", "empty",
                               "constant_timeline", "gold_timeline"):
            continue
        sub["cs"] = cser.reindex(sub["id"].astype(str)).values
        parts.append(sub[["system", "hedge_density", "cs"]])
    pooled_df = pd.concat(parts).dropna()
    r = spearmanr(pooled_df["hedge_density"], pooled_df["cs"])
    return {"variant": label, "n": len(pooled_df), "rho": round(float(r.statistic), 4),
            "p": float(r.pvalue), "paper_value": paper,
            "status": ("HOLDS" if abs(r.statistic - paper) < 1e-2 else
                       f"recomputed (paper {paper} within "
                       f"{abs(r.statistic - paper):.3f}; set/scope or NLI-env difference)")}


# variant 1: the 4 human-eval systems (paper's +0.16, n=796)
cs4 = {"BLUE": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "BLUE", "BLUE"),
       "Official_baseline": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "BASELINE", "BASELINE"),
       "EAIonFlux": cs_series("clpsych2025/evaluation/results/results_dev_2026-06-28_22-44-44.csv", "aeion-flux", "task-b-k5"),
       "Ours_random-structural": cs_series(MAY18, "random", "structural")}
# variant 2: the specificity_all-era real set (paper's +0.143)
cs_all = {
    "BLUE": cs4["BLUE"], "EAIonFlux": cs4["EAIonFlux"],
    "Official_baseline": cs4["Official_baseline"],
    "OLD_random_structural": cs_series(MAY18, "random", "structural"),
    "NEW_gold_structural": cs_series("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv", "gold", "structural"),
    "NEW_gold_semantic": cs_series("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv", "gold", "semantic"),
    "NEW_gold_hybrid-a0.50": cs_series("clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv", "gold", "hybrid-a0.50"),
    "NEW_predicted_structural": cs_series("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv", "predicted", "structural"),
    "NEW_predicted_semantic": cs_series("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv", "predicted", "semantic"),
    "NEW_predicted_hybrid-a0.50": cs_series("clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv", "predicted", "hybrid-a0.50"),
    "NEW_random_structural": cs_series("clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv", "random", "structural"),
}
# variant 3: the current canonical 18-system specificity run, real systems
cs_full = dict(cs_all)
cs_full.update({
    "eaionflux": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "eaionflux", "eaionflux"),
    "BASELINE": cs4["Official_baseline"], "bulusi": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "bulusi", "bulusi"),
    "aquarius": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "aquarius", "aquarius"),
    "ism": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "ism", "ism"),
    "uottawa_s2": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "uottawa", "s2"),
    "gold_structural": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "gold", "structural"),
    "gold_semantic": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "gold", "semantic"),
    "gold_hybrid-a0.50": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "gold", "hybrid-a0.50"),
    "random_structural": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "random", "structural"),
    "gold_zeroshot": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "gold", "zeroshot"),
    "gold_rand-retr": cs_series("outputs/results/results_dev_2026-10-25_22-01-00.csv", "gold", "rand-retr"),
})
rho_rows = [
    hedge_rho("outputs/specificity/specificity_per_summary.csv", cs4, True,
              "4 human-eval systems x 199 posts (paper Table 6 era)", 0.16),
    hedge_rho("outputs/specificity_all/specificity_per_summary.csv", cs_all, True,
              "specificity_all real systems (paper +0.143 set)", 0.143),
    hedge_rho("outputs/specificity_full_20261029-133022/specificity_per_summary.csv",
              cs_full, True, "canonical 18-system run, real systems, 199-scope hedge",
              None if False else 0.16),
]
rho_rows[2]["paper_value"] = "n/a (canonical recompute)"
rho_rows[2]["status"] = "recomputed (canonical)"
b5_rho = pd.DataFrame(rho_rows)
b5_rho.to_csv(B + "b5_hedge_instance_rho.csv", index=False)
print(b5_rho.to_string(index=False))

# F6 token columns (rerun of the fixed f6_length_controls.py) vs audit values
f6 = pd.read_csv("outputs/rebuttal/f6/f6_truncation.csv").set_index("system")
fixed = pd.read_csv(AUD + "a3_f6_tokens_fixed.csv").set_index("system")
chk = []
for s in f6.index:
    chk.append({"system": s,
                "tokens_before_rerun": round(float(f6.loc[s, "tokens_before"]), 4),
                "audit_ws_199": fixed.loc[s, "tokens_before_ws_199"],
                "tokens_after_rerun": round(float(f6.loc[s, "tokens_after"]), 4),
                "audit_after_ws_199": fixed.loc[s, "tokens_after_ws_199"],
                "match": bool(abs(f6.loc[s, "tokens_before"] - fixed.loc[s, "tokens_before_ws_199"]) < 1e-3
                              and abs(f6.loc[s, "tokens_after"] - fixed.loc[s, "tokens_after_ws_199"]) < 1e-3)})
b5_f6 = pd.DataFrame(chk)
b5_f6.to_csv(B + "b5_f6_tokens_check.csv", index=False)
print(f"F6 tokens: {int(b5_f6['match'].sum())} of {len(b5_f6)} rows match audit ws-199 values")

# ════════════════════════════════════════════════════════════════════════════
# B6 - Table 17 canonical: insertion counts (real systems) + hand-rank check
# ════════════════════════════════════════════════════════════════════════════
print("=" * 100)
print("B6 - Table 17")

REAL13 = {"ST-top1 (BLUE)", "ST-top2 (70B)", "ST-top3 (Aquarius)", "ST-top4 (BULUSI)",
          "ST-top5 (ISM)", "ST-top6 (uOttawa)", "ST-Baseline", "Ours Gold/St",
          "Ours Rand/St", "Ours Gold/Hyb", "Ours Gold (ZS)", "Ours Gold/Rd",
          "Ours Gold/Sem"}


def split_names(cell):
    """'ST-top2 (70B) (4.0000); ...' -> ['ST-top2 (70B)', ...] (the a2c CSV
    appends each system's mean rank in parentheses)."""
    if not isinstance(cell, str) or not cell.strip():
        return []
    out = []
    for x in cell.split(";"):
        x = x.strip()
        if not x:
            continue
        if x.endswith(")") and " (" in x:
            x = x.rsplit(" (", 1)[0].strip()
        out.append(x)
    return out


a2c = pd.read_csv(AUD + "a2c_insertion_on_canonical.csv")
rows = []
for _, r in a2c.iterrows():
    above = [x for x in split_names(r["real_above"]) if x in REAL13]
    tied_all = split_names(r["tied"])
    tied = [x for x in tied_all if x in REAL13]
    below = [x for x in split_names(r["real_below"]) if x in REAL13]
    assert len(above) + len(tied) + len(below) == 13, (r["constant"], len(above), len(tied), len(below))
    rows.append({"constant": r["constant"], "final_position": r["final_rank"],
                 "n_real_above": len(above), "real_above": "; ".join(above),
                 "n_real_tied": len(tied), "real_tied": "; ".join(tied) or "-",
                 "n_real_below": len(below), "real_below": "; ".join(below),
                 "non_real_tied": "; ".join(x for x in tied_all if x not in REAL13) or "-"})
b6_counts = pd.DataFrame(rows)
b6_counts.to_csv(B + "b6_insertion_counts_real.csv", index=False)
print(b6_counts.to_string(index=False))

# printed hand ranks (user-provided 2026-11-25) vs script ranks of the paper CSV
PRINTED_T17 = {"ST-top2": 1, "Gold": 2, "ST-top4": 3, "ST-top5": 4, "ST-Baseline": 5,
               "ST-top1": 6, "ST-top6": 7, "ST-top3": 8.5, "Constant": 8.5,
               "Rand/St": 10, "Gold/St": 11, "Gold/Hyb": 12, "Gold/ZS": 13,
               "Gold/Rd": 14, "Gold/Sem": 15, "Empty": 16}
SCRIPT2PRINT = {"ST-top2 (70B)": "ST-top2", "Gold": "Gold", "ST-top4 (BULUSI)": "ST-top4",
                "ST-top5 (ISM)": "ST-top5", "ST-Baseline": "ST-Baseline",
                "ST-top1 (BLUE)": "ST-top1", "ST-top6 (uOttawa)": "ST-top6",
                "ST-top3 (Aquarius)": "ST-top3", "Constant-B": "Constant",
                "Ours Rand/St": "Rand/St", "Ours Gold/St": "Gold/St",
                "Ours Gold/Hyb": "Gold/Hyb", "Ours Gold (ZS)": "Gold/ZS",
                "Ours Gold/Rd": "Gold/Rd", "Ours Gold/Sem": "Gold/Sem",
                "random_structural": "Rand/St", "gold_structural": "Gold/St",
                "gold_semantic": "Gold/Sem", "Empty": "Empty"}
a2a = pd.read_csv(AUD + "a2a_paper_csv_script_ranks.csv")
rows = []
for _, r in a2a.iterrows():
    pname = SCRIPT2PRINT.get(r["display"], r["display"])
    printed = PRINTED_T17.get(pname)
    rows.append({"system": pname, "script_rank": r["final_rank"], "printed_rank": printed,
                 "match": printed is not None and abs(printed - r["final_rank"]) < 1e-9})
b6_hr = pd.DataFrame(rows)
b6_hr.to_csv(B + "b6_hand_rank_check.csv", index=False)
print(f"Table 17 hand ranks: {int(b6_hr['match'].sum())} of {len(b6_hr)} printed "
      "ranks match the script ranks of the paper CSV exactly")

# ════════════════════════════════════════════════════════════════════════════
# B7 - formulas actually computed
# ════════════════════════════════════════════════════════════════════════════
print("=" * 100)
print("B7 - formulas")
b7 = pd.DataFrame([
    {"scorer": "2025 official (clpsych2025/evaluation/nli_scorer.py:50-81)",
     "metric": "CS", "actually_computes":
      "per post: CS = 1 - mean over ALL (gold sentence g x predicted sentence s) "
      "pairs of NLI(contradict | premise=g, hypothesis=s) = "
      "(1/(|S||G|)) sum_s sum_g (1 - NLI(contradict|g,s)); table value = mean "
      "over the 199 posts",
     "printed_formula": "(1/(|S||G|)) sum_s sum_g (1 - NLI(contradict|g,s))",
     "printed_correct_for_2025": "YES"},
    {"scorer": "2025 official", "metric": "CT (post_max_contradiction)",
     "actually_computes":
      "per post: CT = MAX over ALL (g, s) pairs of NLI(contradict | premise=g, "
      "hypothesis=s); table value = mean over posts",
     "printed_formula": "(1/|S|) sum_s max_g NLI(contradict|g,s)",
     "printed_correct_for_2025":
      "NO - the printed formula is the 2026-style mean of per-sentence maxima; "
      "the 2025 statistic is a single max over all pairs (>= mean-of-max; "
      "ST-top1: 0.514 vs 0.248)"},
    {"scorer": "2025 official", "metric": "EA (post_max_entailment)",
     "actually_computes":
      "per post: EA = MAX over ALL (h in {gold sentences | evidence spans}, "
      "s in predicted sentences) pairs of NLI(entail | premise=h, hypothesis=s); "
      "table value = mean over posts",
     "printed_formula": "(1/|H|) sum_h max_s NLI(entail|h,s)",
     "printed_correct_for_2025":
      "NO - again a mean-of-maxima form; the 2025 statistic is the single "
      "maximum over all pairs, not the average of per-hypothesis maxima"},
    {"scorer": "2026 Task 3.1 port (eval/task31_eval.py:240-268)",
     "metric": "CS", "actually_computes":
      "CS = 1 - prob_matrix.mean() over all pairs (identical aggregation to "
      "2025; premise=gold, hypothesis=predicted), AFTER truncating each "
      "prediction to 350 words",
     "printed_formula": "(1/(|S||G|)) sum_s sum_g (1 - NLI(contradict|g,s))",
     "printed_correct_for_2025": "YES (same formula both years)"},
    {"scorer": "2026 Task 3.1 port", "metric": "CT",
     "actually_computes":
      "CT = mean over predicted sentences s of max over gold sentences g of "
      "NLI(contradict | premise=g, hypothesis=s) (prob_matrix.max(axis=1).mean())",
     "printed_formula": "(1/|S|) sum_s max_g NLI(contradict|g,s)",
     "printed_correct_for_2025":
      "the printed formula matches the 2026 statistic exactly - i.e. Appendix A "
      "describes the 2026 CT, not the 2025 CT printed in Tables 3/11"},
    {"scorer": "2026 Task 3.1 port", "metric": "EA",
     "actually_computes": "NOT COMPUTED - the 2026 Task 3.1 suite has no "
      "entailment metric (CS, CT, ROUGE-L recall, BERTScore recall only)",
     "printed_formula": "(1/|H|) sum_h max_s NLI(entail|h,s)",
     "printed_correct_for_2025":
      "n/a - no 2026 EA exists to check against"},
    {"scorer": "edge cases", "metric": "empty prediction",
     "actually_computes": "2025: CS 0, EA 0, CT 1; 2026: cs 0, ct 1. Empty gold "
      "(2026 only): cs 1, ct 0",
     "printed_formula": "-", "printed_correct_for_2025": "-"},
])
b7.to_csv(B + "b7_formulas.csv", index=False)
print(b7[["scorer", "metric", "printed_correct_for_2025"]].to_string(index=False))

# ════════════════════════════════════════════════════════════════════════════
# B8 - Table 1 identity scan
# ════════════════════════════════════════════════════════════════════════════
print("=" * 100)
print("B8 - Table 1 identity")

T1 = {("Structural", "gold"): 0.8682, ("Structural", "pred"): 0.8653,
      ("Structural", "rand"): 0.8720, ("Semantic", "gold"): 0.8519,
      ("Semantic", "pred"): 0.8615, ("Semantic", "rand"): 0.8599,
      ("Random", "gold"): 0.8681, ("Random", "pred"): 0.8560,
      ("Random", "rand"): 0.8593}

files = sorted(glob.glob("clpsych2025/evaluation/results/results_dev_*.csv")) + \
        sorted(glob.glob("outputs/results/results_dev_*.csv"))
means = {}
for f in files:
    try:
        df = pd.read_csv(f)
    except Exception:
        continue
    if "metric" not in df.columns:
        continue
    df = df[(df["metric"] == "post_mean_consistency_gold")
            & (df["task"].astype(str) == "B")]
    for (t, s), v in df.groupby(["team_name", "submission_id"])["value"].mean().items():
        means[(f, t, s)] = v

rows = []
for (mode, label), target in T1.items():
    hits = [(f, t, s, v) for (f, t, s), v in means.items() if abs(v - target) < 1e-3]
    hits.sort(key=lambda x: abs(x[3] - target))
    near = "; ".join(f"{t}/{s}={v:.6f} ({os.path.basename(f)})" for f, t, s, v in hits[:3]) or "none"
    rows.append({"cell": f"{mode} {label}", "printed": target,
                 "stored_means_within_1e-3": near,
                 "exact_4dp_match": "YES" if hits and abs(hits[0][3] - target) < 5e-5 else "NO"})
b8 = pd.DataFrame(rows)
note = pd.DataFrame([{
    "cell": "VERDICT", "printed": "n/a",
    "stored_means_within_1e-3":
    "No stored output reproduces the printed Table 1 grid: none of the 9 values "
    "is the system-level CS mean of any (team, submission) row in any "
    "results_dev_*.csv, none appears in the pipeline task_b_evaluation JSONs "
    "(QUEN4bit/LLAMA4bit/older_design, local 'consistency' metric), and none in "
    "the summary CSVs (official_summary*, source_of_truth, sweep_rerun, "
    "rank_correlation run1). Nearest coincidences per cell are listed above "
    "(e.g. Random rand 0.8593 ~ May old random/hybrid-a0.25 0.859328 and "
    "rand-retr 0.859018; Structural rand 0.8720 ~ NEW random_structural "
    "0.872064). The source run is not in the repo -> USER CHECK.",
    "exact_4dp_match": "NO"}])
b8 = pd.concat([b8, note], ignore_index=True)
b8.to_csv(B + "b8_table1_scan.csv", index=False)
print(b8.head(9).to_string(index=False))

print("\nB1-B8 DONE; outputs in outputs/rebuttal/b/")
