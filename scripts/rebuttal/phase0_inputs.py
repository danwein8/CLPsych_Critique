"""Phase 0 - file mapping check (REBUTTAL_AGENT_PLAN.md).

No re-scoring, no model runs. Existing per-post score files only.

Outputs (all under outputs/rebuttal/phase0/):
  phase0_inputs.csv         system -> output file -> score files -> input type
  phase0_table_recomputed.csv  Table 3/11 rows (CS, P, R, F1) recomputed from
                               the mapped files, with per-value provenance
  phase0_goldrd_check.csv    the expected Gold/Rd Table 3 vs Table 11 mismatch,
                             resolved to files
  phase0_table13_check.csv   Table 13 recomputed from the stored instance
                             scores + provenance verification of those scores
  phase0_table14_check.csv   Table 14 (20b, n=88) recomputed from
                             llm_judge_gptoss_v2 + the 12 human files
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import (JC, JUDGE_20B_PAPER, REPO_ROOT, human_consensus,
                    judge_consensus, out_dir)
from scipy.stats import spearmanr

OUT = out_dir("phase0")
os.chdir(REPO_ROOT)

# ────────────────────────────────────────────────────────────────────────────
# 1. phase0_inputs.csv - the system -> file mapping
# ────────────────────────────────────────────────────────────────────────────
CLUSTER_CS = "outputs/results/results_dev_2026-10-25_22-01-00.csv"
BASE_CS = "outputs/results/results_dev_2026-10-25_23-13-20.csv"
CLUSTER_FID = "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_by_system.csv"
CLUSTER_FID_PER = "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv"

rows = []


def add(paper_name, repo_label, output_file, cs_file, fid_file, input_type,
        prompt_epoch, flags):
    rows.append({
        "paper_name": paper_name, "repo_label": repo_label,
        "output_file": output_file, "cs_score_file": cs_file,
        "fidelity_score_file": fid_file, "input_type": input_type,
        "prompt_epoch": prompt_epoch, "flags": flags,
    })


ST_FLAG = ""
# ST-topN mapping (user-confirmed 2026-11-24; identical to the DISPLAY map in
# figure_generators/figure_generator.py):
ST_NAME = {
    "BLUE": "ST-top1 (BLUE)", "eaionflux": "ST-top2 (70B)",
    "aquarius": "ST-top3 (Aquarius)", "bulusi": "ST-top4 (BULUSI)",
    "ism": "ST-top5 (ISM)", "uottawa_s2": "ST-top6 (uOttawa)",
}
INPUTS = {
    "BLUE": "team submission (own design; summaries regenerated 2026-10-25 from the July 23 run CSV)",
    "bulusi": "gold spans + polarity + 5 retrieved demonstrations (contriever top-50 -> ms-marco rerank); Qwen2.5-72B",
    "aquarius": "gold spans + polarity + 1 retrieved demonstration (BGE argmax); Qwen2.5-32B",
    "ism": "gold spans + gold well-being; 10-candidate summaries, Gaussian KDE selection; Llama-3-8B",
    "uottawa_s2": "post only (no evidence input; prompt engineering); Llama-3.3-70B",
    "eaionflux": "gold spans + gold well-being + 5 retrieved demonstrations (Linq-Embed-Mistral); Llama-3.3-70B",
    "BASELINE": "official shared-task baseline (team design; regenerated 2026-10-25 from the July 23 run CSV)",
}

for label in ["BLUE", "BASELINE", "bulusi", "aquarius", "ism", "uottawa_s2",
              "eaionflux"]:
    st_name = "ST-Baseline" if label == "BASELINE" else ST_NAME[label]
    add(st_name, label, f"eval_systems/{label}.json", CLUSTER_CS,
        CLUSTER_FID_PER, INPUTS[label], "-", ST_FLAG)

# ST-top2 (8B): the human-evaluated EAIonFlux outputs
add("ST-top2 (8B)", "eaionflux_8b", "outputs/eaion_flux/aeion-flux_task-b-k5.json",
    "clpsych2025/evaluation/results/results_dev_2026-06-28_22-44-44.csv",
    "outputs/abcd_fidelity_random/abcd_fidelity_per_summary.csv (EAIonFlux rows)",
    INPUTS["eaionflux"] + " -- June llama3.1:8b run", "old (June run)",
    "THIS is the EAIonFlux version the human raters and both LLM judges scored; "
    "the 70B cluster rerun is the ST-top2 (70B) row")

# Ours rows - old vs new prompt, both mapped
ours = [
    ("Ours Rand/St (old)", "random_structural", "random", "structural",
     "eval_systems/random_structural.json",
     "= clpsych2025/evaluation/official_run/random_structural.json (SHA-identical) - "
     "the file the human raters and both judges scored",
     "old", "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv (OLD_Ours_random-structural)"),
    ("Ours Rand/St (new)", "random_structural_newprompt", "random", "structural",
     "eval_systems/random_structural_newprompt.json",
     "= outputs/sweep_rerun_random/random_structural.json (SHA-identical)",
     "new", CLUSTER_FID_PER),
    ("Ours Gold/St (old)", "gold_structural", "gold", "structural",
     "eval_systems/gold_structural.json",
     "= clpsych2025/evaluation/official_run/gold_structural.json", "old",
     "MISSING: no per-post fidelity for the old-prompt gold structural run"),
    ("Ours Gold/St (new)", "gold_structural_newprompt", "gold", "structural",
     "eval_systems/gold_structural_newprompt.json",
     "= outputs/sweep_rerun/gold_structural.json (SHA-identical)", "new",
     CLUSTER_FID_PER),
    ("Ours Gold/Sem (old)", "gold_semantic", "gold", "semantic",
     "eval_systems/gold_semantic.json",
     "= clpsych2025/evaluation/official_run/gold_semantic.json", "old",
     "MISSING: no per-post fidelity for the old-prompt gold semantic run"),
    ("Ours Gold/Sem (new)", "gold_semantic_newprompt", "gold", "semantic",
     "eval_systems/gold_semantic_newprompt.json",
     "= outputs/sweep_rerun/gold_semantic.json (SHA-identical)", "new",
     CLUSTER_FID_PER),
    ("Ours Gold/Hy a=0.50 (new)", "gold_hybrid-a0.50", "gold", "hybrid-a0.50",
     "eval_systems/gold_hybrid-a0.50.json",
     "= outputs/sweep_rerun/gold_hybrid-a0.50.json (SHA-identical)", "new",
     CLUSTER_FID_PER),
    ("Ours Gold (zero-shot, new)", "gold_zeroshot", "gold", "zeroshot",
     "eval_systems/gold_zeroshot.json",
     "= clpsych2025/evaluation/submissions_dev/gold_zeroshot.json (2026-10-11 run; "
     "the 0.858 May file in official_run/ is the old-prompt zero-shot)", "new",
     CLUSTER_FID_PER),
    ("Ours Gold/Rd", "gold_rand-retr", "gold", "rand-retr",
     "eval_systems/gold_rand-retr.json",
     "regenerated 2026-10-25 from outputs/random_retrieval/task_b_results_gold_random-retrieval_20260917-235059.json",
     "new", "outputs/random_retrieval/abcd_fidelity_per_summary.csv (gold_random_retrieval) + "
     + CLUSTER_FID_PER + " (gold_rand-retr)"),
]
OURS_INPUT = ("post text + surrounding-timeline context posts + extracted evidence spans "
              "labelled with ABCD key + polarity (label source: see paper_name) + gold "
              "well-being score; one-shot adds 1 retrieved demonstration (gold labels in "
              "the demo, condition labels for the target); Qwen2.5-14B")
for name, repo, team, subm, outfile, note, epoch, fidfile in ours:
    add(name, repo, outfile, CLUSTER_CS, fidfile, OURS_INPUT, epoch,
        note + "; Table 14/human-eval 'Ours' = the OLD-prompt random_structural (SHA-verified)"
        if "Rand/St (old)" in name else note)

# Table 9 conditions: 3 label sources x (zeroshot, structural, semantic, a0.25, a0.50, a0.75)
cond_cs_may = "clpsych2025/evaluation/results/results_dev_2026-05-18_13-33-31.csv"
cond_cs_zs = "clpsych2025/evaluation/results/results_dev_2026-10-11_17-44-29.csv"
Q = "outputs/QUEN4bit/official_run/task_b_results_{lab}_{mode}_{ts}.json"
may_ts = {
    ("gold", "structural"): "20260515-162434", ("gold", "semantic"): "20260515-164201",
    ("gold", "hybrid-a0.25"): "20260515-153240", ("gold", "hybrid-a0.50"): "20260515-155001",
    ("gold", "hybrid-a0.75"): "20260515-160716",
    ("predicted", "structural"): "20260515-145735", ("predicted", "semantic"): "20260515-151500",
    ("predicted", "hybrid-a0.25"): "20260515-140546", ("predicted", "hybrid-a0.50"): "20260515-142312",
    ("predicted", "hybrid-a0.75"): "20260515-144028",
    ("random", "structural"): "20260515-175137", ("random", "semantic"): "20260515-180856",
    ("random", "hybrid-a0.25"): "20260515-165937", ("random", "hybrid-a0.50"): "20260515-171652",
    ("random", "hybrid-a0.75"): "20260515-173413",
}
new_files = {
    ("gold", "structural"): ("outputs/sweep_rerun/task_b_results_gold_structural_20260824-010147.json",
                             "clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv"),
    ("gold", "semantic"): ("outputs/sweep_rerun/task_b_results_gold_semantic_20260824-011014.json",
                           "clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv"),
    ("gold", "hybrid-a0.50"): ("outputs/sweep_rerun/task_b_results_gold_hybrid-a0.50_20260824-005325.json",
                               "clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv"),
    ("predicted", "structural"): ("outputs/sweep_rerun/task_b_results_predicted_structural_20260824-002740.json",
                                  "clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv"),
    ("predicted", "semantic"): ("outputs/sweep_rerun/task_b_results_predicted_semantic_20260824-003607.json",
                                "clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv"),
    ("predicted", "hybrid-a0.50"): ("outputs/sweep_rerun/task_b_results_predicted_hybrid-a0.50_20260824-001922.json",
                                    "clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv"),
    ("random", "structural"): ("outputs/sweep_rerun_random/task_b_results_random_structural_20260825-151157.json",
                               "clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv"),
}
fid_avail = {
    ("gold", "zeroshot"): "outputs/abcd_fidelity_zeroshot_wilcoxon/abcd_fidelity_per_summary.csv",
    ("predicted", "zeroshot"): "outputs/abcd_fidelity_zeroshot_wilcoxon/abcd_fidelity_per_summary.csv",
    ("random", "zeroshot"): "outputs/abcd_fidelity_zeroshot_wilcoxon/abcd_fidelity_per_summary.csv",
    ("gold", "structural"): "outputs/abcd_fidelity_wilcoxon/abcd_fidelity_per_summary.csv",
    ("predicted", "structural"): "outputs/abcd_fidelity_wilcoxon/abcd_fidelity_per_summary.csv",
    ("random", "structural"): "outputs/abcd_fidelity_wilcoxon/abcd_fidelity_per_summary.csv",
    ("gold", "semantic"): "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv (NEW_gold_semantic)",
    ("predicted", "semantic"): "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv (NEW_predicted_semantic)",
    ("gold", "hybrid-a0.50"): "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv (NEW_gold_hybrid-a0.50)",
    ("predicted", "hybrid-a0.50"): "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv (NEW_predicted_hybrid-a0.50)",
}
for lab in ["gold", "predicted", "random"]:
    for mode in ["zeroshot", "structural", "semantic", "hybrid-a0.25",
                 "hybrid-a0.50", "hybrid-a0.75"]:
        if mode == "zeroshot":
            if lab == "random":
                out_f = "clpsych2025/evaluation/official_run/random_zeroshot.json (submission; the task_b_results output file for the random zero-shot run was not kept)"
                cs_f = cond_cs_zs
            else:
                out_f = (f"outputs/zeroshot_rerun/task_b_results_{lab}_zeroshot_"
                         + ("20261011-173422" if lab == "gold" else "20261011-174328") + ".json")
                cs_f = cond_cs_zs
            epoch = "new (2026-10-11 run)"
        elif (lab, mode) in new_files:
            out_f, cs_f = new_files[(lab, mode)]
            epoch = "new (Aug 2026 sweep)"
        else:
            out_f = Q.format(lab=lab, mode=mode, ts=may_ts[(lab, mode)])
            cs_f = cond_cs_may
            epoch = "old (May 15 run)"
        fid_f = fid_avail.get((lab, mode), "MISSING: per-post fidelity never computed for this condition")
        flag = "" if (lab, mode) in fid_avail else "gap for F2: needs an NLI fidelity run before the pooled one-shot test"
        add(f"Table 9: {lab} x {mode}", f"{lab}_{mode}", out_f, cs_f, fid_f,
            OURS_INPUT.replace("label source: see paper_name", f"label source: {lab}"),
            epoch, flag)

# rand-retr conditions (label source x random retrieval)
for lab, ts, cs in [
    ("gold", "20260917-235059", "clpsych2025/evaluation/results/results_dev_2026-09-17_23-51-55.csv"),
    ("predicted", "20261011-183945", "clpsych2025/evaluation/results/results_dev_2026-10-11_18-48-39.csv"),
    ("random", "20261011-184802", "clpsych2025/evaluation/results/results_dev_2026-10-11_18-48-39.csv"),
]:
    fid = ("outputs/random_retrieval/abcd_fidelity_per_summary.csv (gold_random_retrieval)"
           if lab == "gold" else "MISSING: per-post fidelity for this rand-retr condition")
    add(f"rand-retr: {lab}", f"{lab}_rand-retr",
        f"outputs/random_retrieval/task_b_results_{lab}_random-retrieval_{ts}.json",
        cs, fid, OURS_INPUT.replace("label source: see paper_name", f"label source: {lab}")
        + "; demonstration retrieved randomly (seed 42)", "new", "")

# degenerate baselines
for name, repo, cs in [
    ("Gold (gold summary)", "gold-summary", BASE_CS),
    ("Constant-B (16-word)", "constant", BASE_CS),
    ("Constant-C (21-word timeline)", "constant_timeline", BASE_CS),
    ("Empty", "empty", BASE_CS),
    ("gold_timeline", "gold_timeline", BASE_CS),
]:
    add(name, repo, f"eval_systems/baseline_{repo}.json" if "summary" in repo or repo == "constant" or repo == "empty"
        else f"eval_systems/{repo}.json",
        cs, CLUSTER_FID_PER,
        "no generation: fixed text (constant/empty) or gold summary at post/timeline level",
        "-", "")

pd.DataFrame(rows).to_csv(os.path.join(OUT, "phase0_inputs.csv"), index=False)
print(f"wrote phase0_inputs.csv ({len(rows)} rows)")

# ────────────────────────────────────────────────────────────────────────────
# 2. phase0_table_recomputed.csv - Table 3/11 rows (CS, P, R, F1)
# ────────────────────────────────────────────────────────────────────────────
cs_off = pd.read_csv("outputs/results/official_summary_task_b_all.csv")
cs_off = cs_off.set_index("system")["post_mean_consistency_gold"].to_dict()


def cs_from(results_file, team, subm):
    df = pd.read_csv(results_file)
    df = df[(df["metric"] == "post_mean_consistency_gold")
            & (df["team_name"] == team) & (df["submission_id"] == subm)
            & (df["task"].astype(str) == "B")]
    return df["value"].mean()


fid_cluster = pd.read_csv(CLUSTER_FID).set_index("system")


def fid_local(file, system):
    df = pd.read_csv(file)
    df["system"] = df["system"].astype(str).str.strip()
    r = df[df["system"] == system].iloc[0]
    return r["recall"], r["precision"], r["f1"], file


trows = []


def add_table(paper_name, cs, cs_src, fid, epoch, flags):
    r, p, f1, src = fid
    trows.append({
        "paper_name": paper_name, "cs": round(cs, 6) if cs == cs else cs,
        "cs_source": cs_src, "recall": round(r, 6), "precision": round(p, 6),
        "f1": round(f1, 6), "fidelity_source": src, "prompt_epoch": epoch,
        "flags": flags,
    })


CS_LABEL = {"BASELINE": "official_baseline", "constant": "constant_post",
            "gold-summary": "gold"}
for label in ["BLUE", "BASELINE", "bulusi", "aquarius", "ism", "uottawa_s2",
              "eaionflux"]:
    paper_name = "ST-Baseline" if label == "BASELINE" else ST_NAME[label]
    flags = ""
    add_table(paper_name, cs_off[CS_LABEL.get(label, label)],
              "outputs/results/official_summary_task_b_all.csv",
              (fid_cluster.loc[label, "recall"], fid_cluster.loc[label, "precision"],
               fid_cluster.loc[label, "f1"], CLUSTER_FID), "-", flags)

# ST-top2 (8B)
add_table("ST-top2 (8B)",
          cs_from("clpsych2025/evaluation/results/results_dev_2026-06-28_22-44-44.csv",
                  "aeion-flux", "task-b-k5"),
          "results_dev_2026-06-28_22-44-44.csv",
          fid_local("outputs/abcd_fidelity_random/abcd_fidelity_by_system.csv", "EAIonFlux"),
          "old (June run)", "human-eval/judge version")
add_table("ST-top2 (70B)", cs_off["eaionflux"],
          "outputs/results/official_summary_task_b_all.csv",
          (fid_cluster.loc["eaionflux", "recall"], fid_cluster.loc["eaionflux", "precision"],
           fid_cluster.loc["eaionflux", "f1"], CLUSTER_FID), "-", "")

# Ours rows - both epochs, CS and fidelity from their own files
add_table("Ours Rand/St (old)",
          cs_off["random_structural"], "official_summary_task_b_all.csv (OLD-prompt row)",
          fid_local("outputs/abcd_fidelity/abcd_fidelity_by_system.csv", "OLD_Ours_random-structural"),
          "old", "the version humans+judges scored (SHA = official_run/random_structural.json)")
add_table("Ours Rand/St (new)",
          cs_from("clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv",
                  "random", "structural"),
          "results_dev_2026-08-25_15-13-31.csv (NEW-prompt row)",
          (fid_cluster.loc["random_structural", "recall"], fid_cluster.loc["random_structural", "precision"],
           fid_cluster.loc["random_structural", "f1"], CLUSTER_FID), "new",
          "cluster fidelity table's 'random_structural' = the NEW-prompt file")
add_table("Ours Gold/St (old)", cs_off["gold_structural"],
          "official_summary_task_b_all.csv (OLD-prompt row)",
          (float("nan"), float("nan"), float("nan"),
           "MISSING: no fidelity computed for old-prompt gold structural"), "old", "")
add_table("Ours Gold/St (new)",
          cs_from("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv",
                  "gold", "structural"),
          "results_dev_2026-08-24_10-01-06.csv (NEW-prompt row)",
          (fid_cluster.loc["gold_structural", "recall"], fid_cluster.loc["gold_structural", "precision"],
           fid_cluster.loc["gold_structural", "f1"], CLUSTER_FID), "new", "")
add_table("Ours Gold/Sem (old)", cs_off["gold_semantic"],
          "official_summary_task_b_all.csv (OLD-prompt row)",
          (float("nan"), float("nan"), float("nan"),
           "MISSING: no fidelity computed for old-prompt gold semantic"), "old", "")
add_table("Ours Gold/Sem (new)",
          cs_from("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv",
                  "gold", "semantic"),
          "results_dev_2026-08-24_10-01-06.csv (NEW-prompt row)",
          (fid_cluster.loc["gold_semantic", "recall"], fid_cluster.loc["gold_semantic", "precision"],
           fid_cluster.loc["gold_semantic", "f1"], CLUSTER_FID), "new", "")
add_table("Ours Gold/Hy a=0.50 (new)",
          cs_from("clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv",
                  "gold", "hybrid-a0.50"),
          "results_dev_2026-08-26_21-47-06.csv",
          (fid_cluster.loc["gold_hybrid-a0.50", "recall"], fid_cluster.loc["gold_hybrid-a0.50", "precision"],
           fid_cluster.loc["gold_hybrid-a0.50", "f1"], CLUSTER_FID), "new", "")
add_table("Ours Gold zero-shot (new)",
          cs_from("clpsych2025/evaluation/results/results_dev_2026-10-11_17-44-29.csv",
                  "gold", "zeroshot"),
          "results_dev_2026-10-11_17-44-29.csv",
          (fid_cluster.loc["gold_zeroshot", "recall"], fid_cluster.loc["gold_zeroshot", "precision"],
           fid_cluster.loc["gold_zeroshot", "f1"], CLUSTER_FID), "new", "")
add_table("Ours Gold/Rd", cs_off["gold_rand-retr"],
          "official_summary_task_b_all.csv",
          (fid_cluster.loc["gold_rand-retr", "recall"], fid_cluster.loc["gold_rand-retr", "precision"],
           fid_cluster.loc["gold_rand-retr", "f1"], CLUSTER_FID), "new",
          "see phase0_goldrd_check.csv")
BASELINE_PAPER_NAME = {"gold-summary": "Gold", "constant": "Constant-B",
                       "empty": "Empty", "constant_timeline": "Constant-C",
                       "gold_timeline": "Gold (TL)"}
for b in ["gold-summary", "constant", "empty", "constant_timeline", "gold_timeline"]:
    nm = cs_off[CS_LABEL.get(b, b)]
    add_table(BASELINE_PAPER_NAME[b], nm,
              "outputs/results/official_summary_task_b_all.csv",
              (fid_cluster.loc[b, "recall"], fid_cluster.loc[b, "precision"],
               fid_cluster.loc[b, "f1"], CLUSTER_FID), "-", "")

pd.DataFrame(trows).to_csv(os.path.join(OUT, "phase0_table_recomputed.csv"),
                          index=False)
print(f"wrote phase0_table_recomputed.csv ({len(trows)} rows)")

# ────────────────────────────────────────────────────────────────────────────
# 3. phase0_goldrd_check.csv
# ────────────────────────────────────────────────────────────────────────────
grows = []
for file, system in [
    ("outputs/random_retrieval/abcd_fidelity_by_system.csv", "gold_random_retrieval"),
    ("outputs/sweep_rerun_random/abcd_fidelity_by_system.csv", "gold_random_retrieval"),
    ("outputs/abcd_fidelity_random/abcd_fidelity_by_system.csv", "NEW_random_structural"),
    (CLUSTER_FID, "gold_rand-retr"),
]:
    df = pd.read_csv(file)
    df["system"] = df["system"].astype(str).str.strip()
    r = df[df["system"] == system].iloc[0]
    grows.append({
        "file": file, "system_row": system,
        "recall": round(r["recall"], 6), "precision": round(r["precision"], 6),
        "f1": round(r["f1"], 6),
        "matches": "Table 3 (P .60 R .58 F1 .50)" if abs(r["precision"] - 0.60) < 0.005 and abs(r["recall"] - 0.58) < 0.005
        else ("Table 11 (R .609 P .529 F1 .469)" if abs(r["recall"] - 0.609) < 0.0005 and abs(r["f1"] - 0.469) < 0.0005
              else "neither"),
    })
pd.DataFrame(grows).to_csv(os.path.join(OUT, "phase0_goldrd_check.csv"),
                           index=False)
print("wrote phase0_goldrd_check.csv")

# ────────────────────────────────────────────────────────────────────────────
# 4. Table 13 recompute + provenance verification
# ────────────────────────────────────────────────────────────────────────────
METRIC_COLS = ["post_max_contradiction_evidence", "post_max_contradiction_gold",
               "post_max_entailment_evidence", "post_max_entailment_gold",
               "post_mean_consistency_evidence", "post_mean_consistency_gold"]


def table13_check(scores_csv, corr_csv, rater_label):
    scores = pd.read_csv(scores_csv)
    stored = pd.read_csv(corr_csv)
    rater_cols = [c for c in scores.columns if c.startswith("human::")]
    out = []
    for hc in rater_cols:
        for mc in METRIC_COLS:
            pair = scores[[hc, mc]].dropna()
            if len(pair) >= 3 and pair[hc].nunique() > 1 and pair[mc].nunique() > 1:
                rho, p = spearmanr(pair[hc], pair[mc])
            else:
                rho, p = float("nan"), float("nan")
            srow = stored[(stored["human"] == hc) & (stored["metric"] == mc)]
            if len(srow):
                srho, sn, sp = srow["rho"].iloc[0], int(srow["n"].iloc[0]), srow["p_value"].iloc[0]
                if len(pair) == sn and abs(rho - srho) < 1e-6:
                    ok = True
                elif len(pair) == sn and abs(-rho - srho) < 1e-6:
                    ok, rho, p = "flipped_sign", -rho, -p
                elif len(pair) == sn and abs(rho - srho) < 2e-3:
                    # stored correlations were computed from unrounded scores;
                    # instance_scores.csv stores round(6) values, which can flip
                    # near-tied ranks in q3b/q3d (fraction-derived means)
                    ok = "match_within_rounding"
                else:
                    ok = False
                out.append({"rater_set": rater_label, "human": hc, "metric": mc,
                            "n": len(pair), "rho_recomputed": round(rho, 6),
                            "rho_stored": srho, "p_recomputed": p,
                            "n_stored": sn, "match": ok})
            else:
                out.append({"rater_set": rater_label, "human": hc, "metric": mc,
                            "n": len(pair), "rho_recomputed": round(rho, 6),
                            "rho_stored": float("nan"), "p_recomputed": p,
                            "n_stored": -1, "match": "no stored row"})
    return pd.DataFrame(out), scores


t13h, scores_h = table13_check(
    "outputs/final_analysis/human_vs_metrics/instance_scores.csv",
    "outputs/final_analysis/human_vs_metrics/instance_correlations.csv", "human_vs_metrics")
t13j, scores_j = table13_check(
    "outputs/final_analysis/mistral_judge/instance_scores.csv",
    "outputs/final_analysis/mistral_judge/instance_correlations.csv", "mistral_judge (20b judge as rater)")
t13 = pd.concat([t13h, t13j], ignore_index=True)
t13.to_csv(os.path.join(OUT, "phase0_table13_check.csv"), index=False)
print("wrote phase0_table13_check.csv")
for lbl, df in [("human_vs_metrics", t13h), ("mistral_judge", t13j)]:
    print(f"  {lbl}: {len(df)} cells, exact={int((df['match'] == True).sum())}, "
          f"within_rounding={int((df['match'] == 'match_within_rounding').sum())}, "
          f"flipped={int((df['match'] == 'flipped_sign').sum())}, "
          f"mismatch={int((df['match'] == False).sum())}, "
          f"no_row={int((df['match'] == 'no stored row').sum())}")

# provenance of the instance scores: verify metrics + rater columns against sources
prov = []
# (a) verify mistral_judge rater columns == the 20b judge run
jc20 = pd.read_csv(JUDGE_20B_PAPER)
jc20["post_id"] = jc20["post_id"].astype(str)
sysmap = {"aeion-flux_task-b-k5": "EAIonFlux",
          "baseline-task-b_baseline-task-b": "Official_baseline",
          "blue-task-b_blue-task-b": "BLUE", "random_structural": "Ours"}
sj = scores_j.copy()
sj["system"] = sj["system"].map(sysmap)
merged = sj.merge(jc20, left_on=["system", "instance"], right_on=["system", "post_id"])
for c in JC:
    col = "human::" + c
    if col in merged.columns and c in merged.columns:
        a = pd.to_numeric(merged[col], errors="coerce")
        b = pd.to_numeric(merged[c], errors="coerce")
        both = a.notna() & b.notna()
        prov.append({"check": "mistral_judge instance_scores vs llm_judge_gptoss_v2/llm_judge.csv",
                     "column": c, "n_both": int(both.sum()),
                     "max_abs_diff": float((a[both] - b[both]).abs().max()) if both.any() else float("nan")})
# (b) verify human_vs_metrics rater columns == 3-rater consensus
hcons = human_consensus().reset_index()
sh = scores_h.copy()
sh["system"] = sh["system"].map(sysmap)
merged2 = sh.merge(hcons, left_on=["system", "instance"], right_on=["system", "post_id"])
for c in JC:
    col = "human::" + c
    a = pd.to_numeric(merged2[col], errors="coerce")
    b = pd.to_numeric(merged2[c], errors="coerce")
    both = a.notna() & b.notna()
    prov.append({"check": "human_vs_metrics instance_scores vs 12-file 3-rater consensus",
                 "column": c, "n_both": int(both.sum()),
                 "max_abs_diff": float((a[both] - b[both]).abs().max()) if both.any() else float("nan")})
# (c) which random_structural (old/new) the metrics columns hold
rs = scores_h[scores_h["system"] == "random_structural"]
for tag, f, team, subm in [
    ("old (results_dev_2026-10-25_22-01-00)", "outputs/results/results_dev_2026-10-25_22-01-00.csv", "random", "structural"),
    ("new (results_dev_2026-08-25_15-13-31)", "clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv", "random", "structural"),
]:
    df = pd.read_csv(f)
    df = df[(df["metric"] == "post_mean_consistency_gold") & (df["team_name"] == team)
            & (df["submission_id"] == subm) & (df["task"].astype(str) == "B")]
    df["post_id"] = df["post_id"].astype(str)
    m = rs.merge(df[["post_id", "value"]], left_on="instance", right_on="post_id")
    prov.append({"check": f"human_vs_metrics random_structural CS vs {tag}",
                 "column": "post_mean_consistency_gold", "n_both": len(m),
                 "max_abs_diff": round(float(abs(m["post_mean_consistency_gold"] - m["value"]).max()), 6)})

# (d) the q3c consensus difference: Table 13 vs Table 14
sh2 = scores_h.copy()
sh2["system"] = sh2["system"].map(sysmap)
m3 = sh2.merge(hcons, left_on=["system", "instance"], right_on=["system", "post_id"])
a3 = pd.to_numeric(m3["human::q3c_unsupported_elements"], errors="coerce")
b3 = pd.to_numeric(m3["q3c_unsupported_elements"], errors="coerce")
d3 = (a3 - b3).abs()
prov.append({"check": "human_vs_metrics q3c vs 12-file 3-rater consensus: items differing > 0.25",
             "column": "q3c_unsupported_elements", "n_both": int((d3 > 0.25).sum()),
             "max_abs_diff": round(float(d3.max()), 6)})
pd.DataFrame(prov).to_csv(os.path.join(OUT, "phase0_instance_scores_provenance.csv"),
                          index=False)
print("wrote phase0_instance_scores_provenance.csv")

# ────────────────────────────────────────────────────────────────────────────
# 5. Table 14 recompute (20b judge, n=88)
# ────────────────────────────────────────────────────────────────────────────
from judge_agreement import icc_full  # noqa: E402

hcons = human_consensus()
jcons = judge_consensus(JUDGE_20B_PAPER)
merged = pd.DataFrame(index=hcons.index)
for c in JC:
    merged[c + "_h"] = hcons[c]
    merged[c + "_j"] = jcons[c]
merged = merged.dropna()
paper = pd.read_csv("outputs/final_analysis/mistral_judge/judge_agreement.csv")
out = []
for c in JC:
    icc = icc_full(merged[[c + "_h", c + "_j"]].to_numpy())
    rho, p = spearmanr(merged[c + "_h"], merged[c + "_j"])
    prow = paper[paper["question"] == c].iloc[0]
    out.append({
        "question": c, "n": len(merged), "n_paper": int(prow["n"]),
        "icc2_1": round(icc["ICC2_1"], 6), "icc2_1_paper": prow["ICC2_1"],
        "spearman_rho": round(rho, 6), "spearman_rho_paper": prow["spearman_rho"],
        "spearman_p": p, "spearman_p_paper": prow["spearman_p"],
        "match": bool(len(merged) == int(prow["n"]) and abs(icc["ICC2_1"] - prow["ICC2_1"]) < 5e-4
                      and abs(rho - prow["spearman_rho"]) < 5e-4),
    })
pd.DataFrame(out).to_csv(os.path.join(OUT, "phase0_table14_check.csv"), index=False)
print("wrote phase0_table14_check.csv")
print(pd.DataFrame(out)[["question", "n", "match"]].to_string(index=False))

# ────────────────────────────────────────────────────────────────────────────
# 6. Follow-up (2026-11-24): Table 13 recomputed with the CORRECTED human
#    consensus (3 raters, q3c typo-alias applied - the Table 14 consensus),
#    against the paper's stored correlations. The paper's Table 13 q3c column
#    for Ours used a 2-rater consensus (sophie's typo column not aliased).
# ────────────────────────────────────────────────────────────────────────────
hcons2 = human_consensus().reset_index()
scores_h2 = pd.read_csv("outputs/final_analysis/human_vs_metrics/instance_scores.csv")
sysmap2 = {"aeion-flux_task-b-k5": "EAIonFlux",
           "baseline-task-b_baseline-task-b": "Official_baseline",
           "blue-task-b_blue-task-b": "BLUE", "random_structural": "Ours"}
scores_h2["sys"] = scores_h2["system"].map(sysmap2)
jm = scores_h2.merge(hcons2, left_on=["sys", "instance"],
                     right_on=["system", "post_id"])
stored13 = pd.read_csv("outputs/final_analysis/human_vs_metrics/instance_correlations.csv")
corr_rows = []
for c in JC:
    for mc in METRIC_COLS:
        pair = jm[[mc, c]].dropna()
        if len(pair) >= 3 and pair[c].nunique() > 1 and pair[mc].nunique() > 1:
            rho, p = spearmanr(pair[c], pair[mc])
        else:
            rho, p = float("nan"), float("nan")
        srow = stored13[(stored13["human"] == "human::" + c) & (stored13["metric"] == mc)]
        rho_paper = float(srow["rho"].iloc[0]) if len(srow) else float("nan")
        corr_rows.append({
            "question": c, "metric": mc, "n": len(pair),
            "rho_corrected_consensus": round(rho, 6), "rho_paper": rho_paper,
            "delta": round(rho - rho_paper, 6) if rho == rho else float("nan"),
            "changed": abs(rho - rho_paper) > 1e-6 if rho == rho else True,
            "p_value": p,
        })
t13c = pd.DataFrame(corr_rows)
t13c.to_csv(os.path.join(OUT, "phase0_table13_q3c_corrected.csv"), index=False)
print("\nwrote phase0_table13_q3c_corrected.csv")
changed = t13c[t13c["changed"]]
print(f"  cells changed vs paper: {len(changed)} (expect the 6 q3c cells)")
print(changed[["question", "metric", "rho_corrected_consensus", "rho_paper",
               "delta"]].to_string(index=False))

print("\nPhase 0 DONE")
