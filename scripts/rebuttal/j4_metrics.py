"""J4 support - per-system metrics assembly for the J4 judge outputs.

Maps each of the 18 J4 systems to its per-post official-scorer metrics
(CS/CT/EA vs gold and evidence) and per-post ABCD-fidelity values, from the
same run that produced each system's summaries:

  ST systems (cluster 2026-10-25): outputs/results/results_dev_2026-10-25_22-01-00.csv
  ST-top2 (8B) (June run): clpsych2025/evaluation/results/results_dev_2026-06-28_22-44-44.csv
  Ours (NEW-prompt files): the Aug/Oct results CSVs of the runs behind
    eval_systems/*_newprompt.json / gold_zeroshot / gold_rand-retr
  Gold (summary), Constant-B/C: outputs/results/results_dev_2026-10-25_23-13-20.csv
  Constant-U1..U3: clpsych2025/evaluation/results/results_dev_2026-11-24_20-54-40.csv
  fidelity: cluster run outputs/abcd_fidelity_full_20261029-143512/...,
            8B row from outputs/abcd_fidelity_random/...,
            U1-3 from outputs/abcd_fidelity_constants_u/ (scored 2026-11-24).

The judge system labels are the ones in outputs/j4_allsys/llm_judge.csv.
"""

import os

import pandas as pd

CLUSTER_RESULTS = "outputs/results/results_dev_2026-10-25_22-01-00.csv"
BASELINE_RESULTS = "outputs/results/results_dev_2026-10-25_23-13-20.csv"
EIGHTB_RESULTS = "clpsych2025/evaluation/results/results_dev_2026-06-28_22-44-44.csv"
U_RESULTS = "clpsych2025/evaluation/results/results_dev_2026-11-24_20-54-40.csv"

CLUSTER_FID = "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv"
RANDOM_FID = "outputs/abcd_fidelity_random/abcd_fidelity_per_summary.csv"
U_FID = "outputs/abcd_fidelity_constants_u/abcd_fidelity_per_summary.csv"

# judge label -> (results csv, team, submission, fidelity file, fidelity row)
SOURCES = {
    "ST-Baseline": (CLUSTER_RESULTS, "BASELINE", "BASELINE", CLUSTER_FID, "BASELINE"),
    "ST-top1 (BLUE)": (CLUSTER_RESULTS, "BLUE", "BLUE", CLUSTER_FID, "BLUE"),
    "ST-top2 (70B)": (CLUSTER_RESULTS, "eaionflux", "eaionflux", CLUSTER_FID, "eaionflux"),
    "ST-top2 (8B)": (EIGHTB_RESULTS, "aeion-flux", "task-b-k5", RANDOM_FID, "EAIonFlux"),
    "ST-top3 (Aquarius)": (CLUSTER_RESULTS, "aquarius", "aquarius", CLUSTER_FID, "aquarius"),
    "ST-top4 (BULUSI)": (CLUSTER_RESULTS, "bulusi", "bulusi", CLUSTER_FID, "bulusi"),
    "ST-top5 (ISM)": (CLUSTER_RESULTS, "ism", "ism", CLUSTER_FID, "ism"),
    "ST-top6 (uOttawa)": (CLUSTER_RESULTS, "uottawa", "s2", CLUSTER_FID, "uottawa_s2"),
    "Ours Rand/St": ("clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv",
                     "random", "structural", CLUSTER_FID, "random_structural"),
    "Ours Gold/St": ("clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv",
                     "gold", "structural", CLUSTER_FID, "gold_structural"),
    "Ours Gold/Rd": ("clpsych2025/evaluation/results/results_dev_2026-09-17_23-51-55.csv",
                     "gold", "rand-retr", CLUSTER_FID, "gold_rand-retr"),
    "Ours Gold (ZS)": ("clpsych2025/evaluation/results/results_dev_2026-10-11_17-44-29.csv",
                        "gold", "zeroshot", CLUSTER_FID, "gold_zeroshot"),
    "Ours Gold (ZS)": ("clpsych2025/evaluation/results/results_dev_2026-10-11_17-44-29.csv",
                        "gold", "zeroshot", CLUSTER_FID, "gold_zeroshot"),
    "Gold (summary)": (BASELINE_RESULTS, "gold-summary", "gold-summary",
                       CLUSTER_FID, "gold-summary"),
    "Constant-B": (BASELINE_RESULTS, "constant-post", "constant-post",
                   CLUSTER_FID, "constant"),
    "Constant-C": (BASELINE_RESULTS, "constant-timeline", "constant-timeline",
                   CLUSTER_FID, "constant_timeline"),
    "Constant-U1": (U_RESULTS, "constant-u1", "constant-u1", U_FID, "constant-u1"),
    "Constant-U2": (U_RESULTS, "constant-u2", "constant-u2", U_FID, "constant-u2"),
    "Constant-U3": (U_RESULTS, "constant-u3", "constant-u3", U_FID, "constant-u3"),
}

REAL_SYSTEMS = ["ST-Baseline", "ST-top1 (BLUE)", "ST-top2 (70B)", "ST-top2 (8B)",
                "ST-top3 (Aquarius)", "ST-top4 (BULUSI)", "ST-top5 (ISM)",
                "ST-top6 (uOttawa)", "Ours Rand/St", "Ours Gold/St",
                "Ours Gold/Rd", "Ours Gold (ZS)"]
NON_ORACLE_7 = ["ST-Baseline", "ST-top1 (BLUE)", "ST-top2 (70B)",
                "ST-top3 (Aquarius)", "ST-top4 (BULUSI)", "ST-top5 (ISM)",
                "ST-top6 (uOttawa)"]

OFFICIAL_METRICS = {
    "post_mean_consistency_gold": "cs_gold",
    "post_mean_consistency_evidence": "cs_evidence",
    "post_max_contradiction_gold": "ct_gold",
    "post_max_contradiction_evidence": "ct_evidence",
    "post_max_entailment_gold": "ea_gold",
    "post_max_entailment_evidence": "ea_evidence",
}
OFFICIAL_CSV = {v: k for k, v in OFFICIAL_METRICS.items()}


def load_official(results_csv, team, submission):
    df = pd.read_csv(results_csv)
    df = df[(df["team_name"] == team) & (df["submission_id"] == submission)
            & (df["task"].astype(str) == "B") & (df["metric"].isin(OFFICIAL_METRICS))]
    wide = df.pivot_table(index="post_id", columns="metric", values="value")
    wide = wide.rename(columns=OFFICIAL_METRICS)
    wide.index = wide.index.astype(str)
    assert len(wide) == 199, f"{results_csv} {team}/{submission}: {len(wide)} posts"
    return wide


def load_fidelity(fid_csv, system_row):
    df = pd.read_csv(fid_csv)
    df["system"] = df["system"].astype(str).str.strip()
    sub = df[df["system"] == system_row].set_index("post_id")
    assert len(sub) == 199, f"{fid_csv}:{system_row}: {len(sub)} posts"
    return sub[["precision", "recall", "f1", "n_asserted"]].rename(
        columns={"precision": "fid_precision", "recall": "fid_recall",
                 "f1": "fid_f1"})


def system_metrics():
    """Tidy per-(system, post) metric table for all 18 systems."""
    frames = []
    for system, (rc, team, subm, fidf, fidrow) in SOURCES.items():
        off = load_official(rc, team, subm)
        fid = load_fidelity(fidf, fidrow)
        m = off.join(fid, how="outer")
        m["system"] = system
        m = m.reset_index().rename(columns={"index": "post_id"})
        frames.append(m)
    out = pd.concat(frames, ignore_index=True)
    out["post_id"] = out["post_id"].astype(str)
    return out


def sanity_check(metrics):
    """System CS means must reproduce the official summary for the cluster
    systems, and the known NEW-prompt CS means for the ours rows."""
    off = pd.read_csv("outputs/results/official_summary_task_b_all.csv").set_index("system")
    checks = {"ST-top1 (BLUE)": "BLUE", "ST-Baseline": "official_baseline",
              "ST-top2 (70B)": "eaionflux", "Gold (summary)": "gold",
              "Constant-B": "constant_post", "Constant-C": "constant_timeline"}
    for sys_label, off_label in checks.items():
        ours = metrics[metrics["system"] == sys_label]["cs_gold"].mean()
        ref = off.loc[off_label, "post_mean_consistency_gold"]
        assert abs(ours - ref) < 5e-4, f"{sys_label}: {ours} vs {ref}"
    # 8B CS must match the June run's known mean
    b8 = metrics[metrics["system"] == "ST-top2 (8B)"]["cs_gold"].mean()
    assert abs(b8 - 0.894) < 5e-4, b8
    # ours rows are the NEW-prompt files: known official CS values
    for sys_label, ref in [("Ours Rand/St", 0.872100), ("Ours Gold/St", 0.870600),
                           ("Ours Gold/Rd", 0.867600), ("Ours Gold (ZS)", 0.874300)]:
        ours = metrics[metrics["system"] == sys_label]["cs_gold"].mean()
        assert abs(ours - ref) < 5e-4, f"{sys_label}: {ours} vs {ref}"
    print("[j4_metrics] sanity checks passed (CS means reproduce)")
