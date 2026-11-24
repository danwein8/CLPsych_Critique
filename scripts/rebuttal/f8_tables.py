"""F8 - table regeneration (REBUTTAL_AGENT_PLAN.md, W12 / R3-2).

Renders, from the source CSVs (3 decimals, unrounded inputs):
  - Table 3 (paper row set, the duplicate 'ST-top5' row relabeled ST-top4 =
    BULUSI) + an extended version adding ST-top2 (70B);
  - a CORRECTED Table 11: the stale 'Gold/Rd' row relabeled Ours Rand/St, the
    correct Gold/Rd row (cluster gold_rand-retr) added, and ST-top2 (8B) and
    ST-top2 (70B) as separate labelled rows;
  - Table 14 with 20b and 120b columns;
plus a mismatch report against the paper's current rows
(paper_tables_current.txt), cell by cell at the paper's rounding.

Value sources (Phase 0 verified):
  CS/CT/EA: outputs/results/official_summary_task_b_all.csv (old-prompt ours
  rows + 13 systems + baselines); new-prompt ours rows and ST-top2 (8B) from
  their per-post results_dev CSVs (2026-08-24/25/26, 2026-06-28). EA =
  post_max_entailment_evidence, falling back to post_max_entailment_gold for
  the Gold row (evidence variant is NaN there) - exactly what the paper shows.
  Fidelity R/P/F1: outputs/abcd_fidelity_full_20261029-143512 (cluster;
  ours rows = NEW-prompt files) except ST-top2 (8B) which was never
  cluster-scored -> outputs/abcd_fidelity_random (local) and
  Ours Pred/St -> outputs/abcd_fidelity (local NEW_predicted_structural).

Outputs (outputs/rebuttal/f8/): f8_tables/*.tex + f8_mismatch_report.csv
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, out_dir

OUT = out_dir("f8")
TEX = os.path.join(OUT, "f8_tables")
os.makedirs(TEX, exist_ok=True)
os.chdir(REPO_ROOT)

CLUSTER_FID = "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_by_system.csv"
LOCAL_FID_RANDOM = "outputs/abcd_fidelity_random/abcd_fidelity_by_system.csv"
LOCAL_FID_SWEEP = "outputs/abcd_fidelity/abcd_fidelity_by_system.csv"

off = pd.read_csv("outputs/results/official_summary_task_b_all.csv").set_index("system")
fid_c = pd.read_csv(CLUSTER_FID)
fid_c["system"] = fid_c["system"].astype(str).str.strip()
fid_c = fid_c.set_index("system")


def from_results(path, team, subm):
    df = pd.read_csv(path)
    df = df[(df["team_name"] == team) & (df["submission_id"] == subm)
            & (df["task"].astype(str) == "B")]
    out = {}
    for metric, key in [("post_mean_consistency_gold", "cs"),
                        ("post_max_contradiction_gold", "ct"),
                        ("post_max_entailment_evidence", "ea"),
                        ("post_max_entailment_gold", "ea_gold")]:
        out[key] = df[df["metric"] == metric]["value"].mean()
    return out


def off_row(system):
    r = off.loc[system]
    ea = r["post_max_entailment_evidence"]
    ea = ea if ea == ea else r["post_max_entailment_gold"]
    return {"cs": r["post_mean_consistency_gold"],
            "ct": r["post_max_contradiction_gold"], "ea": ea}


def fid(source, system):
    r = (fid_c if source == "cluster" else
         pd.read_csv(LOCAL_FID_RANDOM if source == "random" else LOCAL_FID_SWEEP)
         .set_index("system")).loc[system]
    return {"r": r["recall"], "p": r["precision"], "f1": r["f1"]}


V = {}
# shared-task systems + baselines from the official summary + cluster fidelity
# (official-summary label, cluster-fidelity label) differ for the baseline
for name, offrow, fidrow in [
    ("ST-top1 (BLUE)", "BLUE", "BLUE"), ("ST-Baseline", "official_baseline", "BASELINE"),
    ("ST-top2 (70B)", "eaionflux", "eaionflux"), ("ST-top3 (Aquarius)", "aquarius", "aquarius"),
    ("ST-top4 (BULUSI)", "bulusi", "bulusi"), ("ST-top5 (ISM)", "ism", "ism"),
    ("ST-top6 (uOttawa)", "uottawa_s2", "uottawa_s2"), ("Gold", "gold", "gold-summary"),
    ("Constant-B", "constant_post", "constant"), ("Constant-C", "constant_timeline", "constant_timeline"),
    ("Empty", "empty", "empty"), ("Gold (TL)", "gold_timeline", "gold_timeline"),
    ("Ours Gold/Rd", "gold_rand-retr", "gold_rand-retr"),
]:
    V[name] = {**off_row(offrow), **fid("cluster", fidrow),
               "cs_src": "official_summary", "fid_src": "cluster"}
V["Ours Gold/Rd"].update(fid_src="cluster gold_rand-retr (correct values; the paper's "
                                "Table 11 row held random_structural's values)")
# ST-top2 (8B): June run metrics + local fidelity
V["ST-top2 (8B)"] = {**from_results(
    "clpsych2025/evaluation/results/results_dev_2026-06-28_22-44-44.csv",
    "aeion-flux", "task-b-k5"),
    **fid("random", "EAIonFlux"), "cs_src": "results_dev_2026-06-28",
    "fid_src": "local abcd_fidelity_random (never cluster-scored)"}
# new-prompt ours rows: per-post results CSVs + cluster fidelity
NEW = [
    ("Ours Gold/St", "clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv", "gold", "structural", "gold_structural"),
    ("Ours Gold/Sm", "clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv", "gold", "semantic", "gold_semantic"),
    ("Ours Rand/St", "clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv", "random", "structural", "random_structural"),
    ("Ours Gold/Hy", "clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv", "gold", "hybrid-a0.50", "gold_hybrid-a0.50"),
]
for name, path, team, subm, fidrow in NEW:
    V[name] = {**from_results(path, team, subm), **fid("cluster", fidrow),
               "cs_src": "results_dev new-prompt", "fid_src": "cluster (new-prompt file)"}
V["Ours Pred/St"] = {**from_results(
    "clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv",
    "predicted", "structural"),
    **fid("sweep", "NEW_predicted_structural"),
    "cs_src": "results_dev new-prompt", "fid_src": "local abcd_fidelity (NEW_predicted_structural)"}


def fmt(v, nd=3):
    return f"{v:.{nd}f}" if v == v else "--"


# ── Table 3 fragments ────────────────────────────────────────────────────────
# NOTE (audit finding): the paper's Table 3 'ST-top2' row holds the 70B run
# (CS .9033, P .486, R .573, F1 .451; the CS ranks only reproduce with the
# 70B), while Table 11's 'ST-top2' row holds the 8B run - the paper is
# internally inconsistent across the two tables.
T3_ROWS = ["Constant-C", "ST-top1 (BLUE)", "Constant-B", "ST-top2 (70B)",
           "ST-top3 (Aquarius)", "ST-Baseline", "ST-top5 (ISM)", "Gold",
           "ST-top6 (uOttawa)", "ST-top4 (BULUSI)", "Ours Rand/St",
           "Ours Gold/St", "Ours Gold/Rd", "Empty"]
T3_PAPER_LABEL = {"ST-top2 (70B)": "ST-top2 (70B)", "ST-top1 (BLUE)": "ST-top1",
                  "ST-top3 (Aquarius)": "ST-top3", "ST-top4 (BULUSI)": "ST-top4 (BULUSI)",
                  "ST-top5 (ISM)": "ST-top5", "ST-top6 (uOttawa)": "ST-top6"}


def t3_tex(rows, path, note):
    t3 = {n: V[n] for n in rows}
    order_cs = sorted(rows, key=lambda n: -t3[n]["cs"])
    order_f1 = sorted(rows, key=lambda n: -t3[n]["f1"])
    rk_cs = {n: i + 1 for i, n in enumerate(order_cs)}
    rk_f1 = {n: i + 1 for i, n in enumerate(order_f1)}
    lines = [
        "\\begin{table}[t]", "\\centering", "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lcccccc}", "\\toprule",
        "\\textbf{System} & \\textbf{CS} & \\textbf{P} & \\textbf{R} & \\textbf{F1} & "
        "\\textbf{Rk\\textsubscript{CS}} & \\textbf{Rk\\textsubscript{F1}} \\\\",
        "\\midrule",
    ]
    for n in sorted(rows, key=lambda n: -t3[n]["cs"]):
        v = t3[n]
        lines.append(f"{T3_PAPER_LABEL.get(n, n)} & {fmt(v['cs'])} & {fmt(v['p'])} & "
                     f"{fmt(v['r'])} & {fmt(v['f1'])} & {rk_cs[n]} & {rk_f1[n]} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              f"\\caption{{Recomputed from source CSVs (3 decimals; ranks from unrounded "
              f"scores). {note}}}", "\\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


t3_tex(T3_ROWS, os.path.join(TEX, "table3_current_rows.tex"),
       "Row set as in the paper's Table 3 (whose ST-top2 row holds the 70B "
       "values); the duplicate 'ST-top5' row is relabeled ST-top4 (BULUSI).")
t3_tex(T3_ROWS + ["ST-top2 (8B)"], os.path.join(TEX, "table3_with_8b_and_70b.tex"),
       "Extended with ST-top2 (8B) - the human-evaluated June run - alongside "
       "the 70B row.")
print("wrote table3_current_rows.tex + table3_with_8b_and_70b.tex")

# ── corrected Table 11 fragment ──────────────────────────────────────────────
T11_MAIN = ["ST-top1 (BLUE)", "Constant-B", "ST-top2 (70B)", "ST-Baseline",
            "ST-top2 (8B)", "Gold", "Ours Rand/St", "Ours Gold/St",
            "Ours Gold/Rd", "Empty"]
T11_COMMENTED = ["Ours Gold/Sm", "Ours Pred/St"]


def t11_block(names, commented, by):
    lines = []
    for n in sorted(names, key=lambda x: -V[x][by]):
        v = V[n]
        prefix = "% " if n in commented else ""
        lines.append(f"{prefix}{n:<12} & {fmt(v['r'])} & {fmt(v['p'])} & {fmt(v['f1'])} & "
                     f"{fmt(v['cs'])} & {fmt(v['ct'])} & {fmt(v['ea'])} \\\\")
    return lines


t11 = [
    "\\begin{table}[t]", "\\centering", "\\small",
    "\\setlength{\\tabcolsep}{4pt}",
    "\\begin{tabular}{lcccccc}", "\\toprule",
    "\\textbf{System} & \\textbf{R} & \\textbf{P} & \\textbf{F1} & \\textbf{CS}$\\uparrow$ & "
    "\\textbf{CT}$\\downarrow$ & \\textbf{EA}$\\uparrow$ \\\\", "\\midrule",
    "\\multicolumn{6}{l}{\\emph{Ranked by CS (official metric)}} \\\\", "\\midrule",
    *t11_block(T11_MAIN + T11_COMMENTED, T11_COMMENTED, "cs"),
    "\\midrule",
    "\\multicolumn{6}{l}{\\emph{Ranked by ABCD-fidelity F1 (ours)}} \\\\", "\\midrule",
    *t11_block(T11_MAIN + T11_COMMENTED, T11_COMMENTED, "f1"),
    "\\bottomrule", "\\end{tabular}",
    "\\caption{Corrected Table 11, recomputed from source CSVs. The paper's stale "
    "'Gold/Rd' row (R .609 P .529 F1 .469) was the NEW-prompt random_structural "
    "row mislabeled; it is relabeled Ours Rand/St, and the correct Gold/Rd row "
    "(cluster gold_rand-retr) is shown. ST-top2 (8B) = the human-evaluated June "
    "run; ST-top2 (70B) = the full-size cluster rerun.}",
    "\\end{table}",
]
with open(os.path.join(TEX, "table11_corrected.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(t11) + "\n")
print("wrote table11_corrected.tex")

# ── Table 14 fragment (20b + 120b columns) ──────────────────────────────────
t14_20b = pd.read_csv("outputs/final_analysis/mistral_judge/judge_agreement.csv")
t14_120b = pd.read_csv("outputs/rebuttal/j2/j2_agreement.csv")
t14_120b = t14_120b[(t14_120b["judge"] == "120b") & (t14_120b["item_set"] == "all_available")]
t14_120b = t14_120b.set_index("question")

QNAMES = ["q1_overall_quality", "q2_no_contradiction", "q3_coverage",
          "q3a_dominant_self_state", "q3b_element_recall",
          "q3c_unsupported_elements", "q3d_polarity_correctness"]
QSHORT = {"q1_overall_quality": "Q1", "q2_no_contradiction": "Q2",
          "q3_coverage": "Q3", "q3a_dominant_self_state": "Q3a",
          "q3b_element_recall": "Q3b", "q3c_unsupported_elements": "Q3c",
          "q3d_polarity_correctness": "Q3d"}
lines = [
    "\\begin{table}[]", "\\small",
    "\\begin{tabular}{clcccccc}", "\\toprule",
    " & & \\multicolumn{3}{c}{\\textbf{20b judge}} & \\multicolumn{3}{c}{\\textbf{120b judge}} \\\\",
    "\\textbf{Q} & & \\textbf{N} & \\textbf{ICC(2,1)} & \\textbf{$\\rho$} & "
    "\\textbf{N} & \\textbf{ICC(2,1)} & \\textbf{$\\rho$} \\\\", "\\midrule",
]
for q in QNAMES:
    r20 = t14_20b[t14_20b["question"] == q].iloc[0]
    r120 = t14_120b.loc[q]
    lines.append(f"\\textbf{{{QSHORT[q]}}} & & {int(r20['n'])} & {r20['ICC2_1']:.3f} & "
                 f"{r20['spearman_rho']:+.3f} & {int(r120['n'])} & {r120['icc2_1']:.3f} & "
                 f"{r120['spearman_rho']:+.3f} \\\\")
lines += [
    "\\bottomrule", "\\end{tabular}",
    "\\caption{Agreement between the LLM judge and the 3-rater human consensus. "
    "20b: the paper's listwise n=88 (identical to Table 14). 120b: per-question "
    "n on all available items (q3a N/A allowed by the rubric; q3d '0/0' answers "
    "are undefined). ICC(2,1) = absolute agreement, single rater.}",
    "\\end{table}",
]
with open(os.path.join(TEX, "table14_20b_120b.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("wrote table14_20b_120b.tex")

# ── mismatch report vs paper_tables_current.txt ─────────────────────────────
paper_txt = open("paper_tables_current.txt", encoding="utf-8").read().splitlines()
report = []


def section(header):
    """Slice the paper file between 'Table <n>' header lines."""
    idx = [i for i, ln in enumerate(paper_txt) if ln.strip() == header]
    start = idx[0] + 1
    end = next((i for i, ln in enumerate(paper_txt)
                if i > start and re.fullmatch(r"Table \d+", ln.strip())), len(paper_txt))
    return paper_txt[start:end]


def paper_rows(lines):
    """Parse LaTeX table data rows: name & numbers... Returns [(name, [floats])]."""
    rows = []
    for ln in lines:
        s = ln.strip()
        if ("&" not in s) or s.startswith("\\") or "\\multicolumn" in s:
            continue
        m = re.match(r"^(%?\s*)?([A-Za-z].*?)\s*&\s*(.+?)\s*\\\\\s*$", s)
        if m:
            commented = bool(m.group(1))
            name = m.group(2).strip().rstrip("\\")
            nums = []
            for tok in m.group(3).split("&"):
                tok = tok.strip().replace("\\textbf{", "").replace("}", "")
                tok = re.sub(r"\\textsubscript{.*?}", "", tok)
                try:
                    nums.append(float(tok))
                except ValueError:
                    nums.append(tok)
            rows.append((name, nums, commented))
    return rows


def add_rep(table, row, metric, paper_v, rec_v, nd, extra="", alt=None, alt_note=""):
    if isinstance(paper_v, float) and isinstance(rec_v, (int, float)) and rec_v == rec_v:
        ok = abs(round(rec_v, nd) - paper_v) < 10 ** -nd / 2
    else:
        ok = None
    rec_out = round(rec_v, 6) if isinstance(rec_v, (int, float)) and rec_v == rec_v else rec_v
    report.append({"table": table, "row": row, "metric": metric,
                   "paper": paper_v, "recomputed": rec_out,
                   "recomputed_alt": alt, "alt_note": alt_note,
                   "match": ok, "note": extra})


# Table 3
t3p = paper_rows(section("Table 3"))
T3_MAP = {  # paper label -> (our name, [cs,p,r,f1] metrics)
    "Constant-C": "Constant-C", "ST-top1": "ST-top1 (BLUE)", "Constant-B": "Constant-B",
    "ST-top2": "ST-top2 (70B)", "ST-top3": "ST-top3 (Aquarius)", "ST-Baseline": "ST-Baseline",
    "ST-top5": None,  # two rows: resolve by values below
    "Gold": "Gold", "ST-top6": "ST-top6 (uOttawa)",
    "Ours (Rand/St)": "Ours Rand/St", "Ours (Gold/St)": "Ours Gold/St",
    "Ours (Gold/Rd)": "Ours Gold/Rd", "Empty": "Empty",
}
T3_NOTE = ("paper Table 3's ST-top2 row = the 70B run; Table 11's ST-top2 row "
           "= the 8B run (cross-table inconsistency in the paper)")
ours_rows = {n: V[n] for n in T3_ROWS}
order_cs = sorted(T3_ROWS, key=lambda n: -ours_rows[n]["cs"])
order_f1 = sorted(T3_ROWS, key=lambda n: -ours_rows[n]["f1"])
rk_cs = {n: i + 1 for i, n in enumerate(order_cs)}
rk_f1 = {n: i + 1 for i, n in enumerate(order_f1)}
seen_top5 = 0
for name, nums, _ in t3p:
    if name == "ST-top5":
        seen_top5 += 1
        ours = "ST-top5 (ISM)" if seen_top5 == 1 else "ST-top4 (BULUSI)"
        add_rep("Table 3", f"{name} (row {seen_top5})", "label",
                "ST-top5" if seen_top5 == 2 else "ST-top5", ours, 0,
                "duplicate row: values are BULUSI's" if seen_top5 == 2 else "")
    else:
        ours = T3_MAP[name]
    if name == "ST-top5" and seen_top5 == 2:
        pass
    v = V[ours]
    extra = T3_NOTE if name == "ST-top2" else ""
    for i, (metric, key) in enumerate([("cs", "cs"), ("P", "p"), ("R", "r"), ("F1", "f1"),
                                       ("RkCS", None), ("RkF1", None)]):
        if key:
            add_rep("Table 3", name if name != "ST-top5" else ours, metric,
                    nums[i], v[key], 2, extra=extra)
        else:
            rk = rk_cs[ours] if metric == "RkCS" else rk_f1[ours]
            add_rep("Table 3", name if name != "ST-top5" else ours, metric,
                    int(nums[i]), rk, 0, extra=extra)

# Table 11 (both blocks; the paper repeats rows - dedupe)
t11p = paper_rows(section("Table 11"))
T11_MAP = {"ST-top1": "ST-top1 (BLUE)", "Constant": "Constant-B",
           "ST-Baseline": "ST-Baseline", "ST-top2": "ST-top2 (8B)",
           "Gold": "Gold", "Gold/St": "Ours Gold/St", "Gold/Rd": "Ours Gold/Rd",
           "Rand/St": "Ours Rand/St", "Gold/Sm": "Ours Gold/Sm",
           "Pred/St": "Ours Pred/St", "Empty": "Empty"}
# alternative (local-file) fidelity values, for rows where the paper's numbers
# match a local NLI run rather than the cluster run
LOCAL_ALT = {
    "ST-top1 (BLUE)": ("sweep_rerun_random", "BLUE"),
    "ST-Baseline": ("sweep_rerun_random", "Official_baseline"),
    "ST-top2 (8B)": ("sweep_rerun_random", "EAIonFlux"),
    "Gold": ("sweep_rerun_random", "gold-summary"),
    "Constant-B": ("sweep_rerun_random", "constant"),
    "Ours Gold/St": ("abcd_fidelity", "NEW_gold_structural"),
    "Ours Gold/Sm": ("abcd_fidelity", "NEW_gold_semantic"),
    "Ours Pred/St": ("abcd_fidelity", "NEW_predicted_structural"),
    "Ours Rand/St": ("abcd_fidelity_random", "NEW_random_structural"),
}
fid_local_cache = {}


def local_fid(file_key, sys_row):
    if (file_key, sys_row) not in fid_local_cache:
        path = {"sweep_rerun_random": "outputs/sweep_rerun_random/abcd_fidelity_by_system.csv",
                "abcd_fidelity": "outputs/abcd_fidelity/abcd_fidelity_by_system.csv",
                "abcd_fidelity_random": "outputs/abcd_fidelity_random/abcd_fidelity_by_system.csv"}[file_key]
        df = pd.read_csv(path)
        df["system"] = df["system"].astype(str).str.strip()
        fid_local_cache[(file_key, sys_row)] = df.set_index("system").loc[sys_row]
    return fid_local_cache[(file_key, sys_row)]


seen = set()
for name, nums, commented in t11p:
    key = (name, tuple(str(x) for x in nums))
    if key in seen:
        continue
    seen.add(key)
    ours = T11_MAP[name]
    v = V[ours]
    note = ""
    alt = None
    alt_note = ""
    if ours in LOCAL_ALT:
        fk, sr = LOCAL_ALT[ours]
        alt = {"R": local_fid(fk, sr)["recall"], "P": local_fid(fk, sr)["precision"],
               "F1": local_fid(fk, sr)["f1"]}
        alt_note = f"local file {fk}/{sr}"
    if name == "Gold/Rd" and abs(nums[2] - 0.469) < 0.0005:
        note = ("paper row holds the NEW-prompt random_structural values "
                "(= the relabeled Rand/St row); the correct Gold/Rd from "
                "outputs/random_retrieval is R .578 P .595 F1 .495, cluster "
                "gold_rand-retr R .581 P .595 F1 .496")
        alt = {"R": local_fid("abcd_fidelity_random", "NEW_random_structural")["recall"],
               "P": local_fid("abcd_fidelity_random", "NEW_random_structural")["precision"],
               "F1": local_fid("abcd_fidelity_random", "NEW_random_structural")["f1"]}
        alt_note = "local NEW_random_structural (the values the paper's stale row holds)"
    if name == "Rand/St":  # commented row: OLD-prompt R/P with unexplained F1
        old = local_fid("abcd_fidelity", "OLD_Ours_random-structural")
        note = (f"paper commented row = OLD-prompt fidelity (local OLD row: "
                f"R {old['recall']:.3f} P {old['precision']:.3f} F1 {old['f1']:.3f}) "
                f"with NEW-prompt CS .872; its F1 .455 matches neither")
        alt = {"R": old["recall"], "P": old["precision"], "F1": old["f1"]}
        alt_note = "local OLD Ours_random-structural"
    for i, (metric, k) in enumerate([("R", "r"), ("P", "p"), ("F1", "f1"),
                                     ("CS", "cs"), ("CT", "ct"), ("EA", "ea")]):
        add_rep("Table 11", name + (" (commented)" if commented else ""), metric,
                nums[i], v[k], 3, note,
                alt=alt.get(metric) if alt else None, alt_note=alt_note)

# Table 14 (20b columns only - the paper has no 120b column yet)
t14p = paper_rows(section("Table 14"))
for name, nums, _ in t14p:
    q = {"Q1": "q1_overall_quality", "Q2": "q2_no_contradiction",
         "Q3": "q3_coverage", "Q3a": "q3a_dominant_self_state",
         "Q3b": "q3b_element_recall", "Q3c": "q3c_unsupported_elements",
         "Q3d": "q3d_polarity_correctness"}[name.replace("\\textbf{", "").rstrip("}")]
    r20 = t14_20b[t14_20b["question"] == q].iloc[0]
    add_rep("Table 14", name, "N", int(nums[0]), int(r20["n"]), 0)
    add_rep("Table 14", name, "ICC(2,1)", float(nums[1]), r20["ICC2_1"], 3)
    rho_paper = float(str(nums[2]).replace("+", ""))
    add_rep("Table 14", name, "rho", rho_paper, r20["spearman_rho"], 3)

rep = pd.DataFrame(report)
rep.to_csv(os.path.join(OUT, "f8_mismatch_report.csv"), index=False)
n_bad = rep[rep["match"] == False]
print(f"\nwrote f8_mismatch_report.csv ({len(rep)} cells; {len(n_bad)} mismatches)")
print(n_bad[["table", "row", "metric", "paper", "recomputed", "note"]].to_string(index=False))
print("\nF8 DONE")
