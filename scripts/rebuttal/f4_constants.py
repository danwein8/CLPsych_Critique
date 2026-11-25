"""F4 - off-topic constants (REBUTTAL_AGENT_PLAN.md F4, R1-3/W9; plus the
2026-11-24 review's "one table").

U1: "The meeting has been moved to Thursday afternoon in the main conference room."
U2: "Fresh tomatoes and basil make a simple summer pasta sauce."
U3: "The train to the city center departs every morning at eight o'clock."

Sources (all already computed):
  2025 official scorer: results_dev_2026-11-24_20-54-40.csv (U1-3) and
      results_dev_2026-10-25_23-13-20.csv (Constant-B/C, Gold)
  2026 Task 3.1 eval: outputs/rebuttal/f4/task31_u{1,2,3}/task31_by_system_*.csv
  fidelity: outputs/abcd_fidelity_constants_u/ + cluster fidelity for the others
  J4 judge ratings: outputs/rebuttal/j4/j4_system_means.csv

Outputs (outputs/rebuttal/f4/):
  f4_constants_2025.csv, f4_constants_2026.csv, f4_constants_fidelity.csv,
  f4_constants_combined.csv
"""

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, out_dir

OUT = out_dir("f4")
os.chdir(REPO_ROOT)

U = ["constant-u1", "constant-u2", "constant-u3"]
BASELINES = ["gold-summary", "constant", "constant_timeline"]

# ── 2025 official scorer values ──────────────────────────────────────────────
u_res = pd.read_csv("clpsych2025/evaluation/results/results_dev_2026-11-24_20-54-40.csv")
b_res = pd.read_csv("outputs/results/results_dev_2026-10-25_23-13-20.csv")


def official(res, team):
    d = res[res["team_name"] == team]
    piv = d.pivot_table(index="post_id", columns="metric", values="value")
    return {"CS": piv["post_mean_consistency_gold"].mean(),
            "CT": piv["post_max_contradiction_gold"].mean(),
            "EA_gold": piv["post_max_entailment_gold"].mean()}


rows = []
for team in U:
    rows.append({"system": team, **official(u_res, team)})
for team, name in [(BASELINES[0], "Gold (summary)"), ("constant-post", "Constant-B"),
                   ("constant-timeline", "Constant-C")]:
    rows.append({"system": name, **official(b_res, team)})
c25 = pd.DataFrame(rows)
c25.to_csv(os.path.join(OUT, "f4_constants_2025.csv"), index=False)
print("wrote f4_constants_2025.csv")
print(c25.round(4).to_string(index=False))

# ── 2026 Task 3.1 rows ──────────────────────────────────────────────────────
t31_rows = []
for u in U:
    f = glob.glob(os.path.join(OUT, f"task31_{u[-2:]}", "task31_by_system_*.csv"))[0]
    d = pd.read_csv(f)
    row = d[d["system"] == u].iloc[0]
    t31_rows.append({
        "system": u, "mean_cs": row["mean_cs"], "mean_ct": row["mean_ct"],
        "mean_rouge_l_recall": row["mean_rouge_l_recall"],
        "mean_bertscore_recall": row["mean_bertscore_recall"],
        "avg_rank_position": row["mean_rank"], "rank_cs": row["rank_cs"],
        "n_systems_in_run": len(d),
        "note": "rank among the 13-system standard set + built-in gold/constant/"
                "empty pseudo-systems + this constant (one constant per run)",
    })
    # built-in pseudo-system rows from the same run for reference
    for b in ["constant", "gold", "empty"]:
        rb = d[d["system"] == b].iloc[0]
        t31_rows.append({"system": f"({u}) {b}", "mean_cs": rb["mean_cs"],
                         "mean_ct": rb["mean_ct"],
                         "mean_rouge_l_recall": rb["mean_rouge_l_recall"],
                         "mean_bertscore_recall": rb["mean_bertscore_recall"],
                         "avg_rank_position": rb["mean_rank"], "rank_cs": rb["rank_cs"],
                         "n_systems_in_run": len(d), "note": "built-in pseudo-system"})
t26 = pd.DataFrame(t31_rows)
t26.to_csv(os.path.join(OUT, "f4_constants_2026.csv"), index=False)
print("\nwrote f4_constants_2026.csv")

# ── fidelity ────────────────────────────────────────────────────────────────
fid_u = pd.read_csv("outputs/abcd_fidelity_constants_u/abcd_fidelity_by_system.csv").set_index("system")
fid_c = pd.read_csv("outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_by_system.csv").set_index("system")
frows = []
for s in U:
    r = fid_u.loc[s]
    frows.append({"system": s, "recall": r["recall"], "precision": r["precision"], "f1": r["f1"]})
for repo, name in [("gold-summary", "Gold (summary)"), ("constant", "Constant-B"),
                   ("constant_timeline", "Constant-C")]:
    r = fid_c.loc[repo]
    frows.append({"system": name, "recall": r["recall"], "precision": r["precision"], "f1": r["f1"]})
fid = pd.DataFrame(frows)
fid.to_csv(os.path.join(OUT, "f4_constants_fidelity.csv"), index=False)
print("\nwrote f4_constants_fidelity.csv")

# ── combined table (one table: U1-3 vs Constant-B, Constant-C, Gold, best
#    real system) with J4 judge ratings ─────────────────────────────────────
jm = pd.read_csv("outputs/rebuttal/j4/j4_system_means.csv")
jm_q1 = jm[jm["question"] == "q1_overall_quality"].set_index("system")["mean"]
best_real = jm_q1.drop(index=[s for s in ["Gold (summary)", "Constant-B", "Constant-C",
                                           "Constant-U1", "Constant-U2", "Constant-U3"] if s in jm_q1.index])
best_real = best_real.sort_values(ascending=False)
best_name = best_real.index[0]

comb_rows = []
for _, r in c25.iterrows():
    system = r["system"]
    jm_rows = jm[jm["system"] == ("Constant-U1" if system.startswith("constant-u")
                                   else {"Gold (summary)": "Gold (summary)",
                                         "Constant-B": "Constant-B",
                                         "Constant-C": "Constant-C"}[system])]
    judge_q1 = float(jm_rows[jm_rows["question"] == "q1_overall_quality"]["mean"].mean())
    fid_row = fid[fid["system"] == system].iloc[0]
    comb_rows.append({
        "system": system, "CS_2025": r["CS"], "CT_2025": r["CT"], "EA_gold": r["EA_gold"],
        "fidelity_R": fid_row["recall"], "fidelity_P": fid_row["precision"],
        "fidelity_F1": fid_row["f1"], "judge_q1_mean": judge_q1})
# task31 avg-rank position for the U constants (by name, not list position)
u_rank = {tr["system"]: tr["avg_rank_position"] for _, tr in t26[t26["system"].isin(U)].iterrows()}
for r in comb_rows:
    if r["system"] in u_rank:
        r["avg_rank_position"] = u_rank[r["system"]]
comb = pd.DataFrame(comb_rows)
# best real system row
br_q1 = float(jm[(jm["system"] == best_name) & (jm["question"] == "q1_overall_quality")]["mean"].mean())
comb = pd.concat([comb, pd.DataFrame([{
    "system": f"{best_name} (best real system by judge q1)", "CS_2025": None,
    "CT_2025": None, "EA_gold": None,
    "fidelity_R": None, "fidelity_P": None, "fidelity_F1": None,
    "judge_q1_mean": br_q1, "avg_rank_position": None}])], ignore_index=True)
comb.to_csv(os.path.join(OUT, "f4_constants_combined.csv"), index=False)
print("\nwrote f4_constants_combined.csv")
print(comb.round(4).to_string(index=False))
print("\nF4 DONE")
