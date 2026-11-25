"""A2 - the human-evaluated Ours file vs the Table 3/11 Ours rows (user
correction, 2026-11-24).

The human-evaluated "Ours" is the OLD-prompt random_structural
(clpsych2025/evaluation/official_run/random_structural.json, CS 0.8799); the
paper's Table 3/11 Ours rows are the NEW-prompt files. This script:

(a) reports fidelity P/R/F1 and CS for the OLD-prompt human-evaluated Ours
    file over the 199 posts and over the 30 human-eval posts, with the
    NEW-prompt Rand/St row alongside for reference;
(b) is paired with the updated f7_ordering_tests.py, which now runs the
    human-ordering comparison for BOTH Ours variants (old-prompt primary,
    new-prompt as separate rows);
(c) audits which file every human-eval comparison used (F1, J1, J2, H1, the
    120b judge run, J4, and the paper's own Table 13 instance scores).

Verification used here (numbers, never content):
- outputs/abcd_fidelity/abcd_fidelity_per_summary.csv row
  'Ours_random-structural' is per-post identical to
  outputs/abcd_fidelity_random/... row 'OLD_random_structural' (the fidelity
  run over the judged file), and DIFFERS from the cluster NEW-prompt
  random_structural row -> F1 used the OLD-prompt fidelity.
- official_run/random_structural.json is SHA-identical to
  eval_systems/random_structural.json (the judged "Ours").

Outputs (outputs/rebuttal/a2/):
  a2_ours_oldepoch.csv     (a): CS + fidelity means per epoch x scope
  a2_ours_file_audit.csv   (c): which file each human-eval analysis used
"""

import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, out_dir

OUT = out_dir("a2")
os.chdir(REPO_ROOT)

from scripts.judge_gptoss120b import HUMAN_EVAL_POSTS  # noqa: E402


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def cs_per_post(results_file, team, subm):
    df = pd.read_csv(results_file)
    df = df[(df["metric"] == "post_mean_consistency_gold")
            & (df["team_name"] == team) & (df["submission_id"] == subm)
            & (df["task"].astype(str) == "B")]
    s = pd.Series(df["value"].values, index=df["post_id"].astype(str).values, name="cs")
    assert len(s) == 199, f"{team}/{subm}: {len(s)} posts"
    return s


def fid_per_post(file, system):
    df = pd.read_csv(file)
    df["system"] = df["system"].astype(str).str.strip()
    sub = df[df["system"] == system].set_index("post_id")
    assert len(sub) == 199, f"{file}:{system}: {len(sub)} posts"
    return sub[["recall", "precision", "f1"]]


OLD_CS = ("clpsych2025/evaluation/results/results_dev_2026-05-18_13-33-31.csv",
          "random", "structural")
NEW_CS = ("clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv",
          "random", "structural")
OLD_FID = ("outputs/abcd_fidelity_random/abcd_fidelity_per_summary.csv",
           "OLD_random_structural")
NEW_FID = ("outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv",
           "random_structural")

cs_old = cs_per_post(*OLD_CS)
cs_new = cs_per_post(*NEW_CS)
assert abs(cs_old.mean() - 0.879908) < 5e-4, cs_old.mean()
assert abs(cs_new.mean() - 0.872100) < 5e-4, cs_new.mean()
fid_old = fid_per_post(*OLD_FID)
fid_new = fid_per_post(*NEW_FID)

# the abcd_fidelity 'Ours_random-structural' row (used by F1/F7) must be the
# OLD-prompt per-post values, and must differ from the NEW-prompt cluster row
f1_used = fid_per_post("outputs/abcd_fidelity/abcd_fidelity_per_summary.csv",
                       "Ours_random-structural")
d_old = (f1_used[["recall", "precision", "f1"]] - fid_old).abs().max().max()
d_new = (f1_used[["recall", "precision", "f1"]] - fid_new).abs().max().max()
print(f"F1's 'Ours_random-structural' row: max per-post diff vs OLD = {d_old}, "
      f"vs NEW = {d_new}")
assert d_old == 0.0, "F1's Ours fidelity row is NOT the old-prompt run"
assert d_new > 0.1, "F1's Ours fidelity row is NOT distinguishable from NEW"

# ── (a) CS + fidelity per epoch x scope ──────────────────────────────────────
rows = []
for epoch, cs, fid in [("old-prompt (human-eval file)", cs_old, fid_old),
                       ("new-prompt (Table 3/11 Rand/St)", cs_new, fid_new)]:
    for scope, ids in [("all_199", None), ("human_eval_30", HUMAN_EVAL_POSTS)]:
        c = cs if ids is None else cs.reindex(ids)
        f = fid if ids is None else fid.reindex(ids)
        rows.append({
            "system": "Ours Rand/St", "epoch": epoch, "scope": scope,
            "n_posts": len(c),
            "cs_mean": round(float(c.mean()), 6),
            "fid_recall_mean": round(float(f["recall"].mean()), 6),
            "fid_precision_mean": round(float(f["precision"].mean()), 6),
            "fid_f1_mean": round(float(f["f1"].mean()), 6),
        })
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "a2_ours_oldepoch.csv"), index=False)
print("wrote a2_ours_oldepoch.csv")
print(out.to_string(index=False))

# ── (c) file audit ───────────────────────────────────────────────────────────
judged_sha = sha256("clpsych2025/evaluation/official_run/random_structural.json")
copy_sha = sha256("eval_systems/random_structural.json")
assert judged_sha == copy_sha
audit = pd.DataFrame([
    {"analysis": "human raters (rHuman_Evals_main 'Ours')",
     "ours_file": "clpsych2025/evaluation/official_run/random_structural.json",
     "epoch": "old",
     "evidence": "Phase 0: judged summaries byte-identical to the rated set; "
                 "SHA " + judged_sha[:12]},
    {"analysis": "20b judge run (pipelines/llm_judge.py DEFAULT_SYSTEMS 'Ours')",
     "ours_file": "clpsych2025/evaluation/official_run/random_structural.json",
     "epoch": "old", "evidence": "JUDGED_SYSTEM_FILES in scripts/rebuttal/common.py"},
    {"analysis": "120b judge seed 0/1/2 (human_eval preset)",
     "ours_file": "clpsych2025/evaluation/official_run/random_structural.json",
     "epoch": "old",
     "evidence": "scripts/judge_gptoss120b.py DEFAULT_SYSTEMS; settings.json "
                 "of all three seed runs"},
    {"analysis": "J1 (parse audit) / J2 (judge-human agreement) / H1 (q3c/q3d)",
     "ours_file": "judge CSVs over the judged file + the same human ratings",
     "epoch": "old",
     "evidence": "both sides of every comparison are ratings of the OLD-prompt "
                 "judged file (see rows above)"},
    {"analysis": "F1 (fidelity vs ratings) - fidelity side",
     "ours_file": "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv "
                  "(Ours_random-structural)",
     "epoch": "old",
     "evidence": f"per-post identical to OLD_random_structural (max diff {d_old}); "
                 f"aggregate R 0.600 P 0.513 F1 0.445"},
    {"analysis": "F7 (ordering) - Ours Rand/St row",
     "ours_file": "outputs/abcd_fidelity/abcd_fidelity_per_summary.csv "
                  "(Ours_random-structural)",
     "epoch": "old",
     "evidence": "same row as F1; the updated f7_ordering_tests.py adds the "
                 "NEW-prompt variant as separate rows"},
    {"analysis": "J4 'Ours Rand/St' (rebuttal_all preset)",
     "ours_file": "eval_systems/random_structural_newprompt.json",
     "epoch": "new (deliberate)",
     "evidence": "scripts/judge_gptoss120b.py REBUTTAL_SYSTEMS; matches the "
                 "paper's Table 3/11 ours rows"},
    {"analysis": "paper Table 13 / Fig 4-5 instance scores (human_vs_metrics) - "
                "Ours CS column",
     "ours_file": "outputs/results/results_dev_2026-10-25_22-01-00.csv "
                  "(random/structural = the NEW-prompt file)",
     "epoch": "new (MISMATCH with the rated summaries)",
     "evidence": "phase0_instance_scores_provenance.csv: max per-post CS diff "
                 "vs the cluster NEW-prompt run 0.000417 (rounding), vs the "
                 "OLD-prompt Aug-25 comparison 0.238005 - i.e. the paper's "
                 "Table 13 Ours CS cells pair NEW-prompt CS with OLD-prompt "
                 "human ratings. Flag for the paper, not for the rebuttal "
                 "analyses (which all use the OLD-prompt file)."},
])
audit.to_csv(os.path.join(OUT, "a2_ours_file_audit.csv"), index=False)
print("wrote a2_ours_file_audit.csv")
print("\nA2 DONE")
