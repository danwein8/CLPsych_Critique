"""A1 - Gold/Rd fidelity source reconciliation (user correction, 2026-11-24).

The 2026-11-24 18:18 checkpoint quoted Gold/Rd fidelity as 0.581/0.595/0.496
(R/P/F1); the 17:26 checkpoint quoted 0.578/0.595/0.495. Identify the source
file of each, state which matches the paper's Table 3 row (P .60 R .58 F1 .50)
and Table 11 Gold/Rd row (R .609 P .529 F1 .469), and fix ONE value for use
everywhere in the rebuttal outputs.

Findings (verified in this script):
- 0.578/0.595/0.495  <- outputs/random_retrieval/abcd_fidelity_by_system.csv
                        (gold_random_retrieval; LOCAL NLI run, RTX 4080)
- 0.581/0.595/0.496  <- outputs/abcd_fidelity_full_20261029-143512/
                        abcd_fidelity_by_system.csv (gold_rand-retr; CLUSTER
                        NLI run, A40)
- The scored submission is byte-identical in both runs (SHA-256 verified
  here): eval_systems/gold_rand-retr.json ==
  outputs/random_retrieval/gold_random-retrieval.json. The 0.003 recall /
  0.001 F1 difference is therefore NLI-inference environment only (same
  DeBERTa model, same tau 0.5/0.5, different GPU/batching).
- BOTH round to Table 3's P .60 / R .58 / F1 .50 at the paper's 2-decimal
  precision. Table 11's Gold/Rd row (0.609/0.529/0.469) is neither: it is the
  NEW-prompt random_structural row mislabeled (outputs/abcd_fidelity_random,
  NEW_random_structural) - already documented in phase0/f8.
- Value used everywhere from now on: the CLUSTER run (0.581/0.595/0.496),
  because every other system's fidelity in the rebuttal outputs (F8 Table 3/11
  fragments, the 18-system sweep) comes from that same cluster run; using it
  keeps one NLI run per number.

Outputs (outputs/rebuttal/a1/):
  a1_goldrd_sources.csv     every candidate source with its values, the SHA of
                            the submission it scored, and which paper table it
                            matches at which precision
  a1_rebuttal_outputs_audit.csv  which Gold/Rd value each existing rebuttal
                            output fragment uses
"""

import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, out_dir

OUT = out_dir("a1")
os.chdir(REPO_ROOT)

TABLE3_GOLDRD = {"precision": 0.60, "recall": 0.58, "f1": 0.50}
TABLE11_GOLDRD = {"recall": 0.609, "precision": 0.529, "f1": 0.469}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def row_of(csv_path, system_row):
    df = pd.read_csv(csv_path)
    df["system"] = df["system"].astype(str).str.strip()
    r = df[df["system"] == system_row]
    assert len(r) == 1, f"{csv_path}:{system_row}: {len(r)} rows"
    return r.iloc[0]


SOURCES = [
    # label, fidelity file, system row, submission file it scored (provenance)
    ("local run 2026-09 (RTX 4080)",
     "outputs/random_retrieval/abcd_fidelity_by_system.csv", "gold_random_retrieval",
     "outputs/random_retrieval/gold_random-retrieval.json",
     "the value quoted in CHECKPOINT_20261124-1726 and PROJECT_CONTEXT section 3.14"),
    ("same values, master table copy",
     "outputs/sweep_rerun_random/abcd_fidelity_by_system.csv", "gold_random_retrieval",
     "outputs/random_retrieval/gold_random-retrieval.json",
     "corrected copy of the same local run (section 3.14)"),
    ("cluster run 2026-10-29 (A40)",
     "outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_by_system.csv", "gold_rand-retr",
     "eval_systems/gold_rand-retr.json",
     "the value quoted in CHECKPOINT_20261124-1818 and PROJECT_CONTEXT section 6"),
    ("Table 11 'Gold/Rd' row (stale mislabel)",
     "outputs/abcd_fidelity_random/abcd_fidelity_by_system.csv", "NEW_random_structural",
     "eval_systems/random_structural_newprompt.json",
     "the paper's Table 11 Gold/Rd row = the NEW-prompt random_structural mislabeled"),
]

rows = []
shas = {}
for label, fid_file, sys_row, subm_file, note in SOURCES:
    r = row_of(fid_file, sys_row)
    sha = sha256(subm_file)
    shas[label] = sha
    p2 = round(r["precision"], 2)  # noqa: E741
    r2 = round(r["recall"], 2)
    f2 = round(r["f1"], 2)
    matches_t3 = (p2 == TABLE3_GOLDRD["precision"] and r2 == TABLE3_GOLDRD["recall"]
                  and f2 == TABLE3_GOLDRD["f1"])
    matches_t11 = (abs(r["recall"] - TABLE11_GOLDRD["recall"]) < 5e-4
                   and abs(r["precision"] - TABLE11_GOLDRD["precision"]) < 5e-4
                   and abs(r["f1"] - TABLE11_GOLDRD["f1"]) < 5e-4)
    rows.append({
        "source": label, "fidelity_file": fid_file, "system_row": sys_row,
        "submission_scored": subm_file, "submission_sha256": sha,
        "recall": round(r["recall"], 6), "precision": round(r["precision"], 6),
        "f1": round(r["f1"], 6),
        "rounds_to_P_R_F1": f"{p2:.2f}/{r2:.2f}/{f2:.2f}",
        "matches_table3_2dp": matches_t3,
        "matches_table11_goldrd_row": matches_t11,
        "note": note,
    })
src = pd.DataFrame(rows)
src.to_csv(os.path.join(OUT, "a1_goldrd_sources.csv"), index=False)
print("wrote a1_goldrd_sources.csv")
print(src[["source", "recall", "precision", "f1", "rounds_to_P_R_F1",
           "matches_table3_2dp", "matches_table11_goldrd_row"]].to_string(index=False))

# submission identity: local-run and cluster-run submissions must be the same file
assert shas["local run 2026-09 (RTX 4080)"] == shas["cluster run 2026-10-29 (A40)"], \
    "the two Gold/Rd runs scored DIFFERENT submissions - investigate"
print(f"\nsubmission SHA identical across local and cluster runs: "
      f"{shas['local run 2026-09 (RTX 4080)'][:16]}...")

# ── audit: which value each existing rebuttal output uses ─────────────────────
audit = [
    ("f8_tables/table11_corrected.tex + table3_with_8b_and_70b.tex (Gold/Rd row)",
     "cluster 0.581/0.595/0.496",
     "f8_tables.py V['Ours Gold/Rd'] reads the cluster fidelity file"),
    ("phase0_table_recomputed.csv (Ours Gold/Rd row)",
     "cluster 0.581/0.595/0.496",
     "phase0_inputs.py add_table('Ours Gold/Rd', fid_cluster...)"),
    ("phase0_goldrd_check.csv", "both, listed",
     "documents all candidate sources"),
    ("f7_ordering_tests.csv", "not applicable",
     "Gold/Rd not in the F7 ordering"),
    ("f1/f2 outputs", "not applicable",
     "Gold/Rd not in the F1/F2 conditions"),
    ("PROJECT_CONTEXT.md sections 0/3.14", "local 0.578/0.595/0.495",
     "historical text (section 3.14 corrected value); section 6 and the 18-system "
     "table already use the cluster value"),
]
pd.DataFrame(audit, columns=["rebuttal_output", "goldrd_value_used", "evidence"]) \
    .to_csv(os.path.join(OUT, "a1_rebuttal_outputs_audit.csv"), index=False)
print("wrote a1_rebuttal_outputs_audit.csv")

print("\nDECISION: use the CLUSTER value 0.581/0.595/0.496 everywhere (one NLI "
      "run per number; same run as every other system in the 18-system sweep).")
print("A1 DONE")
