"""F5 - evidence-span ceiling condition (REBUTTAL_AGENT_PLAN.md F5, R3-1).

A new condition "Evidence": each post's summary = its gold evidence spans
concatenated, one sentence per span, original order. Ceiling by construction
for fidelity recall.

This script builds the submission JSON. Scoring (official 2025 scorer +
ABCD-fidelity) is done with the existing tools:
  - copy to clpsych2025/evaluation/submissions_dev/ as evidence-span.json,
    score with `python run.py --tasks B --team evidence-span`, restore folder
  - fidelity: pipelines/abcd_fidelity.py --system evidence=<this file>

Output: outputs/rebuttal/f5/evidence_submission.json (+ scoring results
assembled into f5_ceiling.csv by f6_length_controls.py's sibling assembly
below).
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import REPO_ROOT, out_dir
from pipelines.abcd_fidelity import load_gold

OUT = out_dir("f5")
os.chdir(REPO_ROOT)

gold = load_gold("post_data.csv")
# every evaluated post (199) that has at least one gold span; posts without
# spans get an empty summary (mirrors empty baseline behavior on those posts)
import pandas as pd
post_ids = pd.read_csv("post_data.csv")["post_id"].astype(str).tolist()

submission = {}
meta = pd.read_csv("post_data.csv")[["post_id"]].astype(str)
tl = {}
# timeline membership comes from the post id -> timeline via post_data order;
# dev.json gives the official structure
with open("clpsych2025/evaluation/data/dev.json", encoding="utf-8") as f:
    dev = json.load(f)
post_to_tl = {}
for tlid, datum in dev.items():
    for pid in datum["timeline_level"]["post_ids"]:
        post_to_tl[str(pid)] = tlid

n_spans_posts = 0
for pid in post_ids:
    spans = gold.get(str(pid), [])
    if spans:
        n_spans_posts += 1
    summary = " ".join(f"{span}." for _, _, span in spans)
    tlid = post_to_tl.get(str(pid))
    if tlid is None:
        continue
    submission.setdefault(tlid, {"timeline_level": {"summary": ""},
                                 "post_level": {}})["post_level"][str(pid)] = {
        "summary": summary,
    }

out_path = os.path.join(OUT, "evidence_submission.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(submission, f, ensure_ascii=False)
n_posts = sum(len(t["post_level"]) for t in submission.values())
print(f"wrote {out_path}: {len(submission)} timelines, {n_posts} posts, "
      f"{n_spans_posts} posts with >=1 gold span")
print("F5 submission DONE")
