"""F6a - build the length-control submissions (REBUTTAL_AGENT_PLAN.md F6, W14).

Truncation: every system's post summary cut to its first k sentences, where
k = the number of sentences of that post's gold summary (nltk sent_tokenize,
the same splitter the metrics use; k from dev.json summary_sents length).
Padding: gold summary + Constant-B string appended; gold summary + U1
appended.

Writes:
  outputs/rebuttal/f6/truncated/<label>.json    (18 systems + 8B)
  outputs/rebuttal/f6/padded/gold_plus_constant_b.json
  outputs/rebuttal/f6/padded/gold_plus_u1.json
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nltk import sent_tokenize

from common import REPO_ROOT, out_dir

OUT = out_dir("f6")
os.chdir(REPO_ROOT)

SYSTEMS = {
    "BLUE": "eval_systems/BLUE.json",
    "BASELINE": "eval_systems/BASELINE.json",
    "bulusi": "eval_systems/bulusi.json",
    "aquarius": "eval_systems/aquarius.json",
    "ism": "eval_systems/ism.json",
    "uottawa_s2": "eval_systems/uottawa_s2.json",
    "eaionflux": "eval_systems/eaionflux.json",
    "eaionflux_8b": "outputs/eaion_flux/aeion-flux_task-b-k5.json",
    "gold_structural": "eval_systems/gold_structural_newprompt.json",
    "gold_semantic": "eval_systems/gold_semantic_newprompt.json",
    "gold_hybrid-a0.50": "eval_systems/gold_hybrid-a0.50.json",
    "random_structural": "eval_systems/random_structural_newprompt.json",
    "gold_zeroshot": "eval_systems/gold_zeroshot.json",
    "gold_rand-retr": "eval_systems/gold_rand-retr.json",
    "gold-summary": "eval_systems/baseline_goldsummary.json",
    "constant": "eval_systems/baseline_constant.json",
    "constant_timeline": "eval_systems/constant-timeline.json",
    "gold_timeline": "eval_systems/gold-timeline.json",
    "constant-u1": "eval_systems/constant-u1.json",
    "constant-u2": "eval_systems/constant-u2.json",
    "constant-u3": "eval_systems/constant-u3.json",
    "empty": "eval_systems/baseline_empty.json",
}

with open("clpsych2025/evaluation/data/dev.json", encoding="utf-8") as f:
    dev = json.load(f)
gold_sents = {}
for tlid, datum in dev.items():
    for pid in datum["timeline_level"]["post_ids"]:
        s = datum["post_level"][pid].get("summary_sents") or []
        gold_sents[str(pid)] = len(s)

trunc_dir = os.path.join(OUT, "truncated")
padd_dir = os.path.join(OUT, "padded")
os.makedirs(trunc_dir, exist_ok=True)
os.makedirs(padd_dir, exist_ok=True)

CONSTANT_B = ("The person is experiencing emotional distress and is finding "
              "it difficult to cope with their situation.")
U1 = "The meeting has been moved to Thursday afternoon in the main conference room."

for label, path in SYSTEMS.items():
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for tlid, tl in data.items():
        posts = {}
        for pid, entry in tl.get("post_level", {}).items():
            summary = entry.get("summary", "") or ""
            k = gold_sents.get(str(pid))
            sents = sent_tokenize(summary) if summary.strip() else []
            new_summary = " ".join(sents[:k]) if (k and sents) else summary
            posts[pid] = {"summary": new_summary}
        out[tlid] = {"timeline_level": {"summary": ""},
                     "post_level": posts}
    with open(os.path.join(trunc_dir, f"{label}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"truncated {label}")

# padding conditions on the gold summary
for name, suffix in [("gold_plus_constant_b", " " + CONSTANT_B),
                     ("gold_plus_u1", " " + U1)]:
    with open("eval_systems/baseline_goldsummary.json", encoding="utf-8") as f:
        gold = json.load(f)
    for tl in gold.values():
        for pid, entry in tl.get("post_level", {}).items():
            entry["summary"] = ((entry.get("summary", "") or "") + suffix).strip()
    with open(os.path.join(padd_dir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(gold, f, ensure_ascii=False)
    print(f"padded {name}")
print("F6 submissions built")
