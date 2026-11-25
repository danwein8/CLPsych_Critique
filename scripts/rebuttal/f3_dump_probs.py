"""F3 support - dump the raw NLI probabilities behind ABCD-fidelity so the
threshold sweep can re-threshold without re-running the NLI model.

Per (system, post): the per-gold-span max bidirectional entailment
probabilities (recall side) and the 12 generic-hypothesis entailment
probabilities (precision side), plus which of the 12 slots are gold.
Probabilities and ids only - no post or summary text is stored.

Usage: python scripts/rebuttal/f3_dump_probs.py
Writes outputs/rebuttal/f3/probs/<system>.json
"""

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

import pandas as pd  # noqa: E402
from pipelines.abcd_fidelity import (HYPOTHESIS_KEYS, build_hypotheses,
                                     load_gold, load_summaries)
from eval.evaluation import Evaluator, split_sentences  # noqa: E402

OUT = os.path.join(REPO_ROOT, "outputs", "rebuttal", "f3", "probs")
os.makedirs(OUT, exist_ok=True)

SYSTEMS = {
    "constant": "eval_systems/baseline_constant.json",
    "gold-summary": "eval_systems/baseline_goldsummary.json",
    "empty": "eval_systems/baseline_empty.json",
    "constant_timeline": "eval_systems/constant-timeline.json",
    "gold_timeline": "eval_systems/gold-timeline.json",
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
    "constant-u1": "eval_systems/constant-u1.json",
    "constant-u2": "eval_systems/constant-u2.json",
    "constant-u3": "eval_systems/constant-u3.json",
    "Ours_old": "eval_systems/random_structural.json",
}

gold = load_gold(os.path.join(REPO_ROOT, "post_data.csv"))
hypotheses = build_hypotheses()
hyp_texts = [hypotheses[k] for k in HYPOTHESIS_KEYS]
evaluator = Evaluator(device="cuda")
entail_idx = evaluator._get_nli_label_index("entailment")

for label, path in SYSTEMS.items():
    out_path = os.path.join(OUT, f"{label}.json")
    if os.path.exists(out_path):
        print(f"skip {label} (exists)")
        continue
    summ = load_summaries(os.path.join(REPO_ROOT, path), label)
    summ["_gold_spans"] = summ["post_id"].map(gold)
    records = []
    for _, row in summ.iterrows():
        summary = row["summary"] or ""
        spans = row["_gold_spans"]
        gold_slots = {(k, p) for k, p, _ in spans}
        rec = {"post_id": row["post_id"], "n_gold_spans": len(spans),
               "gold_slot_idx": [HYPOTHESIS_KEYS.index(s) for s in sorted(gold_slots)],
               "span_probs": [], "hyp_probs": []}
        sents = split_sentences(summary) if summary.strip() else []
        if spans and sents:
            premises, hypos = [], []
            for _, _, span in spans:
                for sent in sents:
                    premises.append(span)
                    hypos.append(sent)
            for _, _, span in spans:
                for sent in sents:
                    premises.append(sent)
                    hypos.append(span)
            p_ent = evaluator._nli_predict(premises, hypos)[:, entail_idx]
            n_per = len(sents)
            for si in range(len(spans)):
                d1 = p_ent[si * n_per:(si + 1) * n_per]
                d2 = p_ent[len(spans) * n_per + si * n_per:
                           len(spans) * n_per + (si + 1) * n_per]
                rec["span_probs"].append(round(float(max(d1.max(), d2.max())), 6))
        premise = summary if summary.strip() else " "
        gp = evaluator._nli_predict([premise] * 12, hyp_texts)[:, entail_idx]
        rec["hyp_probs"] = [round(float(x), 6) for x in gp]
        records.append(rec)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"system": label, "n_posts": len(records), "posts": records}, f)
    print(f"dumped {label}: {len(records)} posts")
print("F3 prob dump DONE")
