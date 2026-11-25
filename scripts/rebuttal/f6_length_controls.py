"""F6 - length controls (REBUTTAL_AGENT_PLAN.md F6, W14).

Truncation: every system's summary cut to the first k sentences (k = that
post's gold summary sentence count, nltk sent_tokenize). Recompute CS and
fidelity P/R/F1 per system (all 20 systems + 8B), the system rankings
before/after, and Spearman(mean length, metric) across systems before/after.

For a same-NLI-environment before/after comparison, the "before" fidelity is
recomputed from the F3 probability dumps (same local GPU run as the "after"
values), not from the cluster sweep.

Padding: gold summary + Constant-B appended; gold summary + U1 appended.
Paired Wilcoxon for the per-post change in CS and in fidelity F1 vs the
unpadded gold summary.

Outputs (outputs/rebuttal/f6/): f6_truncation.csv, f6_padding.csv
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, out_dir, wilcoxon_pair
from j4_metrics import SOURCES, load_official
from scipy.stats import spearmanr, kendalltau

OUT = out_dir("f6")
os.chdir(REPO_ROOT)

TRUNC_CS = "clpsych2025/evaluation/results/results_dev_2026-11-24_21-51-45.csv"
PAD_CS = "clpsych2025/evaluation/results/results_dev_2026-11-24_22-09-13.csv"
GOLD_CS = "outputs/results/results_dev_2026-10-25_23-13-20.csv"
FID_F6 = "outputs/rebuttal/f6/fidelity/abcd_fidelity_per_summary.csv"
PROBS_DIR = "outputs/rebuttal/f3/probs"

SYSTEMS = {k: v for k, v in SOURCES.items()}
REAL = [s for s in SYSTEMS if s not in
        ["Gold (summary)", "Constant-B", "Constant-C", "Constant-U1", "Constant-U2",
         "Constant-U3"]]
TRUNC_LABEL = {s: s for s in SYSTEMS}
TRUNC_LABEL["ST-top2 (8B)"] = "trunc-eaionflux_8b"
NAME_TO_TRUNC = {"ST-Baseline": "trunc-BASELINE", "ST-top1 (BLUE)": "trunc-BLUE",
                 "ST-top2 (70B)": "trunc-eaionflux", "ST-top2 (8B)": "trunc-eaionflux_8b",
                 "ST-top3 (Aquarius)": "trunc-aquarius", "ST-top4 (BULUSI)": "trunc-bulusi",
                 "ST-top5 (ISM)": "trunc-ism", "ST-top6 (uOttawa)": "trunc-uottawa_s2",
                 "Ours Rand/St": "trunc-random_structural", "Ours Gold/St": "trunc-gold_structural",
                 "Ours Gold/Rd": "trunc-gold_rand-retr", "Ours Gold (ZS)": "trunc-gold_zeroshot",
                 "Gold (summary)": "trunc-gold-summary", "Constant-B": "trunc-constant",
                 "Constant-C": "trunc-constant_timeline", "Constant-U1": "trunc-constant-u1",
                 "Constant-U2": "trunc-constant-u2", "Constant-U3": "trunc-constant-u3"}
# eval_systems file for length counting (same files as j4_metrics SOURCES)
FID_FILE = {s: v[3] for s, v in SYSTEMS.items()}
FID_ROW = {s: v[4] for s, v in SYSTEMS.items()}
DUMP = {"ST-Baseline": "BASELINE", "ST-top1 (BLUE)": "BLUE", "ST-top2 (70B)": "eaionflux",
        "ST-top2 (8B)": "eaionflux_8b", "ST-top3 (Aquarius)": "aquarius",
        "ST-top4 (BULUSI)": "bulusi", "ST-top5 (ISM)": "ism",
        "ST-top6 (uOttawa)": "uottawa_s2", "Ours Rand/St": "random_structural",
        "Ours Gold/St": "gold_structural", "Ours Gold/Rd": "gold_rand-retr",
        "Ours Gold (ZS)": "gold_zeroshot", "Gold (summary)": "gold-summary",
        "Constant-B": "constant", "Constant-C": "constant_timeline",
        "Constant-U1": "constant-u1", "Constant-U2": "constant-u2",
        "Constant-U3": "constant-u3"}


def mean_tokens(path, annotated):
    """Mean whitespace tokens over the 199 annotated posts ONLY.

    The pre-2026-11-25 version averaged over every post in the file (343 for
    16 of the 18 submissions, whose unannotated posts carry empty summaries),
    diluting those rows by exactly 199/343 = 0.580175 (audit a3). Passing the
    annotated post-id set restricts every row to the 199-post scope; the
    truncated condition files keep the same filter (their unannotated posts
    were never truncated)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    toks = []
    for _tl, d in data.items():
        for pid, e in (d.get("post_level", {}) or {}).items():
            if str(pid) not in annotated:
                continue
            toks.append(len((((e or {}).get("summary", "")) or "").split()))
    assert len(toks) == 199, f"{path}: {len(toks)} annotated posts"
    return sum(toks) / len(toks)


def dump_f1(label, tau=0.5):
    with open(os.path.join(PROBS_DIR, f"{label}.json"), encoding="utf-8") as f:
        d = json.load(f)
    vals = []
    for p in d["posts"]:
        if p["n_gold_spans"] == 0:
            continue
        covered = sum(1 for pr in p["span_probs"] if pr >= tau)
        recall = covered / p["n_gold_spans"]
        asserted = [i for i, pr in enumerate(p["hyp_probs"]) if pr >= tau]
        gold = set(p["gold_slot_idx"])
        precision = 1.0 if not asserted else len(set(asserted) & gold) / len(asserted)
        f1 = 0.0 if recall == 0 else (2 * recall * precision / (recall + precision))
        vals.append((p["post_id"], f1))
    return pd.DataFrame(vals, columns=["post_id", "f1"]).set_index("post_id")


# ── truncation table ────────────────────────────────────────────────────────
# annotated post ids (the 199 with gold summaries; ids only)
ANNOTATED = set(load_official(SOURCES["ST-top1 (BLUE)"][0], "BLUE", "BLUE").index.astype(str))
assert len(ANNOTATED) == 199

tr_cs = pd.read_csv(TRUNC_CS)
tr_cs = tr_cs[tr_cs["task"].astype(str) == "B"]
tr_fid = pd.read_csv(FID_F6)
tr_fid["system"] = tr_fid["system"].astype(str).str.strip()

# the official scorer splits filenames on "_": team_name for files whose label
# contains an underscore is the part before it (e.g. trunc-eaionflux_8b ->
# team trunc-eaionflux, submission 8b). The 19-system run is 21-51-45; the
# three late-scored files (gold-zeroshot, constant-u2, constant-u3) each got
# their own results CSV.
CS_AFTER = {
    "ST-Baseline": (TRUNC_CS, "trunc-BASELINE", None),
    "ST-top1 (BLUE)": (TRUNC_CS, "trunc-BLUE", None),
    "ST-top2 (70B)": (TRUNC_CS, "trunc-eaionflux", "trunc-eaionflux"),
    "ST-top2 (8B)": (TRUNC_CS, "trunc-eaionflux", "8b"),
    "ST-top3 (Aquarius)": (TRUNC_CS, "trunc-aquarius", None),
    "ST-top4 (BULUSI)": (TRUNC_CS, "trunc-bulusi", None),
    "ST-top5 (ISM)": (TRUNC_CS, "trunc-ism", None),
    "ST-top6 (uOttawa)": (TRUNC_CS, "trunc-uottawa", "s2"),
    "Ours Rand/St": (TRUNC_CS, "trunc-random", "structural"),
    "Ours Gold/St": (TRUNC_CS, "trunc-gold", "structural"),
    "Ours Gold/Rd": (TRUNC_CS, "trunc-gold", "rand-retr"),
    "Ours Gold (ZS)": ("clpsych2025/evaluation/results/results_dev_2026-11-24_22-22-08.csv",
                       "trunc-gold-zeroshot", None),
    "Gold (summary)": (TRUNC_CS, "trunc-gold-summary", None),
    "Constant-B": (TRUNC_CS, "trunc-constant", "trunc-constant"),
    "Constant-C": (TRUNC_CS, "trunc-constant", "timeline"),
    "Constant-U1": (TRUNC_CS, "trunc-constant-u1", None),
    "Constant-U2": ("clpsych2025/evaluation/results/results_dev_2026-11-24_22-23-21.csv",
                    "trunc-constant-u2", None),
    "Constant-U3": ("clpsych2025/evaluation/results/results_dev_2026-11-24_22-23-48.csv",
                    "trunc-constant-u3", None),
}
# fidelity: main run + the late u2/u3 run
fid_frames = [pd.read_csv(FID_F6),
              pd.read_csv("outputs/rebuttal/f6/fidelity_u23/abcd_fidelity_per_summary.csv")]
tr_fid = pd.concat(fid_frames, ignore_index=True)
tr_fid["system"] = tr_fid["system"].astype(str).str.strip()

rows = []
for system in SYSTEMS:
    rc, team, subm, _, _ = SOURCES[system]
    before_off = load_official(rc, team, subm)
    csv_after, cs_team, cs_subm = CS_AFTER[system]
    cs_df = pd.read_csv(csv_after) if csv_after != TRUNC_CS else tr_cs
    sub = cs_df[(cs_df["team_name"] == cs_team)
                & (cs_df["metric"] == "post_mean_consistency_gold")]
    if cs_subm is not None:
        sub = sub[sub["submission_id"] == cs_subm]
    after_cs = sub.groupby("post_id")["value"].mean()
    assert len(after_cs) == 199, f"{system}: {len(after_cs)} truncated CS posts"
    frow = tr_fid[tr_fid["system"] == NAME_TO_TRUNC[system]].set_index("post_id")["f1"]
    before_f1 = dump_f1(DUMP[system])["f1"]
    rows.append({
        "system": system,
        "cs_before": round(before_off["cs_gold"].mean(), 6),
        "cs_after": round(float(after_cs.mean()), 6),
        "fid_f1_before": round(float(before_f1.mean()), 6),
        "fid_f1_after": round(float(frow.mean()), 6),
    })
trunc = pd.DataFrame(rows)

# rankings + Spearman(length, metric)
import glob  # noqa: E402

trunc["tokens_before"] = [mean_tokens(p, ANNOTATED) for p in
                          ["eval_systems/BASELINE.json", "eval_systems/BLUE.json",
                           "eval_systems/eaionflux.json", "outputs/eaion_flux/aeion-flux_task-b-k5.json",
                           "eval_systems/aquarius.json", "eval_systems/bulusi.json",
                           "eval_systems/ism.json", "eval_systems/uottawa_s2.json",
                           "eval_systems/random_structural_newprompt.json",
                           "eval_systems/gold_structural_newprompt.json",
                           "eval_systems/gold_rand-retr.json", "eval_systems/gold_zeroshot.json",
                           "eval_systems/baseline_goldsummary.json", "eval_systems/baseline_constant.json",
                           "eval_systems/constant-timeline.json", "eval_systems/constant-u1.json",
                           "eval_systems/constant-u2.json", "eval_systems/constant-u3.json"]]
trunc["tokens_after"] = [mean_tokens(
    os.path.join(OUT, "truncated", f + ".json"), ANNOTATED) for f in
    [NAME_TO_TRUNC[s].replace("trunc-", "") for s in SYSTEMS]]

tau_f1, p_f1 = kendalltau(trunc["fid_f1_before"], trunc["fid_f1_after"])
tau_cs, p_cs = kendalltau(trunc["cs_before"], trunc["cs_after"])
rho_len_f1_b, _ = spearmanr(trunc["tokens_before"], trunc["fid_f1_before"])
rho_len_f1_a, _ = spearmanr(trunc["tokens_after"], trunc["fid_f1_after"])
rho_len_cs_b, _ = spearmanr(trunc["tokens_before"], trunc["cs_before"])
rho_len_cs_a, _ = spearmanr(trunc["tokens_after"], trunc["cs_after"])
# same over the real (non-oracle, non-constant) subset
real_df = trunc[trunc["system"].isin([s for s in REAL])]
rho_len_f1_b_r, _ = spearmanr(real_df["tokens_before"], real_df["fid_f1_before"])
rho_len_f1_a_r, _ = spearmanr(real_df["tokens_after"], real_df["fid_f1_after"])
rho_len_cs_b_r, _ = spearmanr(real_df["tokens_before"], real_df["cs_before"])
rho_len_cs_a_r, _ = spearmanr(real_df["tokens_after"], real_df["cs_after"])
trunc.to_csv(os.path.join(OUT, "f6_truncation.csv"), index=False)
print("wrote f6_truncation.csv")
print(trunc.round(4).to_string(index=False))
print(f"\nKendall tau F1 before-vs-after: {tau_f1:.4f} (p={p_f1:.3g}); "
      f"CS: {tau_cs:.4f} (p={p_cs:.3g})")
print(f"Spearman(length, F1): before {rho_len_f1_b:.3f} -> after {rho_len_f1_a:.3f} "
      f"(real subset {rho_len_f1_b_r:.3f} -> {rho_len_f1_a_r:.3f})")
print(f"Spearman(length, CS): before {rho_len_cs_b:.3f} -> after {rho_len_cs_a:.3f} "
      f"(real subset {rho_len_cs_b_r:.3f} -> {rho_len_cs_a_r:.3f})")

# ── padding Wilcoxon ─────────────────────────────────────────────────────────
gold_cs = pd.read_csv(GOLD_CS)
gold_cs = gold_cs[(gold_cs["team_name"] == "gold-summary")
                  & (gold_cs["task"].astype(str) == "B")
                  & (gold_cs["metric"] == "post_mean_consistency_gold")]
gold_cs = gold_cs.set_index("post_id")["value"]
pad_cs = pd.read_csv(PAD_CS)
pad_fid = pd.read_csv(FID_F6)
pad_fid["system"] = pad_fid["system"].astype(str).str.strip()
gold_f1 = dump_f1("gold-summary")["f1"]

prow = []
for cond, cs_team in [("gold + Constant-B", "pad-gold-cb"), ("gold + U1", "pad-gold-u1")]:
    sub = pad_cs[(pad_cs["team_name"] == cs_team)
                 & (pad_cs["task"].astype(str) == "B")
                 & (pad_cs["metric"] == "post_mean_consistency_gold")]
    after = sub.set_index("post_id")["value"]
    both = pd.DataFrame({"before": gold_cs, "after": after}).dropna()
    res_cs = wilcoxon_pair(both["after"].to_numpy(), both["before"].to_numpy())
    fa = pad_fid[pad_fid["system"] == cs_team].set_index("post_id")["f1"]
    bothf = pd.DataFrame({"before": gold_f1, "after": fa}).dropna()
    res_f1 = wilcoxon_pair(bothf["after"].to_numpy(), bothf["before"].to_numpy())
    prow.append({"condition": cond,
                "cs_before_mean": round(float(both["before"].mean()), 6),
                "cs_after_mean": round(float(both["after"].mean()), 6),
                "cs_test": "Wilcoxon paired, after vs before",
                **{f"cs_{k}": v for k, v in res_cs.items()},
                "fid_f1_before_mean": round(float(bothf["before"].mean()), 6),
                "fid_f1_after_mean": round(float(bothf["after"].mean()), 6),
                "fid_f1_test": "Wilcoxon paired, after vs before",
                **{f"fid_f1_{k}": v for k, v in res_f1.items()}})
pad = pd.DataFrame(prow)
pad.to_csv(os.path.join(OUT, "f6_padding.csv"), index=False)
print("\nwrote f6_padding.csv")
print(pad[["condition", "cs_before_mean", "cs_after_mean", "cs_p_value", "cs_r",
           "fid_f1_before_mean", "fid_f1_after_mean", "fid_f1_p_value", "fid_f1_r"]]
      .round(4).to_string(index=False))
print("\nF6 DONE")
