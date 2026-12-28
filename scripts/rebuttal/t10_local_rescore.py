"""Local uniform-environment rescore of all 18 one-shot Table-10 conditions
(CS via the official 2025 scorer + ABCD-fidelity F1) from the STORED
new-prompt summaries — no summary is regenerated. Output goes to a NEW
folder (nothing is overwritten):

    outputs/rebuttal/t10_local_rescore_<ts>/
        submissions/   staging copies (gprR_<label>-<mode>.json)
        results_local.csv            per-post CS from run.py (all 18)
        abcd_fidelity/               per-summary fidelity (all 18)
        t10_local_condition_table.csv   old-vs-new mean CS/F1 per condition
        t10_pooled_label_source_local.csv

Usage (from the repo root, venv python):
    python scripts/rebuttal/t10_local_rescore.py score      # ~1 h GPU
    python scripts/rebuttal/t10_local_rescore.py fidelity   # ~40 min GPU
    python scripts/rebuttal/t10_local_rescore.py analyze    # no GPU

The pooled label-source test in analyze uses the SAME six one-shot
retrieval methods for every label source (structural, semantic, a0.25,
a0.50, a0.75, rand-retr), equal weight per post, zero-shot excluded,
paired Wilcoxon + Holm over the 3 pairs per metric — identical to
t10_rebuild_newprompt.py's pooled test, but on the local scores only.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import REPO_ROOT, holm, wilcoxon_pair

os.chdir(REPO_ROOT)

# (label, mode) -> submission file with the stored new-prompt summaries
CONDITIONS = {
    ("Gold", "structural"): "eval_systems/gold_structural_newprompt.json",
    ("Gold", "semantic"): "outputs/sweep_rerun/gold_semantic.json",
    ("Gold", "a0.25"): "outputs/gpu_run_20261226-204856/scoring_c/submissions/gold_hybrid-a0.25.json",
    ("Gold", "a0.50"): "outputs/sweep_rerun/gold_hybrid-a0.50.json",
    ("Gold", "a0.75"): "outputs/gpu_run_20261226-204856/scoring_c/submissions/gold_hybrid-a0.75.json",
    ("Gold", "rand-retr"): "eval_systems/gold_rand-retr.json",
    ("Predicted", "structural"): "outputs/sweep_rerun/predicted_structural.json",
    ("Predicted", "semantic"): "outputs/sweep_rerun/predicted_semantic.json",
    ("Predicted", "a0.25"): "outputs/gpu_run_20261226-204856/scoring_c/submissions/predicted_hybrid-a0.25.json",
    ("Predicted", "a0.50"): "outputs/sweep_rerun/predicted_hybrid-a0.50.json",
    ("Predicted", "a0.75"): "outputs/gpu_run_20261226-204856/scoring_c/submissions/predicted_hybrid-a0.75.json",
    ("Predicted", "rand-retr"): "outputs/rebuttal/t10_rescore/submissions/predicted_rand-retr.json",
    ("Random", "structural"): "outputs/sweep_rerun_random/random_structural.json",
    ("Random", "semantic"): "outputs/gpu_run_20261226-204856/scoring_c/submissions/random_semantic.json",
    ("Random", "a0.25"): "outputs/gpu_run_20261226-204856/scoring_c/submissions/random_hybrid-a0.25.json",
    ("Random", "a0.50"): "outputs/gpu_run_20261226-204856/scoring_c/submissions/random_hybrid-a0.50.json",
    ("Random", "a0.75"): "outputs/gpu_run_20261226-204856/scoring_c/submissions/random_hybrid-a0.75.json",
    ("Random", "rand-retr"): "outputs/rebuttal/t10_rescore/submissions/random_rand-retr.json",
}
LABELS = ["Gold", "Predicted", "Random"]
MODES = ["structural", "semantic", "a0.25", "a0.50", "a0.75", "rand-retr"]
PREFIX = "gprR_"


def out_dir(args):
    return args.out_dir


def stage(args):
    """Copy every submission to <out>/submissions/<label>-<mode>.json."""
    sub = os.path.join(args.out_dir, "submissions")
    os.makedirs(sub, exist_ok=True)
    for (label, mode), src in CONDITIONS.items():
        dst = os.path.join(sub, f"{label}-{mode}.json")
        with open(src, "rb") as f_in, open(dst, "wb") as f_out:
            f_out.write(f_in.read())
        print(f"staged {src} -> {dst}")
    print(f"staged {len(CONDITIONS)} submissions")


def score(args):
    """Score all 18 staged submissions in ONE official-scorer run."""
    sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import gpu_run_helpers as gh
    paths = [os.path.join(args.out_dir, "submissions", f"{l}-{m}.json")
             for l in LABELS for m in MODES]
    for p in paths:
        assert os.path.exists(p), p
    gh.score_with_scorer(paths, PREFIX,
                         os.path.join(args.out_dir, "results_local.csv"),
                         "[local-rescore] ")


def fidelity(args):
    """One abcd_fidelity run over all 18 submissions."""
    import subprocess
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    cmd = [sys.executable, "pipelines/abcd_fidelity.py",
           "--post_data", "post_data.csv",
           "--output_dir", os.path.join(args.out_dir, "abcd_fidelity")]
    for l in LABELS:
        for m in MODES:
            cmd += ["--system", f"{l}-{m}="
                    f"{os.path.join(args.out_dir, 'submissions', l + '-' + m + '.json')}"]
    rc = subprocess.call(cmd, env=env)
    sys.exit(rc)


def local_series(args):
    """(label, mode) -> (CS series from results_local.csv, F1 series)."""
    res = pd.read_csv(os.path.join(args.out_dir, "results_local.csv"))
    fid = pd.read_csv(os.path.join(args.out_dir, "abcd_fidelity",
                                   "abcd_fidelity_per_summary.csv"))
    cs, f1 = {}, {}
    for l in LABELS:
        for m in MODES:
            s = res[(res["team_name"] == "gprR")
                    & (res["submission_id"] == f"{l}-{m}")
                    & (res["metric"] == "post_mean_consistency_gold")]
            assert len(s) == 199, f"CS rows {l}-{m}: {len(s)}"
            cs[(l, m)] = s.set_index("post_id")["value"]
            t = fid[fid["system"] == f"{l}-{m}"]
            assert len(t) == 199, f"F1 rows {l}-{m}: {len(t)}"
            f1[(l, m)] = t.set_index("post_id")["f1"]
    return cs, f1


def analyze(args):
    cs, f1 = local_series(args)
    old = pd.read_csv(args.old_table)  # t10_condition_sources.csv (mixed env)
    old = old.set_index(["label", "method"])

    rows = []
    old_method = {"rand-retr": "random"}   # old table's display name
    for l in LABELS:
        for m in MODES:
            o = old.loc[(l, old_method.get(m, m))]
            n_cs, n_f1 = float(cs[(l, m)].mean()), float(f1[(l, m)].mean())
            rows.append({"label": l, "method": m,
                         "mean_cs_old": o["mean_cs"], "mean_cs_local": n_cs,
                         "d_cs": n_cs - o["mean_cs"],
                         "mean_f1_old": o["mean_f1"], "mean_f1_local": n_f1,
                         "d_f1": n_f1 - o["mean_f1"]})
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(args.out_dir, "t10_local_condition_table.csv"),
                index=False)
    print("── old (mixed env) vs local rescore, per condition ──")
    print(comp.to_string(index=False,
                         formatters={c: (lambda v: f"{v:.6f}") for c in
                                     ["mean_cs_old", "mean_cs_local", "d_cs",
                                      "mean_f1_old", "mean_f1_local", "d_f1"]}))
    moved = comp[(comp["d_cs"].abs() > 0.001) | (comp["d_f1"].abs() > 0.001)]
    print(f"\nconditions with |delta| > 0.001: {len(moved)}")
    if len(moved):
        print(moved[["label", "method", "d_cs", "d_f1"]].to_string(index=False))

    # pooled tests on the LOCAL scores only (identical procedure to
    # t10_rebuild_newprompt.py: six modes, equal weight per post, Holm)
    def pooled(label, data):
        vals = [data[(label, m)] for m in MODES]
        assert len(vals) == 6
        return pd.concat(vals).groupby(level=0).mean()

    pooled_rows = []
    for metric_name, data in [("cs", cs), ("f1", f1)]:
        fam = []
        for a, b in [("Gold", "Predicted"), ("Gold", "Random"),
                     ("Predicted", "Random")]:
            x = pooled(a, data)
            y = pooled(b, data)
            common = x.index.intersection(y.index)
            res_ = wilcoxon_pair(x.loc[common].to_numpy(), y.loc[common].to_numpy())
            fam.append({"metric": metric_name, "pair": f"{a} vs {b}", **res_})
        for row, p_adj in zip(fam, holm([r["p_value"] for r in fam])):
            row["p_holm"] = p_adj
            pooled_rows.append(row)
    local_pooled = pd.DataFrame(pooled_rows)
    local_pooled.to_csv(os.path.join(args.out_dir,
                                      "t10_pooled_label_source_local.csv"),
                         index=False)
    print("\n── pooled label-source test, LOCAL scores only ──")
    print(local_pooled.to_string(index=False))
    try:
        mixed = pd.read_csv(args.mixed_pooled)
        print("\n── previous (mixed-environment) results for comparison ──")
        print(mixed.to_string(index=False))
    except OSError:
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="outputs/rebuttal/t10_local_rescore_20261227")
    p.add_argument("--old_table",
                   default="outputs/rebuttal/t10_rebuild/t10_condition_sources.csv")
    p.add_argument("--mixed_pooled",
                   default="outputs/rebuttal/t10_rebuild/t10_pooled_label_source.csv")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage")
    sub.add_parser("score")
    sub.add_parser("fidelity")
    sub.add_parser("analyze")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    {"stage": stage, "score": score, "fidelity": fidelity,
     "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
