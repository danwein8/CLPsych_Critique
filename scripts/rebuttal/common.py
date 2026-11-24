"""Shared loaders and stats for the rebuttal analyses (Phase 0, J1, J2, H1).

Rules obeyed (REBUTTAL_AGENT_PLAN.md):
- local files only; no post text / gold summaries / evidence spans are ever
  printed or written by this module - only ids, counts and numbers;
- new outputs go to outputs/rebuttal/<task_id>/ only;
- existing loaders from eval/judge_agreement.py and pipelines/llm_judge.py are
  reused (never rewritten).

The paper's Table 14 (20b judge, n=88) is reproduced exactly by:
  judge  = outputs/llm_judge_gptoss_v2/llm_judge.csv
  human  = the 12 rHuman_Evals_main files (3 raters: alex, sophie, Nasrin x
           4 systems), q3c alias q3b_unsupported_elements applied,
  q3c oriented lower-is-better (negated) on both sides.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "eval"))

import pandas as pd  # noqa: E402
from judge_agreement import (  # noqa: E402
    JUDGE_COLS_DEFAULT,
    coerce_numeric,
    icc_full,
    load_ratings,
    resolve_col,
)

JC = JUDGE_COLS_DEFAULT  # q1, q2, q3, q3a, q3b, q3c, q3d
LOWER_IS_BETTER_SUBSTR = "unsupported"  # q3c only

# The 12 human rater files behind Table 14 (path=label, rater parsed from name).
HUMAN_MAIN_12 = [
    ("rHuman_Evals_main/selected_blue_summaries_task_b_human_annotation_alex.xlsx", "BLUE", "alex"),
    ("rHuman_Evals_main/selected_blue_summaries_task_b_human_annotation_sophie.csv", "BLUE", "sophie"),
    ("rHuman_Evals_main/N_BLUE.xlsx", "BLUE", "Nasrin"),
    ("rHuman_Evals_main/selected_official_baseline_summaries_task_b_human_annotation_alex.xlsx", "Official_baseline", "alex"),
    ("rHuman_Evals_main/selected_official_baseline_summaries_task_b_human_annotation_sophie.csv", "Official_baseline", "sophie"),
    ("rHuman_Evals_main/N_Baseline.xlsx", "Official_baseline", "Nasrin"),
    ("rHuman_Evals_main/EAIonFlux_summaries_alex.xlsx", "EAIonFlux", "alex"),
    ("rHuman_Evals_main/EAIonFlux_summaries_sophie.csv", "EAIonFlux", "sophie"),
    ("rHuman_Evals_main/N_EAIon.xlsx", "EAIonFlux", "Nasrin"),
    ("rHuman_Evals_main/selected_our_best_task_b_summaries_human_annotation_alex.xlsx", "Ours", "alex"),
    ("rHuman_Evals_main/selected_our_best_task_b_summaries_human_annotation_sophie.csv", "Ours", "sophie"),
    ("rHuman_Evals_main/N_Ours.xlsx", "Ours", "Nasrin"),
]

JUDGE_20B_PAPER = "outputs/llm_judge_gptoss_v2/llm_judge.csv"
JUDGE_20B_PER_SUMMARY = "outputs/llm_judge_gptoss_v2/llm_judge_per_summary.csv"
JUDGE_20B_1LLM = "outputs/llm_judge_gptoss_v2/1llm_judge_per_summary.csv"
JUDGE_20B_FULLRUN = "outputs/llm_judge_gptoss/llm_judge_per_summary.csv"
JUDGE_120B = "outputs/llm_judge_gptoss120b_20261123-185231/llm_judge.csv"

# The judged summaries (whose lengths J1 needs). Same files as
# pipelines/llm_judge.py DEFAULT_SYSTEMS.
JUDGED_SYSTEM_FILES = {
    "EAIonFlux": "outputs/eaion_flux/aeion-flux_task-b-k5.json",
    "BLUE": "outputs/BLUE/post_data_task_b_blue_baseline.csv",
    "Official_baseline": "outputs/Baseline/post_data_task_b_official_baseline.csv",
    "Ours": "clpsych2025/evaluation/official_run/random_structural.json",
}

REBUTTAL_OUT = os.path.join(REPO_ROOT, "outputs", "rebuttal")


def _rater_of(path):
    low = os.path.basename(path).lower()
    if "alex" in low:
        return "alex"
    if "sophie" in low:
        return "sophie"
    return "Nasrin"


def load_human_raw():
    """Stacked per-rater rows: rater, system, post_id, q1..q3d (coerced,
    q3c alias resolved). Duplicated post_id rows per file dropped (first kept),
    exactly as eval/judge_agreement.py:load_human_files does."""
    frames = []
    for spec, label, rater in HUMAN_MAIN_12:
        df = load_ratings(os.path.join(REPO_ROOT, spec))
        df.columns = df.columns.astype(str).str.strip()
        if df.duplicated(subset=["post_id"]).any():
            df = df.drop_duplicates(subset=["post_id"], keep="first")
        for c in JC:
            actual = resolve_col(df, c)
            if actual is not None:
                df[c] = coerce_numeric(df[actual])
        df = df[["post_id"] + [c for c in JC if c in df.columns]].copy()
        df["system"] = label
        df["rater"] = rater if rater else _rater_of(spec)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    # guarantee all 7 columns exist
    for c in JC:
        if c not in out.columns:
            out[c] = float("nan")
    return out[["rater", "system", "post_id"] + JC]


def human_consensus():
    """(system, post_id) -> 3-rater mean per question; q3c negated
    (lower-is-better), i.e. oriented exactly as in Table 14."""
    raw = load_human_raw()
    cons = raw.groupby(["system", "post_id"])[JC].mean()
    for c in cons.columns:
        if LOWER_IS_BETTER_SUBSTR in c.lower():
            cons[c] = -cons[c]
    return cons


def load_judge_raw(path):
    """Raw judge CSV: columns system, post_id, q1..q3d NOT coerced
    (q3b/q3d keep their 'X/Y' strings; missing = NaN)."""
    df = pd.read_csv(os.path.join(REPO_ROOT, path) if not os.path.isabs(path) else path)
    df.columns = df.columns.astype(str).str.strip()
    df["post_id"] = df["post_id"].astype(str)
    return df


def judge_consensus(path, orient_q3c=True):
    """(system, post_id) -> per-question means, coerced; q3c negated like
    Table 14 when orient_q3c (identical to judge_agreement.py's pipeline)."""
    df = load_judge_raw(path)
    coerced = df[["system", "post_id"]].copy()
    for c in JC:
        if c in df.columns:
            coerced[c] = coerce_numeric(df[c])
    cons = coerced.groupby(["system", "post_id"])[JC].mean()
    if orient_q3c:
        for c in cons.columns:
            if LOWER_IS_BETTER_SUBSTR in c.lower():
                cons[c] = -cons[c]
    return cons


def fraction_to_value(v):
    """"X/Y" -> X/Y as float; Y==0 -> NaN; already-numeric -> float."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return float("nan")
    s = str(v).strip()
    if "/" in s:
        parts = s.split("/")
        try:
            num, den = float(parts[0]), float(parts[1])
            return num / den if den != 0 else float("nan")
        except (ValueError, IndexError):
            return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def summary_lengths():
    """(system, post_id) -> {n_tokens (whitespace), n_chars} for the 120
    judged summaries. Lengths only; text is never returned."""
    from pipelines.llm_judge import load_summaries

    rows = []
    for label, path in JUDGED_SYSTEM_FILES.items():
        for r in load_summaries(os.path.join(REPO_ROOT, path), label):
            rows.append({
                "system": label, "post_id": r["post_id"],
                "n_tokens": len(r["summary"].split()),
                "n_chars": len(r["summary"]),
            })
    return pd.DataFrame(rows)


def out_dir(task_id):
    d = os.path.join(REBUTTAL_OUT, task_id)
    os.makedirs(d, exist_ok=True)
    return d


# ── Paired Wilcoxon + Holm (reuses eval/wilcoxon_fidelity_test.py's r) ──────

def wilcoxon_pair(x, y):
    """Paired Wilcoxon signed-rank with matched-pairs rank-biserial r =
    (W+ - W-) / (W+ + W-) (same as eval/wilcoxon_fidelity_test.py).
    Returns dict with n_total, n_eff, wins, ties, W, p, r, mean/median diff."""
    import numpy as np
    from scipy.stats import rankdata, wilcoxon

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    diff = x - y
    n_total = len(diff)
    wins_a = int((diff > 0).sum())
    wins_b = int((diff < 0).sum())
    ties = int((diff == 0).sum())
    n_eff = n_total - ties
    out = {"n_total": n_total, "n_eff": n_eff, "wins_a": wins_a,
           "wins_b": wins_b, "ties": ties,
           "mean_diff": float(np.mean(diff)) if n_total else float("nan"),
           "median_diff": float(np.median(diff)) if n_total else float("nan"),
           "W": float("nan"), "p_value": float("nan"), "r": float("nan")}
    if n_eff == 0:
        out["note"] = "all pairs identical"
        return out
    stat, p = wilcoxon(x, y)
    nonzero = diff[diff != 0]
    ranks = rankdata(np.abs(nonzero))
    w_plus = float(np.sum(ranks[nonzero > 0]))
    w_minus = float(np.sum(ranks[nonzero < 0]))
    total = w_plus + w_minus
    out.update({"W": float(stat), "p_value": float(p),
                "r": (w_plus - w_minus) / total if total > 0 else 0.0})
    return out


def holm(pvals):
    """Holm-Bonferroni: returns adjusted p-values in the original order."""
    import numpy as np

    p = np.asarray(pvals, float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ── Gwet's AC1 and Krippendorff's alpha (nominal; missing data allowed) ──────

def gwet_ac1(ratings):
    """ratings: list of items, each a list of the raters' values (NaN allowed).
    Nominal categories = the distinct observed values. Items with < 2 ratings
    are dropped. Returns (ac1, pa, pe, n_items_used) or (nan, .., 0)."""
    import math

    items = []
    for vals in ratings:
        v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
        if len(v) >= 2:
            items.append(v)
    if not items:
        return float("nan"), float("nan"), float("nan"), 0
    cats = sorted({x for v in items for x in v})
    # Pa: per-item observed agreement
    pa_num = 0.0
    for v in items:
        counts = {c: v.count(c) for c in set(v)}
        r_i = len(v)
        pa_num += sum(k * (k - 1) for k in counts.values()) / (r_i * (r_i - 1))
    pa = pa_num / len(items)
    # Pe: Gwet's chance estimate over the overall category proportions
    all_vals = [x for v in items for x in v]
    n_tot = len(all_vals)
    pe = sum((all_vals.count(c) / n_tot) * (1 - all_vals.count(c) / n_tot)
             for c in cats) / (len(cats) - 1) if len(cats) > 1 else float("nan")
    if pe == 1.0 or math.isnan(pe):
        return float("nan"), pa, pe, len(items)
    return (pa - pe) / (1 - pe), pa, pe, len(items)


def krippendorff_alpha_nominal(ratings):
    """ratings: list of items, each a list of the raters' values (NaN allowed).
    Coincidence-matrix formulation; items with < 2 ratings dropped.
    Returns (alpha, n_pairs) or (nan, 0)."""
    import math

    from collections import Counter

    o = Counter()
    n = 0
    for vals in ratings:
        v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
        if len(v) < 2:
            continue
        for i in range(len(v)):
            for j in range(len(v)):
                if i != j:
                    o[(v[i], v[j])] += 1
                    n += 1
    if n == 0:
        return float("nan"), 0
    marg = Counter()
    for (u, _), cnt in o.items():
        marg[u] += cnt
    do_num = sum(cnt for (u, w), cnt in o.items() if u != w)
    do = do_num / n
    de_num = sum(c * (n - c) for c in marg.values())
    de = de_num / (n * (n - 1)) if n > 1 else float("nan")
    if de == 0 or math.isnan(de):
        return float("nan"), n
    return 1.0 - do / de, n
