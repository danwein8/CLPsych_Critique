"""J1 - 20b parse-failure audit (REBUTTAL_AGENT_PLAN.md, R1-2 / R3-5).

Which of the 120 rows failed (32 expected to be dropped from Table 14), by
system and by summary length; Mann-Whitney failed vs parsed; failure-mode
classification. Raw 20b generations were NOT saved by pipelines/llm_judge.py
(only the parsed per-summary CSV), so the lenient re-parse is impossible; the
classification below comes from the missing-value pattern of the parsed file.

Outputs (outputs/rebuttal/j1/):
  j1_failures_by_system.csv
  j1_failure_modes.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from common import (JC, JUDGE_20B_1LLM, JUDGE_20B_PAPER, JUDGE_20B_PER_SUMMARY,
                    JUDGE_20B_FULLRUN, REPO_ROOT, human_consensus, load_judge_raw,
                    out_dir, summary_lengths)
from scipy.stats import mannwhitneyu

OUT = out_dir("j1")
os.chdir(REPO_ROOT)

hcons = human_consensus()
jraw = load_judge_raw(JUDGE_20B_PAPER)
jraw = jraw.drop_duplicates(subset=["system", "post_id"], keep="first")

# the 120 items = human consensus index
assert set(jraw.set_index(["system", "post_id"]).index) == set(hcons.index), \
    "judge rows and human consensus items differ"

# per-item failure components
j_idx = jraw.set_index(["system", "post_id"])
components = {}
for idx in hcons.index:
    if idx not in j_idx.index:
        components[idx] = ["judge row missing"]
        continue
    row = j_idx.loc[idx]
    comp = []
    raw_nan = row.isna()
    if raw_nan[JC].all():
        comp.append("judge full parse failure (all 7 NaN)")
    else:
        if raw_nan["q3a_dominant_self_state"]:
            comp.append("judge q3a missing or NS")
        if str(row["q3d_polarity_correctness"]).strip() == "0/0":
            comp.append("judge q3d 0/0 (undefined fraction)")
        elif raw_nan["q3d_polarity_correctness"]:
            comp.append("judge q3d missing")
        for c in JC:
            if c not in ("q3a_dominant_self_state", "q3d_polarity_correctness") and raw_nan[c]:
                comp.append(f"judge {c.split('_')[0]} missing")
    for c in ("q3a_dominant_self_state", "q3d_polarity_correctness"):
        if pd.isna(hcons.loc[idx, c]):
            comp.append(f"human {c.split('_')[0]} NA")
    components[idx] = comp

failed_idx = [i for i, c in components.items() if c]
parsed_idx = [i for i, c in components.items() if not c]
print(f"failed (dropped from Table 14): {len(failed_idx)}; parsed: {len(parsed_idx)}")

# ── failure modes ───────────────────────────────────────────────────────────
lens = summary_lengths()
lens_idx = lens.set_index(["system", "post_id"])
per_sys_counts = {s: 0 for s in hcons.index.get_level_values("system").unique()}

mode_rows = []
modes = {}
for idx in failed_idx:
    m = " + ".join(components[idx]) if components[idx] else "none"
    modes.setdefault(m, []).append(idx)

order = ["BLUE", "EAIonFlux", "Official_baseline", "Ours"]
for m, idxs in sorted(modes.items(), key=lambda kv: -len(kv[1])):
    row = {"run": "paper 20b (llm_judge.csv)", "failure_mode": m, "n": len(idxs)}
    for s in order:
        row[s] = sum(1 for i in idxs if i[0] == s)
    mode_rows.append(row)

# supplementary runs in the same folder: complete parse failures
for run_name, path in [
    ("20b rerun (llm_judge_per_summary.csv)", JUDGE_20B_PER_SUMMARY),
    ("20b rerun (1llm_judge_per_summary.csv)", JUDGE_20B_1LLM),
    ("20b full-post run (llm_judge_gptoss/, 1084 rows)", JUDGE_20B_FULLRUN),
]:
    df = load_judge_raw(path)
    n_all = len(df)
    n_allnan = int(df[JC].isna().all(axis=1).sum())
    n_q3a = int(df["q3a_dominant_self_state"].isna().sum())
    n_q3d0 = int((df["q3d_polarity_correctness"].astype(str).str.strip() == "0/0").sum())
    row = {"run": run_name,
           "failure_mode": f"full parse failure rows: {n_allnan}/{n_all}; "
                           f"q3a NaN: {n_q3a}; q3d '0/0': {n_q3d0}",
           "n": n_allnan}
    for s in order:
        row[s] = int((df["system"] == s)[df[JC].isna().all(axis=1)].sum()) if s in set(df["system"]) else ""
    mode_rows.append(row)

pd.DataFrame(mode_rows).to_csv(os.path.join(OUT, "j1_failure_modes.csv"),
                                index=False)
print(f"wrote j1_failure_modes.csv ({len(mode_rows)} rows)")

# ── failures by system + length test ────────────────────────────────────────
def lens_of(idxs, col):
    return [lens_idx.loc[i, col] for i in idxs if i in lens_idx.index]


rows = []
for scope, sys_label in [("overall", "ALL")] + [(s, s) for s in order]:
    if scope == "overall":
        f_idx, p_idx = failed_idx, parsed_idx
    else:
        f_idx = [i for i in failed_idx if i[0] == sys_label]
        p_idx = [i for i in parsed_idx if i[0] == sys_label]
    f_tok, p_tok = lens_of(f_idx, "n_tokens"), lens_of(p_idx, "n_tokens")
    f_ch, p_ch = lens_of(f_idx, "n_chars"), lens_of(p_idx, "n_chars")
    if len(f_tok) >= 1 and len(p_tok) >= 1:
        try:
            u_tok, pval_tok = mannwhitneyu(f_tok, p_tok, alternative="two-sided",
                                           method="auto")
            u_ch, pval_ch = mannwhitneyu(f_ch, p_ch, alternative="two-sided",
                                         method="auto")
        except ValueError:
            u_tok = pval_tok = u_ch = pval_ch = float("nan")
    else:
        u_tok = pval_tok = u_ch = pval_ch = float("nan")
    rows.append({
        "scope": scope, "n_judged": len(f_idx) + len(p_idx),
        "n_failed": len(f_idx), "n_parsed": len(p_idx),
        "median_tokens_failed": pd.Series(f_tok).median(),
        "median_tokens_parsed": pd.Series(p_tok).median(),
        "mean_tokens_failed": round(pd.Series(f_tok).mean(), 2) if f_tok else float("nan"),
        "mean_tokens_parsed": round(pd.Series(p_tok).mean(), 2) if p_tok else float("nan"),
        "median_chars_failed": pd.Series(f_ch).median(),
        "median_chars_parsed": pd.Series(p_ch).median(),
        "mw_U_tokens": u_tok, "mw_p_tokens": pval_tok,
        "mw_U_chars": u_ch, "mw_p_chars": pval_ch,
    })
pd.DataFrame(rows).to_csv(os.path.join(OUT, "j1_failures_by_system.csv"),
                          index=False)
print("wrote j1_failures_by_system.csv")
print(pd.DataFrame(rows).to_string(index=False))

print("\nNOTE: raw 20b generations were not saved (pipelines/llm_judge.py writes "
      "only the parsed CSV), so failures cannot be re-parsed leniently; the "
      "classification above is the missing-value pattern of the parsed file. "
      "The 120b run DID save raw_outputs.jsonl (0 truncated, 0 unparsed).")
