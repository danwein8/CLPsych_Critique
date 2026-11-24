# CHECKPOINT — 2026-11-24: rebuttal Phase 0 + J1/J2/H1 done (approval gate)

## What changed and why
- `scripts/rebuttal/` (new, 5 files): `common.py` (shared loaders: 12-file
  3-rater human consensus, judge loaders, Gwet AC1 + Krippendorff alpha),
  `phase0_inputs.py`, `j1_parse_audit.py`, `j2_judge_comparison.py`,
  `h1_q3d_q3c.py`. Existing loaders reused (eval/judge_agreement.py,
  pipelines/llm_judge.py); nothing existing modified.
- Outputs written to `outputs/rebuttal/{phase0,j1,j2,h1}/` (gitignored):
  phase0_inputs.csv (43 rows), phase0_table_recomputed.csv (23 rows),
  phase0_goldrd_check.csv, phase0_table13_check.csv (84 cells),
  phase0_instance_scores_provenance.csv, phase0_table14_check.csv,
  j1_failures_by_system.csv, j1_failure_modes.csv, j2_agreement.csv,
  j2_bootstrap.csv, j2_judge_judge.csv, j2_q3a_na.csv, h1_q3d.csv,
  h1_q3c_bias.csv.
- `PROJECT_CONTEXT.md`: §0 new session block + NEXT STEP rewritten to the
  rebuttal plan; §4 scripts table rows for scripts/rebuttal/.

## git diff --stat HEAD
```
 scripts/rebuttal/common.py             | new
 scripts/rebuttal/phase0_inputs.py      | new
 scripts/rebuttal/j1_parse_audit.py     | new
 scripts/rebuttal/j2_judge_comparison.py | new
 scripts/rebuttal/h1_q3d_q3c.py         | new
 PROJECT_CONTEXT.md                     | edited (gitignored)
```
(outputs/rebuttal/ is gitignored; figure_generator.py/README.md modifications
are the user's own, untouched. NOT committing until approved — plan rule 9
says commit scripts only.)

## Deviations from the approved plan
- None in substance. Notes: (1) raw 20b generations were never saved by
  pipelines/llm_judge.py, so J1's lenient re-parse is impossible — the
  failure classification comes from the parsed file's missing-value pattern
  (q3a missing-or-NS cannot be distinguished without raw outputs; stated in
  the CSV). (2) J2's "common item set" is defined per question (items where
  human + both judges have that question); listwise would have needed a
  single n for all questions. (3) Length in J1 = whitespace tokens (no local
  Qwen tokenizer); char counts reported alongside; Mann-Whitney run on both.

## Uncertain / risky
- ST-top1..ST-top6 → repo system mapping is NOT derivable from the repo
  (phase0_inputs.csv uses "ST-top? (label)" placeholders). User must confirm.
- Table 3's exact row set is unknown (paper not in repo); F8 will diff
  against `paper_tables_current.txt` when the user pastes the rows.
- Table 13's human q3c column for Ours is a 2-rater consensus (sophie's typo
  column not aliased in the original run) while Table 14 uses 3 raters —
  8 Ours items differ by 0.33-0.5. Flagged in
  phase0_instance_scores_provenance.csv; J/H analyses use the Table-14
  (3-rater, alias-applied) consensus consistently.

## Verification (commands + actual output)
- `python scripts/rebuttal/phase0_inputs.py` → 5 CSVs written; Table 14
  reproduces EXACTLY (7/7 questions, n=88, ICC+Spearman to 4 dp);
  Table 13: 30 exact + 12 within-rounding (|Δρ| ≤ 0.0014, all q3b/q3d),
  0 mismatches; Gold/Rd: Table 3 values = corrected gold_random_retrieval
  rows (0.578/0.595/0.495), Table 11 values (0.609/0.529/0.469) =
  NEW_random_structural (the stale mislabeled row).
- `python scripts/rebuttal/j1_parse_audit.py` → 32 failed / 88 parsed ✓;
  all 28 judge q3a failures are BLUE rows; failed summaries are SHORTER
  (median 77 vs 224 tokens, MW p=3.6e-9).
- `python scripts/rebuttal/j2_judge_comparison.py` → 4 CSVs; 120b
  judge-human agreement ≈ 20b (q1 ICC 0.694 vs 0.646); all bootstrap CIs for
  (120b−20b) include 0 (q3d −0.127 [−0.287, 0.025]); judge-judge q1 ρ=0.72;
  q3a NA: human 14 (all BLUE), 20b 28 (all BLUE), 120b 34 (spread over all
  systems).
- `python scripts/rebuttal/h1_q3d_q3c.py` → 2 CSVs; human q3d share of 1.0
  0.74-0.92 per rater; 3-rater exact agreement 0.67, AC1 0.73, alpha 0.13
  (binary 0.25); judges assert more unsupported elements than humans for
  every system (q3c bias +0.39 to +1.24).
- `python tests/test_extract_final.py` → PASS ×8, "all tests passed".

## STOPPED here per the plan's Order §1
Awaiting approval of the Phase 0 findings + the plan for F1-F8, J3/J4 and
Phase 3 before writing any of their code.
