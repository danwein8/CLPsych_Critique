# Running the gpt-oss-120b judge on the cluster

Re-runs the LLM-as-a-judge evaluation (same rubric, posts, systems, parser and
output format as the gpt-oss:20b Ollama run in `pipelines/llm_judge.py`) with
gpt-oss-120b via vLLM 0.32, tensor parallel over 2 GPUs.

Run everything from the repo root, inside `tmux` (the full run is long).

## 0. Shell and environment

```bash
bash
GPU=4,5 source ~/dweiner/cluster_env.sh   # use whichever two GPUs are free
cd <repo root>
```

The env script sets CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER, NCCL_P2P_DISABLE=1,
VLLM_USE_FLASHINFER_SAMPLER=0, HF_HOME, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1,
NLTK_DATA. The judge script never sets or overrides any of these. Set `GPU=4,5`
to whichever two free A40s you pick — the script derives `--tp` from the number
of visible GPUs.

## 1. Preflight check (no model load)

```bash
python scripts/judge_gptoss120b.py --check
```

Prints PASS/FAIL for: model dir + config.json + safetensors; the 4 input files
(30 summaries each, 120 total, 30 posts); the 8 env vars; GPU count and free
memory (>= 42 GB per GPU). Exits nonzero on any FAIL.

## 2. Smoke run (first 4 prompts)

```bash
python scripts/judge_gptoss120b.py --limit 4
```

Before generating, this renders the first prompt through the tokenizer chat
template with `reasoning_effort="medium"` (the default) and prints it — confirm
the rendered template contains `Reasoning: medium`. Outputs land in
`outputs/llm_judge_gptoss120b_<timestamp>/` with 4 rows.

## 3. Full run

```bash
python scripts/judge_gptoss120b.py
```

~120 prompts, one batched `llm.chat` call. Progress lines are printed at each
stage (prompts built, model loading, generation started/finished, files
written). Raw full outputs are written to `raw_outputs.jsonl` immediately
after generation, before parsing — if the parser crashes, the run is not lost.

Output folder `outputs/llm_judge_gptoss120b_<timestamp>/`:

| File | Contents |
|---|---|
| `llm_judge.csv` / `llm_judge_per_summary.csv` | ratings, same format/filenames as the 20b outputs (`system, post_id, q1..q3d`) |
| `raw_outputs.jsonl` | raw generation per item (full raw output + extracted final channel, finish_reason, truncated flag) |
| `settings.json` | model, backend, vLLM version, tp, max_model_len, temperature, reasoning effort + how passed, max_tokens, n prompts, empty/truncated count, parse failures, runtime, git commit, and the mirrored 20b run settings |

## 4. What to inspect after the run

- `settings.json` — `empty_or_truncated` count should be ~0; parse failures per question should be low.
- `raw_outputs.jsonl` spot check: the `final` field should contain JSON, the `raw_output` the reasoning + answer.
- Empty/truncated or unparsed items are listed in the run log.

## 5. Transfer back and analyze

```bash
scp -r <cluster>:<repo>/outputs/llm_judge_gptoss120b_<timestamp>/ outputs/
```

Then locally, agreement + correlation run unchanged on the new folder:

```bash
python eval/judge_agreement.py \
    --judge outputs/llm_judge_gptoss120b_<timestamp>/llm_judge.csv \
    --human "rHuman_evals/N_BLUE.csv=BLUE" "rHuman_evals/N_EAIon.csv=EAIonFlux" \
            "rHuman_evals/N_Baseline.csv=Official_baseline" "rHuman_evals/N_Ours.csv=Ours" \
    --human_lower_is_better unsupported \
    --output_dir outputs/judge_agreement_gptoss120b
```

## Notes

- Mirrored from the 20b run: temperature 0.1, single user message (no system
  message), same parser and rubric, max_tokens 3000 (= Ollama num_predict 3000),
  and reasoning effort "medium" (= gpt-oss default effort, matching Ollama
  `think=True`) via `chat_template_kwargs={"reasoning_effort": "medium"}`.
  Override with `--reasoning_effort {low,medium,high}`. The only remaining
  difference is the model itself.
- The 30 human-eval post ids are embedded in the script, so the human
  annotation files do not need to be on the cluster.
- Never write into the 20b output folder (`outputs/llm_judge_gptoss*`); the
  script refuses a non-empty output directory unless it contains a
  `raw_outputs.jsonl` to resume from (per-system checkpointing, see J4).

## 6. J3 — repeat seeds on the 120 human-eval prompts (new 2026-11-24)

Same run as §3 with `--seed 1` and `--seed 2` (seed 0 = the completed run in
`outputs/llm_judge_gptoss120b_20261123-185231/`). Temperature 0.1 still
samples, so different seeds give different draws; the seed is passed to the
vLLM engine and logged in `settings.json`. Two new timestamped folders:

```bash
python scripts/judge_gptoss120b.py --seed 1
python scripts/judge_gptoss120b.py --seed 2
```

(No preflight needed if §1 already passed; optionally `--limit 4` first.)
Scp both folders back; the J3 analysis (agreement across the 3 seeds,
ICC(2,1) + exact match per question, and the range of judge-human agreement
across seeds) runs locally from the three `llm_judge.csv` files.

## 7. J4 — judge on all systems over all 199 gold posts (new 2026-11-24)

18 systems x 199 posts = 3582 judgments (ST-Baseline, ST-top1..ST-top6,
ST-top2 (8B), Ours Rand/St / Gold/St / Gold/Rd / Gold (ZS) — NEW-prompt files,
matching the paper's Table 3/11 ours rows —, Gold (summary) as the reference
sanity row, Constant-B, Constant-C, Constant-U1..U3; Empty excluded). The
post set is the 199 dev.json posts with gold summaries.

First make sure the cluster's `eval_systems/` contains the three off-topic
constant files (regenerate locally if missing — run from the repo root, then
scp):

```bash
python pipelines/make_degenerate_baselines.py \
    --task_b_results outputs/sweep_rerun/task_b_results_gold_structural_20260824-010147.json \
    --output_dir eval_systems --skip_default_baselines \
    --extra_constant "constant-u1=The meeting has been moved to Thursday afternoon in the main conference room." \
    --extra_constant "constant-u2=Fresh tomatoes and basil make a simple summer pasta sauce." \
    --extra_constant "constant-u3=The train to the city center departs every morning at eight o'clock."
```

Preflight (checks 199 posts x 18 systems = 3582 + gold summary/evidence for
every post):

```bash
python scripts/judge_gptoss120b.py --check --systems rebuttal_all --posts all
```

Smoke (first 4 prompts, still renders the chat template):

```bash
python scripts/judge_gptoss120b.py --systems rebuttal_all --posts all --limit 4
```

Full run (per-system batches; each system's raw output is flushed to
`raw_outputs.jsonl` as it finishes, so a crash keeps everything done; re-run
the SAME command to resume — completed items are skipped):

```bash
python scripts/judge_gptoss120b.py --systems rebuttal_all --posts all --seed 0
```

Long: ~30x the 120-prompt run (~2-3 h on 2x A40). Scp the folder back; the
J4 analyses (system means, rank correlations vs CS/CT/EA/fidelity, Table 13
equivalent with the judge as rater, sanity rows) run locally.

