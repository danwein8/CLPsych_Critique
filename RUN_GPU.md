# RUN_GPU.md — the audit GPU run on the cluster (GPUs 4 and 5 only)

One entry point: `scripts/run_all_gpu.sh` (driven by `scripts/gpu_run_helpers.py`).
Jobs: **A** scoring check · **B** generation check · **C** 8 missing conditions ·
**D** 20b judge (160 annotation summaries) · **E** 120b judge, seeds 1/2 (+seed 0
reused from the J4 all-systems run) · **F** EA against gold evidence spans.

Everything the run produces lands in `outputs/gpu_run_<timestamp>/` (smoke:
`outputs/gpu_smoke_<timestamp>/`). Existing outputs are never touched; a
re-invocation resumes without repeating finished jobs.

Cluster paths used (all inside `/users/arozovskaya/dweiner`):

| Path | What |
|---|---|
| `/users/arozovskaya/dweiner/CLPsych_Critique` | the repo (run everything from here) |
| `/users/arozovskaya/dweiner/bin/ollama` | your ollama install (same version as the laptop) |
| `/users/arozovskaya/dweiner/ollama_models` | OUR ollama model store (created by the run; the shared 11434 server is never touched) |
| `/users/arozovskaya/dweiner/hf_cache` | HF cache (NLI model + gpt-oss-120b weights; offline) |
| `/users/arozovskaya/dweiner/data/train-clpsych2025-v2` | train data (job B/C generation) |
| `/users/arozovskaya/dweiner/models/gpt-oss-120b` | local weights for the 120b judge |

Ports: 11435 (job B), 11436 (job C), 11437 (job D), 11439 (model setup) —
all ours; **11434 is never used**.

## 1. Files to copy to the cluster

The cluster repo is a git clone, but this run's changes are **not committed**,
so copy the modified/new code by scp. Then copy the gitignored data inputs.
`--preflight` verifies every one of the 32 input files byte-for-byte against
`scripts/gpu_run_assets/input_manifest.json` (built from the laptop copies), so
a missing/stale copy cannot pass silently.

### 1a. New + modified code (from the repo root, `<laptop>` = this machine)

```powershell
scp scripts/run_all_gpu.sh scripts/gpu_run_helpers.py `
    scripts/judge_gptoss120b.py `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/scripts/
scp scripts/gpu_run_assets/modelfile_qwen2.5-14b-instruct `
    scripts/gpu_run_assets/modelfile_gpt-oss-20b `
    scripts/gpu_run_assets/models_manifest.json `
    scripts/gpu_run_assets/input_manifest.json `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/scripts/gpu_run_assets/
scp pipelines/run_missing_sweep_conditions.py pipelines/abcd_fidelity.py `
    pipelines/score_missing_conditions.sh `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/pipelines/
scp scripts/rebuttal/t10_rebuild_newprompt.py `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/scripts/rebuttal/
```

The two Modelfiles are exported from the **laptop's** ollama — **reference
only** (the gpt-oss one is cp437-mojibake; it is no longer compared). Models
are verified by **exact manifest-digest comparison**: the config and every
layer digest in the cluster store's manifest (ollama 0.40 reads
`manifests-v2/` first, then `manifests/` — the verification does the same)
must equal the laptop's digests recorded in
`scripts/gpu_run_assets/models_manifest.json`, plus the quantization check.
The run **never pulls or creates a model**: `OLLAMA_MODELS` must already
contain the laptop's blobs (copy them per §5 if the store is empty; any
digest mismatch is a hard FAIL). Expected: `qwen2.5-14b-instruct` weights
layer `sha256:2e9883b6fbab…`, Q4_K_M; `gpt-oss:20b` weights layer
`sha256:e7b273f96360…`, MXFP4; ollama version laptop `0.40.26`.

Every ollama server this run starts is **CUDA-only**: `OLLAMA_VULKAN=0`
(0.40.26 boolean env, verified against the binary — Vulkan ignored
CUDA_VISIBLE_DEVICES and saw all 8 GPUs), `OLLAMA_NOPRUNE=1` (never prune
the hand-copied store), `OLLAMA_DEBUG=1` (so the `library=CUDA` device line
is logged). If the server log shows no `library=CUDA` device within 90 s of
startup (first start can hit the GPU-discovery watchdog timeout), the server
is restarted, up to 3 tries, then the job fails — the run never proceeds on
CPU or Vulkan. Before B, C and D generate anything, `confirm_gpu` loads the
model once and proves via nvidia-smi that a process of OUR server holds the
model's memory on exactly the assigned physical GPU (4 for B/C, 5 for D).

### 1b. Gitignored data inputs (skip any that already exist on the cluster —
preflight hashes will tell you if a copy is stale)

```powershell
scp post_data.csv annotation/post_ids.csv annotation/KEY_do_not_share.csv `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/
scp clpsych2025/evaluation/data/dev.json `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/clpsych2025/evaluation/data/
scp clpsych2025/evaluation/results/results_dev_2026-08-24_10-01-06.csv `
    clpsych2025/evaluation/results/results_dev_2026-08-25_15-13-31.csv `
    clpsych2025/evaluation/results/results_dev_2026-08-26_21-47-06.csv `
    clpsych2025/evaluation/results/results_dev_2026-09-17_23-51-55.csv `
    clpsych2025/evaluation/results/results_dev_2026-10-11_17-44-29.csv `
    clpsych2025/evaluation/results/results_dev_2026-10-11_18-48-39.csv `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/clpsych2025/evaluation/results/
scp eval_systems/gold_structural_newprompt.json eval_systems/BASELINE.json `
    eval_systems/BLUE.json eval_systems/eaionflux.json `
    eval_systems/baseline_goldsummary.json eval_systems/baseline_constant.json `
    eval_systems/constant-timeline.json eval_systems/constant-u1.json `
    eval_systems/constant-u2.json eval_systems/constant-u3.json `
    eval_systems/constant-v1.json eval_systems/constant-v2.json `
    eval_systems/constant-v3.json eval_systems/baseline_empty.json `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/eval_systems/
scp outputs/BLUE/post_data_task_b_blue_baseline.csv `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/outputs/BLUE/
scp outputs/sweep_rerun/task_a3_predictions_20260824-000216.json `
    outputs/sweep_rerun/official_metrics_all6.csv `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/outputs/sweep_rerun/
scp outputs/rebuttal/f5/evidence_submission.json `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/outputs/rebuttal/f5/
scp outputs/j4_allsys/raw_outputs.jsonl outputs/j4_allsys/settings.json `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/outputs/j4_allsys/
scp outputs/abcd_fidelity_full_20261029-143512/abcd_fidelity_per_summary.csv `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/outputs/abcd_fidelity_full_20261029-143512/
scp outputs/abcd_fidelity_wilcoxon/abcd_fidelity_per_summary.csv `
    <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/outputs/abcd_fidelity_wilcoxon/
```

(Do **not** copy `annotation/sheets/` or the training key: the judges only
need the KEY's source files, never the sheets.)

## 2. Running it (in order)

### 2.1 tmux + environment

```bash
ssh <cluster>
tmux new -s gpu_run
GPU=4,5 source ~/dweiner/cluster_env.sh     # prints: env ready: GPU(s) 4,5 ...
cd /users/arozovskaya/dweiner/CLPsych_Critique
```

The orchestrator re-sources `cluster_env.sh` with the right `GPU` value once
per job (4 for A/B/C/F, 5 for D, `4,5` for E) and forces
`CUDA_VISIBLE_DEVICES` accordingly. Only GPUs 4 and 5 are ever used.

### 2.2 Preflight (no GPU)

```bash
bash scripts/run_all_gpu.sh --preflight
```

Checks: all 32 input files present + hash-exact · 199 dev posts / 40 annotation
posts / 4 systems × 40 summaries · **every third-party package jobs A–F import
(12 of them, incl. the official scorer's torch/transformers/bert_score and
vllm — all reported together; llama_cpp is deliberately NOT required)** ·
ollama binary + version · model store
writable · ports free · GPUs 4/5 present · ≥50 GB disk · gpt-oss-120b weights +
NLI model **and mpnet embedding model** in HF_HOME (offline) · nltk punkt ·
cluster_env.sh.
**Every check must PASS** (a version-difference warning is reported, not fatal).

### 2.3 Smoke run (2 items per job, own directory)

```bash
bash scripts/run_all_gpu.sh --smoke
```

~35–45 min (dominated by the one 120b model load and job A's official-scorer
run; no model is ever
downloaded — the store must already contain the laptop blobs, §1a/§5). Writes
`outputs/gpu_smoke_<ts>/`; never touches `outputs/gpu_run_current` and never
creates markers the full run could read. Smoke specifics: A = **official CS
scorer on the FULL gold_structural_newprompt file (compared with 0.8706 ±
0.001) + fidelity on 2 posts**; B = generate gold/structural
for 2 posts (no scoring); C = `random_semantic` for 2 posts (no scoring);
D = 2 judgments; E = seed 1 with 2 items + the seed-0 assembly; F = gold-summary
evidence copy scored in full. The run ends with exactly one line:
`SMOKE PASS`, or `SMOKE FAIL: <each failed or skipped job with its reason>`.

### 2.4 Full run

```bash
bash scripts/run_all_gpu.sh
```

Order: model setup → A (stops everything if CS/F1 are off) → B (skips C if CS
is not within 0.005 of 0.8706) → **C (GPU 4) and D (GPU 5) in parallel** →
F (GPU 4) → E (both GPUs, after all our ollama servers are stopped) →
`SUMMARY.md`. Expected total ≈ 4–5 h. A digest failure for qwen2.5-14b skips
B and C; for gpt-oss:20b skips D; everything else continues.

Useful variants:

```bash
bash scripts/run_all_gpu.sh --only A          # one job (or a comma list: --only C,D)
bash scripts/run_all_gpu.sh                   # re-run after an interruption: resumes
```

Resume rules: per-job `.done` markers are written **only after the expected
count verifies** (8 × 199 non-empty summaries for C, 160 ratings per judge
seed, 199 per scorer team). Job C additionally re-generates only the
conditions that lack a complete 199-post file. The 120b judge resumes from
`raw_outputs.jsonl` per seed. Smoke markers (`.smoke_done`) are invisible to
the full run.

### 2.5 Checking progress

```bash
tail -f outputs/gpu_run_*/logs/run_all.log         # master status line stream
tail -f outputs/gpu_run_*/logs/jobC.log            # one log per job (jobA…jobF)
ls outputs/gpu_run_*/logs/*.done                   # finished jobs
nvidia-smi                                         # GPU 4/5 usage (ours only)
cat outputs/gpu_run_*/SUMMARY.md                   # written at the end and on exit
```

### 2.6 Stopping safely

`Ctrl-C` in the tmux pane (or `tmux kill-session`) is safe: the trap stops
only the ollama servers this script started (by saved PID, after checking the
process command line), removes any staged `gpr*_*` files from
`submissions_dev/`, verifies that folder is back to its original file list,
and writes `SUMMARY.md` from whatever finished. If a SIGKILL ever leaked a
server, stop it manually **only after verifying it is yours**:

```bash
cat outputs/gpu_run_*/pids/ollama_*.pid           # PIDs this script saved
ps -p <pid> -o pid,cmd                             # must show 'ollama serve'
kill <pid>
```

Never kill anything on port 11434 (the shared server) or any process you did
not start.

## 3. Copying results back

```bash
# on the laptop (from the repo root)
scp -r <cluster>:/users/arozovskaya/dweiner/CLPsych_Critique/outputs/gpu_run_<ts> outputs/
```

The run dir contains everything: per-job logs, `jobA/B/F_result.json`,
`sweep_check/` + `jobB/` (generation check), `sweep_missing/` +
`scoring_c/` (submissions, `results_missing.csv`, fidelity, `t10_rebuild/`),
`judge20b/`, `llm_judge_gptoss120b_seed{0,1,2}/`,
`jobF/ea_results.csv`, and `SUMMARY.md`. Analyses that stay local
(`judge_agreement.py`, J3-style seed comparisons, f2/t1 table rebuilds) read
these folders unchanged.

## 4. What a good result looks like

| Step | Good result |
|---|---|
| preflight | all `[PASS]`; ollama versions equal (else a WARN line — digests are the hard check); all 12 packages importable |
| setup | both models: manifest-digest PASS (config + every layer, exact; `manifests-v2` read first, then `manifests`) + quantization PASS + `runs on the GPU`; report written to `ollama_setup_report.json` (verify-only — never pulls or creates; any mismatch is a hard FAIL telling you to copy the laptop blobs) |
| A | status **ok** (full) / **smoke-ok** (smoke): CS = 0.8706 ± 0.001 on the full 199-post file in BOTH modes; Fidelity F1 = 0.514 ± 0.001 over 199 posts (full; 2 posts in smoke without an F1 comparison). If F1 is off by <0.005 the run STOPS and prints both numbers for your decision; anything worse stops everything |
| B | CS within 0.005 of 0.8706 (status ok); `ollama ps` shows GPU; `confirm_gpu` proves the model on physical GPU 4; generation time recorded. If CS is off → `cs-off-skip-C` and the log says so clearly |
| C | `verify_conditions`: 8 × `[PASS] … 199 entries, 199 one-shot summaries`; scorer output has 8 teams × 199; t10 rebuild prints the 6×3 grid and asserts 18 cells |
| D | `verify_judge_csv`: 160 ratings (4 × 40); `confirm_gpu` proves gpt-oss:20b on physical GPU 5; all-NaN (parse-failure) rows ≈ 0 per system (cut-off outputs are not recorded by `llm_judge.py`; parse failures are) |
| E | hashcheck: **160/160 match, 160 reusable from J4, 0 to generate** (the local verification already produced exactly this); seeds 1/2 = 160 ratings each with few unparsed/truncated; settings check PASS (identical to J4 except seed + tensor parallel size, both recorded in `SUMMARY.md`) |
| F | 11 systems scored; CS/CT `match` everywhere (tolerance 1e-4; any `CHANGED` is reported, never silently); EA(evidence) values appear for all systems except Empty (NA by construction — empty summaries have no evidence-variant rows); `jobF/ea_results.csv` written |
| SUMMARY.md | status + runtime per job, CS/F1 per condition, judge parse failures/truncations per system and seed, EA values — aggregate numbers only |

## 5. Troubleshooting

- **Digest mismatch or model missing from the store**: the run never pulls or
  creates models — copy the blobs from the laptop. On the laptop (PowerShell;
  `C:\Users\owner\.ollama\models` IS the store root, same `blobs\` +
  `manifests\` layout as the cluster's OLLAMA_MODELS):

  ```powershell
  cd C:\Users\owner\.ollama\models
  # list the blobs belonging to the two manifests (config + layers)
  $blobs = @()
  foreach ($m in @("manifests\registry.ollama.ai\library\qwen2.5-14b-instruct\latest",
                   "manifests\registry.ollama.ai\library\gpt-oss\20b")) {
    $man = Get-Content $m | ConvertFrom-Json
    $blobs += $man.config.digest          # config blob
    $blobs += @($man.layers.digest)       # @() keeps a single layer an array
  }
  $blobs   # 8 digests, e.g. sha256:2e9883b6fbab… (qwen layers), sha256:e7b273f96360… (gpt-oss)
  ```

  The blob files already exist under `blobs\`, already named `sha256-<hex>`
  (the hex is the digest after `sha256:`) — no renaming needed. Stage just
  these 8 blobs + the two manifests, tar, scp, untar:

  ```powershell
  $stage = "$env:TEMP\ollama_stage"
  Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
  New-Item -ItemType Directory -Path "$stage\blobs",
      "$stage\manifests\registry.ollama.ai\library\qwen2.5-14b-instruct",
      "$stage\manifests\registry.ollama.ai\library\gpt-oss" | Out-Null
  foreach ($b in $blobs) {
      Copy-Item ("blobs\sha256-" + ($b -replace 'sha256:', '')) "$stage\blobs\"
  }
  Copy-Item "manifests\registry.ollama.ai\library\qwen2.5-14b-instruct\latest" `
      "$stage\manifests\registry.ollama.ai\library\qwen2.5-14b-instruct\"
  Copy-Item "manifests\registry.ollama.ai\library\gpt-oss\20b" `
      "$stage\manifests\registry.ollama.ai\library\gpt-oss\"
  # plain tar, no -z: quantized weights are incompressible, gzip only adds time
  tar -C $stage -cf ollama_blobs.tar blobs manifests
  # scp ollama_blobs.tar <cluster>:/tmp/, then on the cluster:
  #   mkdir -p /users/arozovskaya/dweiner/ollama_models
  #   tar -C /users/arozovskaya/dweiner/ollama_models -xf /tmp/ollama_blobs.tar
  ```

  Then re-run `bash scripts/run_all_gpu.sh` — setup re-verifies, and any skip
  file left by an earlier failure clears automatically once the model passes.

- **Wrong registry model in the store** (the 2026-12-26 incident: a
  registry-pulled `gpt-oss:20b` had weights `8ecb5d4ad617…` instead of the
  laptop's `e7b273f96360…`, yet the old template-text check PASSED): template
  text cannot authenticate weights — a rebuilt registry model carries the
  same harmony template, and a model (re)created from our exported Modelfile
  matches it textually by construction, mojibake included. The
  manifest-digest comparison now in force catches any such swap: the config
  and every layer digest must equal the laptop's exactly. Fix: empty the
  store entry and copy the laptop blobs (snippet above).

- **No `library=CUDA` in the server log, or the GPU-discovery watchdog timed
  out on the first start**: the server is restarted automatically (up to 3
  tries), then the job fails — the run never generates on CPU or Vulkan. If
  it persists, check `nvidia-smi` and that no Vulkan backend is visible (the
  cluster's `lib/ollama/vulkan` was moved away for this reason; every server
  we start also gets `OLLAMA_VULKAN=0`).
- **Model on the wrong GPU**: `confirm_gpu` (before B/C/D generate) proves
  via nvidia-smi that a process of our own server holds the model's memory on
  exactly the assigned physical GPU, and fails the job otherwise (skip file
  for B/C/D as with a digest failure).

- **nltk punkt missing** (run.py fails at import): `python -c "import nltk; nltk.download('punkt_tab')"`
  (downloads to NLTK_DATA; internet is reachable).
- **ollama version differs** from 0.40.26: reported by preflight/setup as a
  WARN; the manifest-digest comparison is the authoritative check.
- **Setup partially failed** (e.g. only gpt-oss digest wrong): the run skips
  only the affected jobs (B+C for qwen, D for gpt-oss) and writes
  `logs/skip_*.model`; setup is retried on the next invocation — once the
  fixed model passes verification (setup rerun, or the job's own re-verify),
  the skip file is removed automatically.
- **A crashed run left `gpr*_*` files in `submissions_dev/`**: refuse-to-start
  is automatic; clean with
  `python scripts/gpu_run_helpers.py clean_submissions --prefixes gprA_,gprB_,gprC_,gprF_`.
