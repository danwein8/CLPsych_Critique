#!/usr/bin/env python
"""
LLM-as-a-judge rerun with gpt-oss-120b on the GPU cluster (vLLM 0.32, 2x A40,
tensor parallel). Adapts the gpt-oss:20b Ollama judge (pipelines/llm_judge.py):
same rubric (RUBRIC imported from pipelines/llm_judge.py: q1-q3 verbatim from
prompt_judges.txt + q3a-q3d), same 30 posts x 4 systems (120 judgments), same
parser, same output format, so eval/judge_agreement.py runs unchanged.

Mirrors the 20b run's generation settings except model and reasoning effort:
  20b (Ollama, recorded from pipelines/llm_judge.py): temperature 0.1,
    num_predict 3000, think=True (gpt-oss default effort = medium), single
    user message (no system message), num_ctx not set in code.
  120b (vLLM): temperature 0.1, max_tokens 3000, reasoning effort "medium"
    (default; the gpt-oss default when think is on) passed via
    chat_template_kwargs={"reasoning_effort": ...} — the gpt-oss harmony chat
    template renders "Reasoning: medium" into the system channel.

gpt-oss always emits a reasoning channel, so outputs are passed through
extract_final() to isolate the final-channel answer before parsing.

Environment (CUDA_VISIBLE_DEVICES etc.) is set by ~/dweiner/cluster_env.sh;
this script never sets or overrides any of those variables.
"""

import argparse
import json
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from pipelines.llm_judge import (  # noqa: E402
    JUDGE_COLS, _coerce, build_prompt, load_post_data, load_summaries,
)

DEFAULT_MODEL_PATH = "/users/arozovskaya/dweiner/models/gpt-oss-120b"

DEFAULT_SYSTEMS = [
    ("EAIonFlux", "outputs/eaion_flux/aeion-flux_task-b-k5.json"),
    ("BLUE", "outputs/BLUE/post_data_task_b_blue_baseline.csv"),
    ("Official_baseline", "outputs/Baseline/post_data_task_b_official_baseline.csv"),
    ("Ours", "clpsych2025/evaluation/official_run/random_structural.json"),
]

# J4 (rebuttal): all systems judged over all 199 gold posts. Ours rows use the
# NEW-prompt files (the paper's Table 3/11 Rand/St + Gold/St rows); ST-top2 is
# judged in BOTH sizes; "Gold (summary)" is added as the reference sanity row
# (the judge should rate it highest) alongside "Ours Gold (ZS)".
REBUTTAL_SYSTEMS = [
    ("ST-Baseline", "eval_systems/BASELINE.json"),
    ("ST-top1 (BLUE)", "eval_systems/BLUE.json"),
    ("ST-top2 (70B)", "eval_systems/eaionflux.json"),
    ("ST-top2 (8B)", "outputs/eaion_flux/aeion-flux_task-b-k5.json"),
    ("ST-top3 (Aquarius)", "eval_systems/aquarius.json"),
    ("ST-top4 (BULUSI)", "eval_systems/bulusi.json"),
    ("ST-top5 (ISM)", "eval_systems/ism.json"),
    ("ST-top6 (uOttawa)", "eval_systems/uottawa_s2.json"),
    ("Ours Rand/St", "eval_systems/random_structural_newprompt.json"),
    ("Ours Gold/St", "eval_systems/gold_structural_newprompt.json"),
    ("Ours Gold/Rd", "eval_systems/gold_rand-retr.json"),
    ("Ours Gold (ZS)", "eval_systems/gold_zeroshot.json"),
    ("Gold (summary)", "eval_systems/baseline_goldsummary.json"),
    ("Constant-B", "eval_systems/baseline_constant.json"),
    ("Constant-C", "eval_systems/constant-timeline.json"),
    ("Constant-U1", "eval_systems/constant-u1.json"),
    ("Constant-U2", "eval_systems/constant-u2.json"),
    ("Constant-U3", "eval_systems/constant-u3.json"),
]

# GPU-run job D/E: the 160 summaries of the second annotation round — the
# exact files the annotator sheets were built from (annotation/KEY_do_not_share.csv
# / scripts/build_annotation_sheets.py SYSTEM_FILES), over the 40 posts in
# annotation/post_ids.csv. Labels are the KEY's system names (result files
# only; never written into annotation/sheets/).
ANNOTATION_SYSTEMS = [
    ("EAIonFlux 70B", "eval_systems/eaionflux.json"),
    ("ST-Baseline", "eval_systems/BASELINE.json"),
    ("Ours Gold/St (new prompt)", "eval_systems/gold_structural_newprompt.json"),
    ("ST-top1 / BLUE", "outputs/BLUE/post_data_task_b_blue_baseline.csv"),
]

# J4 system labels that correspond to the annotation systems (same source
# files; used by the seed-0 assembly to relabel reused raw outputs).
J4_TO_ANNOTATION = {
    "ST-Baseline": "ST-Baseline",
    "ST-top1 (BLUE)": "ST-top1 / BLUE",
    "ST-top2 (70B)": "EAIonFlux 70B",
    "Ours Gold/St": "Ours Gold/St (new prompt)",
}

SYSTEM_SETS = {"human_eval": DEFAULT_SYSTEMS, "rebuttal_all": REBUTTAL_SYSTEMS,
               "annotation": ANNOTATION_SYSTEMS}

ANNOTATION_POST_IDS_FILE = "annotation/post_ids.csv"

POST_DATA = "post_data.csv"
GOLD_FILE = "clpsych2025/evaluation/data/dev.json"

# The 30 human-eval posts (verified identical to rHuman_evals/N_*.csv post sets).
HUMAN_EVAL_POSTS = [
    "015a2bb5f3", "01af6cc6c1", "0d055b16a4", "0f7323017f", "1341b5f8be",
    "2104cda7af", "220c16e374", "28641e5b6d", "2f6ddc5cfe", "308b0c2c6c",
    "389430815c", "422dd6f5c4", "4ab055ccc3", "5c569f182c", "6326af4746",
    "6643b41c74", "66a6a9729d", "66d80f566d", "7f22000b69", "8b14686679",
    "8b57ae0c28", "8ba0d97bdf", "98645fd640", "a7f3e65bd7", "bf8667a104",
    "cb48f7e5e5", "d3c1d4225e", "e61bec2fa8", "e634f6b440", "f1ea3c60f3",
]

ENV_VARS = [
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "NCCL_P2P_DISABLE",
    "VLLM_USE_FLASHINFER_SAMPLER", "HF_HOME", "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE", "NLTK_DATA",
]

# Recorded from pipelines/llm_judge.py (the actual 20b run settings).
GPTOSS20B_SETTINGS = {
    "backend": "ollama",
    "model": "gpt-oss:20b",
    "temperature": 0.1,
    "num_predict": 3000,
    "num_ctx": "not set in code (Ollama model default)",
    "think": True,
    "reasoning_effort": "medium (gpt-oss default effort; Ollama think=True)",
    "message_structure": "single user message (rubric + context); no system message",
    "parser": "json.loads on full content; fallback to last {...} block; one retry",
}

N_GPUS_NEEDED_MEM_GB = 42


# ── Final-channel extraction ────────────────────────────────────────────────

FINAL_MARKER = "<|channel|>final<|message|>"
LEGACY_FINAL_MARKER = "assistantfinal"
END_MARKERS = ("<|end|>", "<|return|>")


def extract_final(text):
    """Return only the final-channel answer from a gpt-oss (harmony) output.

    Handles both forms:
      - vLLM already stripped the analysis channel: text IS the final answer.
      - raw harmony channel markers present: take everything after the LAST
        final marker ("<|channel|>final<|message|>" or its decoded legacy
        form "assistantfinal"), cut at the first end-of-turn marker.
    Returns "" for empty input or an analysis-only (truncated) output.
    """
    if not text:
        return ""
    for marker in (FINAL_MARKER, LEGACY_FINAL_MARKER):
        idx = text.rfind(marker)
        if idx != -1:
            tail = text[idx + len(marker):]
            for stop in END_MARKERS:
                cut = tail.find(stop)
                if cut != -1:
                    tail = tail[:cut]
            return tail.strip()
    # No final marker. If analysis-channel markers are present the run was
    # truncated inside the reasoning channel -> there is no final answer.
    if "<|channel|>analysis<|message|>" in text or "assistantanalysis" in text:
        return ""
    # vLLM already stripped the analysis channel: text is the final answer.
    return text.strip()


def parse_judgment(final_text):
    """Same parser as pipelines/llm_judge.judge_one: json.loads on the final
    text, fallback to the last {...} block; returns _coerce dict or None."""
    content = (final_text or "").strip()
    if not content:
        return None
    if "```" in content:
        content = (content.split("```")[-2]
                   if content.count("```") >= 2 else content)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        start = content.rfind("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(content[start:end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, dict):
        return None
    return _coerce(parsed)


# ── Prompt building ────────────────────────────────────────────────────────

def load_gold_post_ids(gold_file):
    """The 199 evaluated post ids, mirroring the official scorer's schema:
    gold[timeline]["timeline_level"]["post_ids"] with non-empty
    ["post_level"][post_id]["summary_sents"] (same logic as
    eval/task31_eval.py:load_gold_post_summaries)."""
    with open(gold_file, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    ids = set()
    for timeline_id in sorted(gold_data.keys()):
        datum = gold_data[timeline_id]
        for post_id in datum["timeline_level"]["post_ids"]:
            if datum["post_level"][post_id].get("summary_sents", []):
                ids.add(str(post_id))
    return ids


def load_annotation_post_ids():
    """The 40 annotation-round post ids from annotation/post_ids.csv."""
    import pandas as pd
    df = pd.read_csv(os.path.join(REPO_ROOT, ANNOTATION_POST_IDS_FILE),
                     dtype={"post_id": str})
    ids = list(df["post_id"].astype(str))
    assert len(ids) == 40 and len(set(ids)) == 40, \
        f"expected 40 unique annotation posts, got {len(ids)}"
    return set(ids), 40


def resolve_post_set(posts_mode):
    if posts_mode == "human_eval":
        return set(HUMAN_EVAL_POSTS), 30
    if posts_mode == "annotation":
        return load_annotation_post_ids()
    return load_gold_post_ids(os.path.join(REPO_ROOT, GOLD_FILE)), 199


def build_work(posts, systems, post_ids, expected_per_system, limit):
    """Return list of work dicts {system, post_id, prompt}, grouped by system
    (each system's posts contiguous), restricted to post_ids."""
    work = []
    for label, path in systems:
        rows = load_summaries(os.path.join(REPO_ROOT, path), label)
        kept = [r for r in rows if r["post_id"] in post_ids
                and r["post_id"] in posts]
        if len(kept) != expected_per_system:
            missing = sorted(post_ids - {r["post_id"] for r in kept})[:5]
            raise SystemExit(
                f"{label}: expected {expected_per_system} summaries in the post "
                f"set, got {len(kept)} (missing e.g.: {missing}...)")
        for r in kept:
            info = posts[r["post_id"]]
            work.append({
                "system": label, "post_id": r["post_id"],
                "prompt": build_prompt(info["post"], info["gold"],
                                       info["evidence"], r["summary"]),
            })
    if limit:
        work = work[:limit]
    return work


# ── Backends ────────────────────────────────────────────────────────────────

def generate_mock_chunk(work, base_index=0):
    """Deterministic fake outputs shaped like raw gpt-oss output (channel
    markers included) so the whole pipeline runs without vLLM. Scores vary
    with the item index so downstream correlation scripts see variation
    (numbers are meaningless)."""
    outs = []
    for i in range(len(work)):
        payload = json.dumps({
            "q1_overall_quality": 2 + (base_index + i) % 4,
            "q2_no_contradiction": 2 + (base_index + i) % 4,
            "q3_coverage": 2 + (base_index + i + 1) % 4,
            "q3a_dominant_self_state": (base_index + i) % 3,
            "q3b_element_recall": f"{1 + (base_index + i) % 3}/{4 + (base_index + i) % 2}",
            "q3c_unsupported_elements": (base_index + i) % 3,
            "q3d_polarity_correctness": f"{1 + (base_index + i) % 2}/2",
        })
        raw = (f"analysis: mock reasoning {base_index + i}<|end|><|start|>assistant"
               f"<|channel|>final<|message|>{payload}")
        outs.append({"text": raw, "finish_reason": "stop"})
    return outs


def make_vllm_backend(args):
    """Load vLLM once; return run(chunk) generating a system's prompts."""
    from vllm import LLM, SamplingParams  # lazy import
    print(f"[judge-120b] loading model: {args.model_path} (tp={args.tp}, "
          f"max_model_len={args.max_model_len}, seed={args.seed})")
    llm = LLM(model=args.model_path,
              tensor_parallel_size=args.tp,
              max_model_len=args.max_model_len,
              gpu_memory_utilization=0.9,
              disable_custom_all_reduce=True,
              seed=args.seed)
    sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)

    def run(work):
        messages = [[{"role": "user", "content": w["prompt"]}] for w in work]
        print(f"[judge-120b] generating {len(messages)} prompts "
              f"(max_tokens={args.max_tokens}, temperature={args.temperature}, "
              f"reasoning_effort={args.reasoning_effort}, seed={args.seed})")
        try:
            outputs = llm.chat(messages, sampling_params=sp,
                                chat_template_kwargs={"reasoning_effort":
                                                     args.reasoning_effort})
        except TypeError:
            # Older vLLM without chat_template_kwargs passthrough.
            outputs = llm.chat(messages, sampling_params=sp)
        return [{"text": o.outputs[0].text,
                 "finish_reason": o.outputs[0].finish_reason} for o in outputs]

    return run


def render_first_prompt(args, work):
    """In --limit runs: render the first prompt through the tokenizer's chat
    template with the configured reasoning effort and print it, so
    'Reasoning: <effort>' can be confirmed before spending GPU time."""
    prompt = work[0]["prompt"]
    if args.mock:
        print("[judge-120b] --limit prompt render skipped in --mock (no tokenizer).")
        return
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_path)
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, tokenize=False,
            reasoning_effort=args.reasoning_effort)
        print("[judge-120b] ---- first prompt rendered through chat template ----")
        print(rendered[:800])
        print("[judge-120b] ---- end rendered prompt (first 800 chars) ----")
        marker = f"Reasoning: {args.reasoning_effort}"
        if marker in rendered:
            print(f"[judge-120b] '{marker}' PRESENT in rendered template.")
        else:
            print(f"[judge-120b] WARNING: '{marker}' NOT found in rendered "
                  "template — chat_template_kwargs may not be honored; check the "
                  "vLLM gpt-oss path.")
    except Exception as e:
        print(f"[judge-120b] prompt render skipped: {e}")


# ── Preflight (--check) ─────────────────────────────────────────────────────

def visible_gpu_count():
    """Count visible GPUs: CUDA_VISIBLE_DEVICES entries if set, else all."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return len([c for c in cvd.split(",") if c.strip() != ""])
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                             text=True, timeout=60).stdout
        return len([ln for ln in out.splitlines() if "GPU" in ln])
    except Exception:
        return 0


def run_check(args):
    ok = True

    def check(name, passed, detail=""):
        nonlocal ok
        status = "PASS" if passed else "FAIL"
        if not passed:
            ok = False
        print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))

    # 1. Model dir + config.json + safetensors
    check("model dir exists", os.path.isdir(args.model_path), args.model_path)
    check("config.json present",
          os.path.isfile(os.path.join(args.model_path, "config.json")))
    safetensors = (os.path.isdir(args.model_path) and
                   any(f.endswith(".safetensors")
                       for f in os.listdir(args.model_path)))
    check("safetensors weights present", safetensors)

    # 2. Input files + expected counts
    posts = None
    try:
        posts = load_post_data(os.path.join(REPO_ROOT, POST_DATA))
        check(f"{POST_DATA} loads", len(posts) > 0, f"{len(posts)} posts")
    except Exception as e:
        check(f"{POST_DATA} loads", False, str(e))

    if args.posts == "human_eval":
        post_ids, expected = set(HUMAN_EVAL_POSTS), 30
    elif args.posts == "annotation":
        post_ids, expected = load_annotation_post_ids()
        check(f"{ANNOTATION_POST_IDS_FILE}: 40 posts", len(post_ids) == 40,
              f"{len(post_ids)}")
    else:
        try:
            post_ids = load_gold_post_ids(os.path.join(REPO_ROOT, GOLD_FILE))
            expected = 199
            check(f"{GOLD_FILE}: 199 evaluated posts", len(post_ids) == 199,
                  f"{len(post_ids)}")
        except Exception as e:
            check(f"{GOLD_FILE} loads", False, str(e))
            post_ids, expected = set(), 199
    missing_gold = [p for p in sorted(post_ids)[:10] if posts is None or p not in posts]
    check(f"all {expected} posts in the post set have gold summary + evidence in {POST_DATA}",
          not missing_gold,
          f"missing (first 10): {missing_gold}" if missing_gold else f"{len(post_ids)}/{expected}")

    systems = SYSTEM_SETS[args.systems]
    n_expected_total = expected * len(systems)
    total = 0
    for label, path in systems:
        full = os.path.join(REPO_ROOT, path)
        if not os.path.isfile(full):
            check(f"{label} file exists", False, full)
            continue
        try:
            rows = load_summaries(full, label)
            kept = [r for r in rows if r["post_id"] in post_ids
                    and r["post_id"] in posts] if posts else []
            check(f"{label}: {expected} summaries in the post set",
                  len(kept) == expected, f"{len(kept)}/{expected}")
            total += len(kept)
        except Exception as e:
            check(f"{label} loads", False, str(e))
    check(f"{n_expected_total} summaries total ({expected} posts x {len(systems)} systems)",
          total == n_expected_total, f"{total}/{n_expected_total}")

    # 3. Environment variables
    for var in ENV_VARS:
        check(f"env {var} is set", bool(os.environ.get(var)),
              os.environ.get(var, "<unset>"))
    check("HF_HUB_OFFLINE=1", os.environ.get("HF_HUB_OFFLINE") == "1")

    # 4. GPUs
    tp = args.tp or visible_gpu_count() or 1
    check("at least one visible GPU", visible_gpu_count() > 0,
          f"visible GPUs: {visible_gpu_count()}")
    check(f"visible GPUs >= tp ({tp})", visible_gpu_count() >= tp)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=60).stdout.strip()
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        allowed = ([c.strip() for c in cvd.split(",") if c.strip() != ""]
                   if cvd else None)
        for line in out.splitlines():
            idx, total, used = [p.strip() for p in line.split(",")]
            if allowed is not None and idx not in allowed:
                continue
            free_mb = float(total) - float(used)
            check(f"GPU {idx} free memory >= {N_GPUS_NEEDED_MEM_GB} GB",
                  free_mb >= N_GPUS_NEEDED_MEM_GB * 1024,
                  f"{free_mb / 1024:.1f} GB free")
    except Exception as e:
        check("nvidia-smi GPU memory query", False, str(e))

    print(f"\n--check result: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# ── Main ────────────────────────────────────────────────────────────────────

def default_tp():
    return visible_gpu_count() or 1


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=REPO_ROOT).stdout.strip()
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser(
        description="LLM-as-a-judge rerun with gpt-oss-120b via vLLM "
                    "(mirrors the gpt-oss:20b Ollama run).")
    p.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--tp", type=int, default=None,
                   help="tensor parallel size (default: number of visible GPUs)")
    p.add_argument("--out_dir", default=None,
                   help="default outputs/llm_judge_gptoss120b_<timestamp>/")
    p.add_argument("--max_model_len", type=int, default=16384)
    p.add_argument("--max_tokens", type=int, default=3000,
                   help="matches the 20b run's Ollama num_predict=3000")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--reasoning_effort", choices=["low", "medium", "high"],
                   default="medium",
                   help="gpt-oss reasoning effort (default medium = gpt-oss "
                        "default effort, matching the 20b Ollama think=True run)")
    p.add_argument("--seed", type=int, default=0,
                   help="vLLM engine seed, logged in settings.json (J3: pass "
                        "1 and 2 for the repeat-seed runs; temperature 0.1 "
                        "still samples, so different seeds give different draws)")
    p.add_argument("--systems", choices=sorted(SYSTEM_SETS.keys()),
                   default="human_eval",
                   help="system set: human_eval = the 30-post x 4-system paper "
                        "run (default); rebuttal_all = J4's 18-system set over "
                        "all gold posts; annotation = the 160 annotation-round "
                        "summaries (4 KEY systems x 40 posts)")
    p.add_argument("--posts", choices=["human_eval", "all", "annotation"],
                   default="human_eval",
                   help="post set: the 30 human-eval posts (default), all 199 "
                   "gold posts (dev.json; J4), or the 40 annotation posts "
                   "(annotation/post_ids.csv)")
    p.add_argument("--limit", type=int, default=0,
                   help="run only the first N prompts")
    p.add_argument("--mock", action="store_true",
                   help="fake backend, no vLLM import")
    p.add_argument("--check", action="store_true",
                   help="preflight checks only, no generation")
    args = p.parse_args()
    if args.tp is None:
        args.tp = default_tp()

    if args.check:
        sys.exit(run_check(args))

    if args.out_dir is None:
        args.out_dir = os.path.join(
            "outputs", "llm_judge_gptoss120b_" + time.strftime("%Y%m%d-%H%M%S"))
    full_out = os.path.join(REPO_ROOT, args.out_dir)

    raw_path = os.path.join(full_out, "raw_outputs.jsonl")
    done = set()
    if os.path.exists(full_out) and os.listdir(full_out):
        # J4 checkpointing: an interrupted run resumes from raw_outputs.jsonl.
        if os.path.isfile(raw_path):
            with open(raw_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        done.add((rec["system"], str(rec["post_id"])))
                    except json.JSONDecodeError:
                        continue  # torn last line from a crash; regenerated below
            print(f"[judge-120b] RESUME: {len(done)} items already done")
        else:
            raise SystemExit(f"output dir not empty (and no raw_outputs.jsonl "
                             f"to resume from): {full_out}")
    os.makedirs(full_out, exist_ok=True)

    print(f"[judge-120b] repo root: {REPO_ROOT}")
    posts = load_post_data(os.path.join(REPO_ROOT, POST_DATA))
    print(f"[judge-120b] loaded {len(posts)} posts (text + gold + evidence)")
    post_ids, expected = resolve_post_set(args.posts)
    print(f"[judge-120b] post set: {args.posts} ({len(post_ids)} posts)")
    work = build_work(posts, SYSTEM_SETS[args.systems], post_ids, expected,
                      args.limit)
    print(f"[judge-120b] built {len(work)} prompts "
          f"(systems={args.systems}, posts={args.posts}, "
          f"limit={args.limit or 'all'})")

    if args.limit and not done:
        render_first_prompt(args, work)

    t0 = time.time()
    # group by system so raw output can be flushed after each system (J4
    # checkpointing: a crash keeps everything already generated)
    empties = []
    by_system = {}
    for w in work:
        by_system.setdefault(w["system"], []).append(w)
    todo_total = sum(len([w for w in chunk
                          if (w["system"], w["post_id"]) not in done])
                     for chunk in by_system.values())
    backend = None
    if todo_total == 0 and not args.mock:
        # fully resumed (e.g. the seed-0 assembly reused every item): nothing
        # to generate, skip the vLLM load entirely.
        print("[judge-120b] all items already done — skipping model load")
    elif args.mock:
        _mock_state = {"i": 0}

        def backend(chunk):
            outs = generate_mock_chunk(chunk, base_index=_mock_state["i"])
            _mock_state["i"] += len(chunk)
            return outs
    else:
        backend = make_vllm_backend(args)

    with open(raw_path, "a", encoding="utf-8") as raw_file:
        for si, (system, chunk) in enumerate(by_system.items()):
            todo = [w for w in chunk if (w["system"], w["post_id"]) not in done]
            print(f"[judge-120b] system {si + 1}/{len(by_system)}: {system} — "
                  f"{len(todo)} to generate ({len(chunk) - len(todo)} already done)")
            if not todo:
                continue
            outputs = backend(todo)
            for w, o in zip(todo, outputs):
                final = extract_final(o["text"])
                truncated = (o["finish_reason"] == "length") or not final.strip()
                if truncated:
                    empties.append(f"{w['system']}/{w['post_id']}")
                raw_file.write(json.dumps({
                    "system": w["system"], "post_id": w["post_id"],
                    "finish_reason": o["finish_reason"], "truncated": truncated,
                    "raw_output": o["text"], "final": final,
                }, ensure_ascii=False) + "\n")
            raw_file.flush()
    print(f"[judge-120b] generation finished ({time.time() - t0:.0f}s)")
    if empties:
        print(f"[judge-120b] WARNING {len(empties)} empty/truncated outputs: "
              f"{empties}")

    # Parse ALL raw records (resumed ones included) with the 20b parser.
    import pandas as pd
    rows, parse_fail_rows = [], 0
    with open(raw_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    for rec in records:
        scores = parse_judgment(rec.get("final", ""))
        if scores is None:
            scores = {c: float("nan") for c in JUDGE_COLS}
            parse_fail_rows += 1
        rows.append({"system": rec["system"], "post_id": rec["post_id"], **scores})

    # Parse-failure report per system and per question.
    df = pd.DataFrame(rows, columns=["system", "post_id"] + JUDGE_COLS)
    per_q = df.groupby("system")[JUDGE_COLS].apply(
        lambda g: g.isna().sum())
    print(f"[judge-120b] unparsed items: {parse_fail_rows}/{len(rows)}")
    if parse_fail_rows:
        print("[judge-120b] NaN counts per system / question:\n"
              + per_q.to_string())

    out_csv = os.path.join(full_out, "llm_judge.csv")
    df.to_csv(out_csv, index=False)
    df.to_csv(os.path.join(full_out, "llm_judge_per_summary.csv"), index=False)
    print(f"[judge-120b] wrote {out_csv} (+ llm_judge_per_summary.csv)")

    vllm_version = "mock"
    if not args.mock:
        try:
            from importlib.metadata import version
            vllm_version = version("vllm")
        except Exception:
            vllm_version = "unknown"
    settings = {
        "model": args.model_path,
        "backend": "mock" if args.mock else "vllm",
        "vllm_version": vllm_version,
        "tensor_parallel_size": args.tp,
        "max_model_len": args.max_model_len,
        "temperature": args.temperature,
        "reasoning": {
            "effort": args.reasoning_effort,
            "passed_via": ('llm.chat(..., chat_template_kwargs='
                           '{"reasoning_effort": "%s"}) — vLLM 0.32 gpt-oss '
                           "harmony chat template renders 'Reasoning: %s' into "
                           "the system channel"
                           % (args.reasoning_effort, args.reasoning_effort)),
            "extraction": "extract_final(): text after the last final-channel "
                          "marker; handles raw harmony markers and pre-stripped output",
        },
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "systems_preset": args.systems,
        "systems": [s for s, _ in SYSTEM_SETS[args.systems]],
        "posts_mode": args.posts,
        "n_posts_per_system": expected,
        "n_prompts": len(work),
        "n_raw_records": len(records),
        "resumed_from_existing": len(done),
        "limit": args.limit or None,
        "empty_or_truncated": {"count": len(empties), "ids": empties},
        "parse_failures": {
            "unparsed_rows": parse_fail_rows,
            "per_question_nan_counts": {
                c: int(df[c].isna().sum()) for c in JUDGE_COLS},
        },
        "runtime_seconds": round(time.time() - t0, 1),
        "git_commit": git_commit(),
        "gptoss20b_run_settings": GPTOSS20B_SETTINGS,
    }
    with open(os.path.join(full_out, "settings.json"), "w",
              encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    print(f"[judge-120b] wrote settings.json — DONE in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
