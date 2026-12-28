"""GPU-run helpers for the CLPsych_Critique cluster run (run_all_gpu.sh calls
these as subcommands; they can also be run by hand).

CONFIDENTIALITY: this module handles confidential mental-health data
(post_data.csv, dev.json, submission JSONs with generated summaries, judge
raw outputs). It NEVER prints or logs post text, gold summaries, evidence
spans, generated summaries, or raw judge outputs — only ids, counts, hashes,
file paths, and aggregate scores.

Subcommands:
  preflight                 no-GPU readiness checks (files+hashes+counts,
                            models, disk, ports, GPUs, ollama install)
  ollama_setup              verify the two ollama models in OLLAMA_MODELS
                            by EXACT manifest-digest comparison (config +
                            every layer; manifests-v2 first, then manifests,
                            same order ollama 0.40 reads). NEVER pulls or
                            recreates a model — any mismatch is a hard FAIL
                            (copy blobs from the laptop, RUN_GPU section 5)
  verify_model              re-verify one ollama model (digests/quantization)
  confirm_gpu               load a model once and prove it runs on the
                            ASSIGNED physical GPU (nvidia-smi process check;
                            never CPU, never Vulkan) before B/C/D generate
  job_a                     scoring check: 2025 scorer + fidelity on
                            gold_structural_newprompt (CS 0.8706, F1 0.514)
  job_b_score               convert + score job B's regenerated gold/structural
  verify_conditions         count generated summaries per condition (8 x 199)
  completed_conditions      print condition tags already fully generated (resume)
  verify_judge_csv          count judge ratings + all-NaN rows per system
  job_f                     EA run: evidence-augmented copies + 2025 scorer
  hashcheck_annotation      KEY vs J4 seed-0 hash comparison + seed-0 assembly
  judge_settings_check      assert seed-1/2 settings match J4 (except seed/tp)
  summary                   write SUMMARY.md (aggregate numbers only)
  clean_submissions         emergency removal of staged gpr*_* files
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

ASSETS = os.path.join(REPO_ROOT, "scripts", "gpu_run_assets")

# ── constants (paper values; aggregates only) ────────────────────────────────

GOLD_STRUCTURAL_JSON = "eval_systems/gold_structural_newprompt.json"
JOB_A_EXPECT = {"cs": 0.8706, "f1": 0.514}
JOB_A_TOL = {"cs": 0.001, "f1": 0.001}
JOB_B_CS_EXPECT = 0.8706
JOB_B_CS_TOL = 0.005

SWEEP_TAGS = ["gold_hybrid-a0.25", "gold_hybrid-a0.75",
              "predicted_hybrid-a0.25", "predicted_hybrid-a0.75",
              "random_semantic", "random_hybrid-a0.25",
              "random_hybrid-a0.50", "random_hybrid-a0.75"]

# Job F: EA against the gold evidence spans for the degenerate/off-topic set.
# (display name, submission file). Expected CS/CT = the stored 2025-scorer
# values (f4_constants_2025.csv, f5_ceiling.csv, f9_v_constants.csv,
# official_summary_task_b_all.csv) that the copies must reproduce.
EA_SYSTEMS = [
    ("gold summary", "eval_systems/baseline_goldsummary.json"),
    ("Constant-B", "eval_systems/baseline_constant.json"),
    ("Constant-C", "eval_systems/constant-timeline.json"),
    ("Constant-U1", "eval_systems/constant-u1.json"),
    ("Constant-U2", "eval_systems/constant-u2.json"),
    ("Constant-U3", "eval_systems/constant-u3.json"),
    ("Constant-V1", "eval_systems/constant-v1.json"),
    ("Constant-V2", "eval_systems/constant-v2.json"),
    ("Constant-V3", "eval_systems/constant-v3.json"),
    ("evidence-span", "outputs/rebuttal/f5/evidence_submission.json"),
    ("Empty", "eval_systems/baseline_empty.json"),
]
EA_EXPECTED_CS_CT = {
    "baseline_goldsummary": (0.8797519477098061, 0.6197583483691191),
    "baseline_constant": (0.9040203393404209, 0.2740284246415948),
    "constant-timeline": (0.9824879987063263, 0.051659262959082485),
    "constant-u1": (0.9988828069529314, 0.0025604687743450076),
    "constant-u2": (0.9968484030268528, 0.006289937388357769),
    "constant-u3": (0.9996702491409842, 0.0005948429730668849),
    "constant-v1": (0.9911317875615487, 0.03595193067387719),
    "constant-v2": (0.9978487674686207, 0.01453190952090159),
    "constant-v3": (0.9804411797788501, 0.06999804626158135),
    "evidence_submission": (0.88581, 0.616213),
    "baseline_empty": (0.0, 1.0),
}
EA_MATCH_TOL = 1e-4

J4_DIR = "outputs/j4_allsys"
KEY_FILE = "annotation/KEY_do_not_share.csv"
POST_IDS_FILE = "annotation/post_ids.csv"
BACKUP_SYSTEM = "Ours Rand/St (old prompt)"

DISK_MIN_GB = 50
PORTS = [11435, 11436, 11437, 11439]
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

# Every third-party package jobs A-F import (incl. the official scorer's own
# modules: nli_scorer/span_scorer/wellbeing_scorer). Preflight imports each
# and reports ALL missing at once. llama_cpp is deliberately absent: pipeline
# generation runs through ollama (USE_OLLAMA=True) and pipeline.py imports
# llama_cpp only inside load_model's non-ollama branch.
REQUIRED_PACKAGES = ["pandas", "numpy", "scipy", "sklearn", "nltk", "tqdm",
                     "torch", "transformers", "bert_score",
                     "sentence_transformers", "ollama", "vllm"]


def rel(path):
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def load_json(path):
    with open(rel(path), encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, path):
    os.makedirs(os.path.dirname(rel(path)), exist_ok=True)
    with open(rel(path), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def sha256_file(path):
    h = hashlib.sha256()
    with open(rel(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(cmd, cwd=None, check=True, capture=False, env=None):
    e = dict(os.environ)
    e.setdefault("PYTHONIOENCODING", "utf-8")
    ppath = e.get("PYTHONPATH", "")
    if REPO_ROOT not in ppath.split(os.pathsep):
        e["PYTHONPATH"] = (ppath + os.pathsep if ppath else "") + REPO_ROOT
    if env:
        e.update(env)
    print("[cmd] " + " ".join(str(c) for c in cmd)
          + (f"  (cwd={cwd})" if cwd else ""))
    return subprocess.run([str(c) for c in cmd], cwd=cwd and rel(cwd), check=check,
                          env=e,
                          capture_output=capture, text=True)


# ── shared loaders ───────────────────────────────────────────────────────────

def annotation_post_ids():
    import pandas as pd
    df = pd.read_csv(rel(POST_IDS_FILE), dtype={"post_id": str})
    ids = list(df["post_id"].astype(str))
    assert len(ids) == 40 and len(set(ids)) == 40, \
        f"expected 40 unique annotation posts, got {len(ids)}"
    return ids


def key_systems():
    """[(system, source file)] for the 4 main annotation systems (backup
    excluded)."""
    import pandas as pd
    df = pd.read_csv(rel(KEY_FILE))
    main = df[df["system"] != BACKUP_SYSTEM]
    out = []
    for system, group in main.groupby("system"):
        assert len(group) == 40, f"{system}: {len(group)} KEY rows"
        srcs = set(group["source file"])
        assert len(srcs) == 1, f"{system}: multiple source files {srcs}"
        out.append((system, srcs.pop()))
    assert len(out) == 4, f"expected 4 main systems, got {len(out)}"
    return out


def import_judge_module():
    import importlib.util
    path = os.path.join(REPO_ROOT, "scripts", "judge_gptoss120b.py")
    spec = importlib.util.spec_from_file_location("judge_gptoss120b", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── preflight ────────────────────────────────────────────────────────────────

def cmd_preflight(args):
    ok = [True]
    warn = []

    def check(name, passed, detail="", warning=False):
        status = "PASS" if passed else ("WARN" if warning else "FAIL")
        if not passed and not warning:
            ok[0] = False
        elif not passed and warning:
            warn.append(name)
        print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))

    cluster_home = os.environ.get(
        "CLUSTER_HOME", "/users/arozovskaya/dweiner").rstrip("/")
    ollama_bin = os.environ.get(
        "OLLAMA_BIN", os.path.join(cluster_home, "bin", "ollama"))
    ollama_models = os.environ.get(
        "OLLAMA_MODELS", os.path.join(cluster_home, "ollama_models"))
    hf_home = os.environ.get("HF_HOME", os.path.join(cluster_home, "hf_cache"))
    model_120b = os.environ.get(
        "GPTOSS120B_DIR", os.path.join(cluster_home, "models", "gpt-oss-120b"))
    data_dir = os.environ.get(
        "DATA_DIR", os.path.join(cluster_home, "data", "train-clpsych2025-v2"))

    # 1. input files: existence + sha256 against the exported manifest
    manifest = load_json(os.path.join(ASSETS, "input_manifest.json"))["files"]
    n_ok = n_missing = n_hash = 0
    for path, digest in manifest.items():
        full = rel(path)
        if not os.path.isfile(full):
            print(f"[FAIL] input file missing — {path}")
            n_missing += 1
            ok[0] = False
        elif sha256_file(full) != digest:
            print(f"[FAIL] input file hash mismatch — {path}")
            n_hash += 1
            ok[0] = False
        else:
            n_ok += 1
    check(f"input files match the laptop manifest ({len(manifest)} files)",
          n_missing == 0 and n_hash == 0,
          f"{n_ok}/{len(manifest)} exact; {n_missing} missing, {n_hash} hash-mismatch")

    # 2. counts
    try:
        judge = import_judge_module()
        n_annotated = len(judge.load_gold_post_ids(rel(
            "clpsych2025/evaluation/data/dev.json")))
        check("dev.json has 199 annotated posts", n_annotated == 199,
              str(n_annotated))
    except Exception as e:
        check("dev.json loads", False, str(e))
    try:
        ids = annotation_post_ids()
        check("annotation/post_ids.csv has 40 unique posts", len(ids) == 40)
    except Exception as e:
        check("annotation/post_ids.csv loads", False, str(e))
        ids = []
    try:
        from pipelines.llm_judge import load_summaries
        systems = key_systems()
        for system, src in systems:
            rows = [r for r in load_summaries(rel(src), system)
                    if ids and r["post_id"] in set(ids)]
            check(f"KEY system '{system}': 40 summaries on the 40 posts",
                  len(rows) == 40, f"{len(rows)}/40 ({src})")
    except Exception as e:
        check("KEY systems load", False, str(e))

    # 3. counts of the other inputs (no content)
    try:
        a3 = load_json("outputs/sweep_rerun/task_a3_predictions_20260824-000216.json")
        check("A.3 predictions file loads", "spans" in a3,
              f"{len(a3.get('spans', []))} spans")
    except Exception as e:
        check("A.3 predictions file loads", False, str(e))
    try:
        with open(rel(os.path.join(J4_DIR, "raw_outputs.jsonl")),
                  encoding="utf-8") as f:
            n = sum(1 for line in f if line.strip())
        check("J4 seed-0 raw outputs: 3582 records", n == 3582, str(n))
    except Exception as e:
        check("J4 seed-0 raw outputs readable", False, str(e))
    try:
        ev = load_json("outputs/rebuttal/f5/evidence_submission.json")
        n_posts = sum(len(t["post_level"]) for t in ev.values())
        check("f5 evidence-span submission loads", n_posts > 0,
              f"{len(ev)} timelines, {n_posts} posts")
    except Exception as e:
        check("f5 evidence-span submission loads", False, str(e))
    check("train data dir exists", os.path.isdir(rel(data_dir)), data_dir)
    if os.path.isdir(rel(data_dir)):
        n_tl = len(glob.glob(os.path.join(rel(data_dir), "*.json")))
        check("train data dir has per-timeline JSONs", n_tl >= 30, str(n_tl))

    # 4. ollama install
    ollama_bin_resolved = ollama_bin
    if not os.path.isfile(ollama_bin_resolved):
        ollama_bin_resolved = shutil.which("ollama") or ""
    check("ollama binary exists", bool(ollama_bin_resolved),
          ollama_bin_resolved or ollama_bin)
    cluster_version = None
    if ollama_bin_resolved:
        try:
            out = subprocess.run([ollama_bin_resolved, "--version"],
                                 capture_output=True,
                                 text=True, timeout=60).stdout
            for token in out.split():
                if token[0].isdigit():
                    cluster_version = token
                    break
        except Exception:
            cluster_version = None
    models_manifest = load_json(os.path.join(ASSETS, "models_manifest.json"))
    local_version = models_manifest["local_ollama_version"]
    if cluster_version:
        same = cluster_version == local_version
        check("ollama version matches the laptop",
              same, f"cluster={cluster_version} laptop={local_version}",
              warning=not same)
    else:
        check("ollama --version readable", False, "no version string")
    check("OLLAMA_MODELS dir exists or creatable",
          os.path.isdir(ollama_models)
          or os.access(os.path.dirname(ollama_models), os.W_OK),
          ollama_models)

    # 5. ports free
    for port in PORTS:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                check(f"port {port} free", False, "something is listening")
        except OSError:
            check(f"port {port} free", True)

    # 6. GPUs (informational here; the hard wait happens per job)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=60).stdout.strip()
        have = set()
        for line in out.splitlines():
            idx, total, used = [p.strip() for p in line.split(",")]
            have.add(idx)
            if idx in ("4", "5"):
                print(f"[INFO] GPU {idx}: {used} MB used / {total} MB total")
        check("GPUs 4 and 5 exist", {"4", "5"} <= have,
              f"visible: {sorted(have)}")
    except Exception as e:
        check("nvidia-smi query", False, str(e))

    # 7. disk space
    try:
        if os.path.exists(cluster_home):
            free_gb = shutil.disk_usage(cluster_home).free / 2 ** 30
            check(f"disk free >= {DISK_MIN_GB} GB on {cluster_home}",
                  free_gb >= DISK_MIN_GB, f"{free_gb:.0f} GB free")
        else:
            print(f"[INFO] disk check skipped ({cluster_home} does not exist "
                  "here; cluster-only check)")
    except Exception as e:
        check("disk space query", False, str(e))

    # 8. vLLM + NLI model assets
    check("gpt-oss-120b model dir exists", os.path.isdir(model_120b), model_120b)
    check("gpt-oss-120b config.json present",
          os.path.isfile(os.path.join(model_120b, "config.json")))
    check("gpt-oss-120b safetensors present",
          any(f.endswith(".safetensors") for f in os.listdir(model_120b))
          if os.path.isdir(model_120b) else False)
    nli_cache = os.path.join(
        hf_home, "hub", "models--" + NLI_MODEL.replace("/", "--"))
    check("NLI model present in HF_HOME (HF_HUB_OFFLINE=1!)",
          os.path.isdir(nli_cache), nli_cache)

    # 9. cluster env script
    check("cluster_env.sh exists",
          os.path.isfile(os.path.join(cluster_home, "cluster_env.sh")))

    # 10. run.py dependency: nltk punkt (the official scorer sentence-splits)
    try:
        import nltk
        try:
            nltk.data.find("tokenizers/punkt_tab")
            check("nltk punkt_tab available (run.py dependency)", True,
                  f"NLTK_DATA={os.environ.get('NLTK_DATA', '<unset>')}")
        except LookupError:
            try:
                nltk.data.find("tokenizers/punkt")
                check("nltk punkt available (run.py dependency)", True,
                      "punkt (legacy) found")
            except LookupError:
                check("nltk punkt available (run.py dependency)", False,
                      "run python -c \"import nltk; nltk.download('punkt_tab')\"")
    except ImportError:
        check("nltk importable", False)

    # 11. every third-party package jobs A-F import (this venv): import each
    # one and report ALL missing at once (not fail-fast). llama_cpp is
    # deliberately not required — generation runs through ollama.
    import importlib
    missing = []
    for mod in REQUIRED_PACKAGES:
        try:
            importlib.import_module(mod)
        except Exception as e:
            missing.append(f"{mod} ({type(e).__name__})")
    check(f"python packages for jobs A-F ({len(REQUIRED_PACKAGES)})",
          not missing,
          f"missing: {', '.join(missing)}" if missing
          else "all importable")
    if not missing:
        print("[INFO] llama_cpp intentionally NOT required (ollama-only "
              "generation backend; pipeline.py imports it lazily)")

    # 12. mpnet embedding model in HF_HOME (pipeline retrieval; offline)
    mpnet_cache = os.path.join(
        hf_home, "hub", "models--sentence-transformers--all-mpnet-base-v2")
    check("mpnet embedding model in HF_HOME (retrieval, offline)",
          os.path.isdir(mpnet_cache), mpnet_cache)

    print(f"\npreflight result: {'PASS' if ok[0] else 'FAIL'}"
          + (f" ({len(warn)} warning(s))" if warn else ""))
    return 0 if ok[0] else 1


# ── ollama model setup / verification ────────────────────────────────────────

def _ollama(args_list, ollama_bin, host, timeout=3600):
    env = dict(os.environ)
    env["OLLAMA_HOST"] = host
    return subprocess.run([ollama_bin] + args_list, capture_output=True,
                          text=True, env=env, timeout=timeout)


def _store_manifest(store, tag):
    """Read the cluster store's manifest for a model tag, mirroring ollama
    0.40's lookup order: manifests-v2 first, then manifests. 'name' or
    'name:tag' (default tag 'latest'). Returns (variant, manifest_dict) or
    (None, [tried paths])."""
    repo, _, tagname = tag.partition(":")
    tagname = tagname or "latest"
    parts = ["registry.ollama.ai", "library", repo, tagname]
    tried = [os.path.join(store, v, *parts) for v in ("manifests-v2", "manifests")]
    for variant, path in zip(("manifests-v2", "manifests"), tried):
        if os.path.isfile(path):
            try:
                return variant, load_json(path)
            except Exception as e:
                return variant, {"_error": f"unreadable manifest {path}: {e}"}
    return None, tried


def _digest_problems(expected, manifest):
    """Exact digest comparison: config + every layer digest (in manifest
    order) must equal the laptop's recorded digests. Returns a list of
    human-readable problems (empty = exact match)."""
    problems = []
    got_config = ((manifest.get("config") or {}).get("digest")
                  if isinstance(manifest.get("config"), dict) else None)
    if got_config != expected["config"]:
        problems.append(f"config digest: expected {expected['config']}, "
                        f"got {got_config}")
    got_layers = [l.get("digest") for l in manifest.get("layers", [])]
    exp_layers = expected["layers"]
    if got_layers != exp_layers:
        for i in range(max(len(exp_layers), len(got_layers))):
            if i >= len(got_layers):
                problems.append(f"layer {i} MISSING from the store manifest: "
                                f"expected {exp_layers[i]}")
            elif i >= len(exp_layers):
                problems.append(f"EXTRA layer {i} in the store: {got_layers[i]} "
                                f"(the laptop manifest has {len(exp_layers)} "
                                "layers)")
            elif got_layers[i] != exp_layers[i]:
                problems.append(f"layer {i}: expected {exp_layers[i]}, "
                                f"got {got_layers[i]}")
    return problems


def _verify_one_model(tag, spec, ollama_bin, host):
    """Verdict for one model, verified by EXACT manifest-digest comparison:
    the config and every layer digest in the cluster store's manifest
    (manifests-v2 first, then manifests — the order ollama 0.40 reads them)
    must equal the laptop's recorded digests in models_manifest.json. The
    model is NEVER pulled or recreated; any mismatch is a hard FAIL.

    (This replaces the earlier PARAMETER/TEMPLATE/SYSTEM text comparison:
    the laptop's exported gpt-oss Modelfile is cp437-mojibake, and template
    text cannot authenticate weights anyway — a rebuilt registry model with
    the same template passed it. Digests authenticate config, template,
    params and weights alike: each is a content-addressed blob.)"""
    store = os.environ.get("OLLAMA_MODELS",
                           "/users/arozovskaya/dweiner/ollama_models")
    variant, manifest = _store_manifest(store, tag)
    if variant is None:
        return {"tag": tag, "digest_ok": False, "digest": "",
                "digest_problems": [],
                "manifest_variant": None,
                "quantization": None, "quantization_ok": False, "ok": False,
                "error": f"no manifest for {tag!r} in the ollama store "
                         f"({store}); looked in: " + "; ".join(manifest)}
    if "_error" in manifest:
        return {"tag": tag, "digest_ok": False, "digest": "",
                "digest_problems": [], "manifest_variant": variant,
                "quantization": None, "quantization_ok": False, "ok": False,
                "error": manifest["_error"]}
    problems = _digest_problems(spec["blobs"], manifest)
    for p in problems:
        print(f"[FAIL] {tag}: {p}")
    show = _ollama(["show", tag], ollama_bin, host).stdout or ""
    quant = None
    for line in show.split("\n"):
        if "quantization" in line:
            quant = line.split()[-1]
    digest_ok = not problems
    quant_ok = quant == spec["quantization"]
    digest_head = ""
    if digest_ok:
        digest_head = spec["blobs"]["layers"][0][:12] + "…"
    return {"tag": tag, "digest": digest_head,
            "digest_ok": digest_ok,
            "digest_problems": problems[:8],
            "manifest_variant": variant,
            "quantization": quant, "quantization_ok": quant_ok,
            "ok": digest_ok and quant_ok}


# ── GPU placement confirmation (never CPU, never Vulkan) ─────────────────────

def _descendants(root_pid, ppid_map):
    """All descendants of root_pid (inclusive), given {pid: ppid}."""
    kids = {}
    for pid, ppid in ppid_map.items():
        kids.setdefault(ppid, []).append(pid)
    seen, stack = set(), [root_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(kids.get(pid, []))
    return seen


def _proc_ppid_map():
    """{pid: ppid} from /proc (Linux; the cluster)."""
    ppids = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("PPid:"):
                        ppids[int(entry)] = int(line.split()[1])
                        break
        except OSError:
            continue
    return ppids


def _norm_bus(bus):
    """Normalize a PCI bus id so the two nvidia-smi queries agree
    ('00000000:01:00.0' vs '0000:01:00.0')."""
    return ":".join(p.lstrip("0") or "0" for p in bus.split(":"))


def _nvidia_state():
    """([(gpu_index, pid, used_mb)], None) from nvidia-smi: compute apps with
    their bus id resolved to the gpu index. Raises on nvidia-smi failure."""
    apps_raw = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id,used_memory",
         "--format=csv,noheader,nounits"], capture_output=True, text=True,
        timeout=60)
    idx_raw = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60)
    if apps_raw.returncode != 0 or idx_raw.returncode != 0:
        raise RuntimeError("nvidia-smi query failed: "
                           + (apps_raw.stderr or idx_raw.stderr).strip()[-200:])
    bus_to_idx = {}
    for line in idx_raw.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            bus_to_idx[_norm_bus(parts[1])] = parts[0]
    apps = []
    for line in apps_raw.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            pid, bus, mem = parts
            try:
                apps.append((bus_to_idx.get(_norm_bus(bus), "?"), int(pid),
                             float(mem.split()[0])))
            except ValueError:
                continue
    return apps


def cmd_confirm_gpu(args):
    """Hard pre-generation check for jobs B/C/D: the model must run on the
    ASSIGNED physical GPU — never on CPU, never on Vulkan. Loads the model
    once through our ollama server (a one-line test prompt), then verifies
    via nvidia-smi that a descendant process of OUR server pid holds
    >= --min_mb MB on exactly the assigned GPU, and that `ollama ps` reports
    pure-GPU residency. Unloads the model afterwards."""
    ollama_bin = os.environ.get("OLLAMA_BIN", "ollama")
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    fails = []
    r = _ollama(["run", args.tag, "Reply with the single word OK."],
                ollama_bin, host, timeout=900)
    if r.returncode != 0:
        print(f"[FAIL] confirm_gpu: test generation failed for {args.tag}: "
              f"{(r.stderr or r.stdout or '').strip()[-200:]}")
        return 1
    ps = _ollama(["ps"], ollama_bin, host).stdout or ""
    proc_line = ""
    for line in ps.split("\n"):
        if line.startswith(args.tag.split(":")[0]) or args.tag in line:
            proc_line = line
    import re
    parts = {label: pct for pct, label in
             re.findall(r"(\d+)%\s+(GPU|CPU)", proc_line)}
    gpu_pct = int(parts.get("GPU", "0") or 0)
    cpu_pct = int(parts.get("CPU", "0") or 0)
    if "GPU" not in proc_line or gpu_pct <= 0:
        fails.append(f"ollama ps shows no GPU residency for {args.tag}: "
                     f"{proc_line.strip()[-120:]!r}")
    if cpu_pct > 0:
        fails.append(f"ollama ps shows {cpu_pct}% CPU for {args.tag} "
                     "(partial CPU offload is not allowed)")
    try:
        apps = _nvidia_state()
    except Exception as e:
        print(f"[FAIL] confirm_gpu: {e}")
        _ollama(["stop", args.tag], ollama_bin, host)
        return 1
    try:
        ppid_map = _proc_ppid_map()
    except OSError as e:
        print(f"[FAIL] confirm_gpu: cannot read /proc ({e}) — cluster-only check")
        _ollama(["stop", args.tag], ollama_bin, host)
        return 1
    mine = [(idx, pid, mb) for idx, pid, mb in apps
            if pid in _descendants(args.server_pid, ppid_map)]
    on_assigned = [a for a in mine if str(a[0]) == str(args.gpu)]
    elsewhere = [a for a in mine if str(a[0]) != str(args.gpu)]
    _ollama(["stop", args.tag], ollama_bin, host)
    if not on_assigned:
        fails.append(f"no process of our ollama server (pid {args.server_pid}) "
                     f"holds GPU memory on physical GPU {args.gpu} "
                     f"(compute apps of our server: {mine or 'none'})")
    else:
        idx, pid, mb = max(on_assigned, key=lambda a: a[2])
        if mb < args.min_mb:
            fails.append(f"only {mb:.0f} MB on GPU {args.gpu} (pid {pid}) — "
                         f"below the {args.min_mb} MB minimum; model not loaded?")
        else:
            print(f"[PASS] confirm_gpu: {args.tag} loaded with {mb:.0f} MB on "
                  f"physical GPU {args.gpu} (runner pid {pid}, descendant of "
                  f"server pid {args.server_pid}); ollama ps: "
                  f"{gpu_pct}% GPU / {cpu_pct}% CPU")
    if elsewhere:
        fails.append(f"our ollama server also uses OTHER GPUs: {elsewhere} "
                     "(isolation broken)")
    if fails:
        for f in fails:
            print(f"[FAIL] confirm_gpu: {f}")
        print("confirm_gpu result: FAIL — refusing to generate on CPU/Vulkan/"
              "the wrong GPU")
        return 1
    print("confirm_gpu result: PASS")
    return 0


def cmd_ollama_setup(args):
    ollama_bin = os.environ.get("OLLAMA_BIN", "ollama")
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    manifest = load_json(os.path.join(ASSETS, "models_manifest.json"))
    store = os.environ.get("OLLAMA_MODELS", "(OLLAMA_MODELS unset)")
    report = {"cluster_ollama_version": None,
              "local_ollama_version": manifest["local_ollama_version"],
              "models": {}}

    try:
        out = subprocess.run([ollama_bin, "--version"], capture_output=True,
                             text=True, timeout=60).stdout
        for token in out.split():
            if token[0].isdigit():
                report["cluster_ollama_version"] = token
                break
    except Exception:
        pass
    if report["cluster_ollama_version"] != manifest["local_ollama_version"]:
        print(f"[WARN] ollama version differs: "
              f"cluster={report['cluster_ollama_version']} "
              f"laptop={manifest['local_ollama_version']}")

    for tag, spec in manifest["models"].items():
        print(f"\n=== ollama model: {tag} ===")
        print(f"[setup] verify-only: never pulls or recreates — using what is "
              f"in the store at {store}")
        verdict = _verify_one_model(tag, spec, ollama_bin, host)
        for k in ("digest_ok", "quantization_ok"):
            print(f"[{'PASS' if verdict[k] else 'FAIL'}] {tag} {k}"
                  f" ({verdict.get(k.replace('_ok', ''))})")
        print(f"[INFO] {tag} verified via {verdict.get('manifest_variant')} "
              "manifest digests (config + all layers, exact)")
        if verdict.get("error"):
            print(f"[FAIL] {tag} {verdict['error']} "
                  "— copy the blobs from the laptop (RUN_GPU.md section 5) "
                  "and re-run; models are never pulled or created here.")
        # GPU inference check: tiny generation, then read `ollama ps`
        if verdict["ok"]:
            print(f"[setup] test-loading {tag} for the GPU check…")
            _ollama(["run", tag, "Reply with the single word OK."],
                    ollama_bin, host)
            ps = _ollama(["ps"], ollama_bin, host).stdout
            processor = ""
            for line in ps.split("\n"):
                if line.startswith(tag.split(":")[0]) or tag in line:
                    processor = line
            # parse the PROCESSOR column percentages ("100% GPU" contains
            # the substring "0% GPU" — a substring test would fail on it)
            import re
            pcts = {label: int(pct) for pct, label in
                    re.findall(r"(\d+)%\s+(GPU|CPU)", processor)}
            has_gpu = pcts.get("GPU", 0) > 0 and pcts.get("CPU", 0) == 0
            verdict["gpu_processor_line"] = processor.strip()[-120:]
            verdict["gpu_ok"] = has_gpu
            print(f"[{'PASS' if has_gpu else 'FAIL'}] {tag} runs on the GPU "
                  f"(ollama ps: …{processor.strip()[-80:]})")
            _ollama(["stop", tag], ollama_bin, host)
        report["models"][tag] = verdict

    dump_json(report, args.report)
    # exit code: 0 = all ok; bit 1 = qwen failed (skip B+C); bit 2 = gptoss
    # failed (skip D); 3 = both failed. The per-model verdicts are in the
    # report JSON. A model that failed is re-verified (and its skip file
    # auto-cleared on success) whenever setup or the job re-runs.
    code = 0
    for tag, v in report["models"].items():
        failed = not (v.get("ok") and v.get("gpu_ok", True))
        if failed and "qwen" in tag:
            code |= 1
        elif failed and "gpt-oss" in tag:
            code |= 2
    print(f"\nollama_setup result: "
          f"{'PASS' if code == 0 else 'FAIL (code ' + str(code) + ')'} "
          f"(report: {args.report})")
    return code


def cmd_verify_model(args):
    ollama_bin = os.environ.get("OLLAMA_BIN", "ollama")
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    manifest = load_json(os.path.join(ASSETS, "models_manifest.json"))
    spec = manifest["models"].get(args.tag)
    if spec is None:
        print(f"[FAIL] unknown tag {args.tag} (known: {list(manifest['models'])})")
        return 1
    verdict = _verify_one_model(args.tag, spec, ollama_bin, host)
    for k in ("digest_ok", "quantization_ok"):
        print(f"[{'PASS' if verdict[k] else 'FAIL'}] {args.tag} {k}"
              f" ({verdict.get(k.replace('_ok', ''))})")
    print(f"[INFO] {args.tag} verified via {verdict.get('manifest_variant')} "
          "manifest digests (config + all layers, exact)")
    if verdict.get("error"):
        print(f"[FAIL] {args.tag} {verdict['error']} "
              "— copy the blobs from the laptop (RUN_GPU.md section 5); "
              "models are never pulled or created by this run.")
    elif not verdict["digest_ok"]:
        print(f"[FAIL] {args.tag} store manifest digests do not match the "
              "laptop's exactly (problems above) — copy the blobs from the "
              "laptop (RUN_GPU.md section 5); models are never pulled or "
              "created by this run.")
    print(f"verify_model result: {'PASS' if verdict['ok'] else 'FAIL'}")
    return 0 if verdict["ok"] else 1


# ── official-scorer staging (park-free; --team glob) ─────────────────────────

def score_with_scorer(paths, prefix, results_out, log_prefix=""):
    """Stage submission copies under <prefix> in submissions_dev, score ONLY
    them via run.py --tasks B --team, move the fresh results CSV out, remove
    the staged files, and verify submissions_dev is back to its original file
    list (also on failure)."""
    subm_dir = rel("clpsych2025/evaluation/submissions_dev")
    results_dir = rel("clpsych2025/evaluation/results")
    snapshot = sorted(os.listdir(subm_dir))
    leftover = [f for f in snapshot if f.startswith(prefix)]
    if leftover:
        raise SystemExit(f"{log_prefix}refusing to stage: {leftover} already "
                         f"in submissions_dev (leftover from an interrupted run)")
    staged = []
    try:
        for p in paths:
            name = prefix + os.path.basename(rel(p))
            shutil.copy2(rel(p), os.path.join(subm_dir, name))
            staged.append(name)
        print(f"{log_prefix}staged {len(staged)} file(s) as {prefix}* "
              f"(submissions_dev snapshot: {len(snapshot)} files)")
        before = set(os.listdir(results_dir))
        run([sys.executable, "run.py", "--tasks", "B",
             "--team", prefix.rstrip("_")],
            cwd="clpsych2025/evaluation")
        new = sorted(set(os.listdir(results_dir)) - before)
        if not new:
            raise SystemExit(f"{log_prefix}run.py produced no new results CSV")
        if len(new) > 1:
            raise SystemExit(f"{log_prefix}run.py produced several new CSVs: {new}")
        os.makedirs(os.path.dirname(rel(results_out)), exist_ok=True)
        shutil.move(os.path.join(results_dir, new[0]), rel(results_out))
        print(f"{log_prefix}results CSV -> {results_out}")
    finally:
        for name in staged:
            fp = os.path.join(subm_dir, name)
            if os.path.exists(fp):
                os.remove(fp)
        now = sorted(os.listdir(subm_dir))
        if now != snapshot:
            raise SystemExit(f"{log_prefix}submissions_dev differs from its "
                             f"original file list after cleanup: "
                             f"removed={set(snapshot)-set(now)} "
                             f"added={set(now)-set(snapshot)}")
        print(f"{log_prefix}submissions_dev restored "
              f"({len(now)} files, verified)")


def metric_series(results_csv, team, metric, expected_n, submission_id=None):
    import pandas as pd
    df = pd.read_csv(rel(results_csv))
    m = df[(df["team_name"] == team) & (df["metric"] == metric)]
    if submission_id is not None:
        m = m[m["submission_id"] == submission_id]
    if len(m) != expected_n:
        raise SystemExit(f"expected {expected_n} rows for team={team} "
                          f"metric={metric} in {results_csv}, got {len(m)}")
    return m.set_index("post_id")["value"]


def metric_rows(results_csv, team, metric, submission_id=None):
    """Rows for a metric that may legitimately be absent (EA for Empty)."""
    import pandas as pd
    df = pd.read_csv(rel(results_csv))
    m = df[(df["team_name"] == team) & (df["metric"] == metric)]
    if submission_id is not None:
        m = m[m["submission_id"] == submission_id]
    return m


def scorer_team_and_submission(staged_stem):
    """Mirror the scorer's parse_filename (run.py): a stem with exactly two
    '_' separated parts is team + submission_id; anything else is stored
    under the FULL stem as both. E.g. gprF_constant-timeline -> team 'gprF',
    submission 'constant-timeline'; gprF_baseline_constant -> full stem."""
    eles = staged_stem.split("_")
    if len(eles) == 2:
        return eles[0], eles[1]
    return staged_stem, staged_stem


# ── job A: scoring check ─────────────────────────────────────────────────────

def cmd_job_a(args):
    t0 = time.time()
    run_dir = args.run_dir
    os.makedirs(rel(os.path.join(run_dir, "jobA")), exist_ok=True)
    # Official CS scorer on the FULL gold_structural_newprompt file in BOTH
    # modes: a 2-post submission cannot be scored by run.py, and the full file
    # is the exact input behind the paper's 0.8706 — smoke compares it against
    # 0.8706 +/- 0.001 as well. (Fidelity stays at 2 posts in smoke.)
    score_with_scorer([GOLD_STRUCTURAL_JSON], "gprA_",
                      os.path.join(run_dir, "jobA", "results.csv"),
                      "[jobA] ")
    s = metric_series(os.path.join(run_dir, "jobA", "results.csv"),
                      "gprA_" + os.path.basename(GOLD_STRUCTURAL_JSON)[:-5],
                      "post_mean_consistency_gold", 199)
    cs = float(s.mean())
    print(f"[jobA] CS (199 posts) = {cs:.6f} (expected {JOB_A_EXPECT['cs']})")
    fid_dir = os.path.join(run_dir, "jobA", "fidelity")
    cmd = [sys.executable, "pipelines/abcd_fidelity.py",
           "--post_data", "post_data.csv",
           "--system", f"gold_structural={GOLD_STRUCTURAL_JSON}",
           "--output_dir", fid_dir]
    if args.smoke:
        cmd += ["--limit_posts", "2"]
    run(cmd, cwd=".")
    import pandas as pd
    by_sys = pd.read_csv(rel(os.path.join(fid_dir, "abcd_fidelity_by_system.csv")))
    f1 = float(by_sys.set_index("system").loc["gold_structural", "f1"])
    n_fid = int(pd.read_csv(rel(os.path.join(
        fid_dir, "abcd_fidelity_per_summary.csv"))).shape[0])
    print(f"[jobA] fidelity F1 = {f1:.6f} over {n_fid} posts "
          f"(expected {JOB_A_EXPECT['f1']})")

    cs_off = abs(cs - JOB_A_EXPECT["cs"]) > JOB_A_TOL["cs"]
    if args.smoke:
        status = "smoke-ok" if (n_fid == 2 and not cs_off) else "smoke-fail"
        if cs_off:
            print(f"[jobA] SMOKE CS off by more than {JOB_A_TOL['cs']}: "
                  f"{cs:.6f} vs {JOB_A_EXPECT['cs']}")
        if n_fid != 2:
            print(f"[jobA] SMOKE fidelity rows: {n_fid} (expected 2)")
    else:
        f1_off = abs(f1 - JOB_A_EXPECT["f1"]) > JOB_A_TOL["f1"]
        if not cs_off and not f1_off:
            status = "ok"
        elif not cs_off and f1_off and abs(f1 - JOB_A_EXPECT["f1"]) < 0.005:
            status = "f1-off-under-0.005-STOP"
            print("\n[jobA] *** STOPPING EVERYTHING ***")
            print(f"[jobA] CS matches ({cs:.6f} vs {JOB_A_EXPECT['cs']}), but F1 "
                  f"differs by less than 0.005 and exceeds the 0.001 tolerance:")
            print(f"[jobA]   machine F1 = {f1:.6f}")
            print(f"[jobA]   paper F1  = {JOB_A_EXPECT['f1']}")
            print("[jobA] Per instructions the tolerance is NOT loosened and "
                  "the run stops here for your decision.")
        else:
            status = "fail"
            print(f"[jobA] FAILED tolerance: CS {cs:.6f} vs "
                  f"{JOB_A_EXPECT['cs']} (tol {JOB_A_TOL['cs']}), "
                  f"F1 {f1:.6f} vs {JOB_A_EXPECT['f1']} (tol {JOB_A_TOL['f1']}) "
                  "— this machine's scoring does not match the paper's.")
    result = {"status": status, "cs": cs, "f1": f1, "n_fidelity_posts": n_fid,
              "expected_cs": JOB_A_EXPECT["cs"], "expected_f1": JOB_A_EXPECT["f1"],
              "runtime_s": round(time.time() - t0, 1), "smoke": bool(args.smoke)}
    dump_json(result, os.path.join(run_dir, "jobA_result.json"))
    print(f"[jobA] status: {status} ({result['runtime_s']}s)")
    return 0 if status in ("ok", "smoke-ok") else 3


# ── job B: convert + score the regenerated check condition ───────────────────

def cmd_job_b_score(args):
    t0 = time.time()
    out_sub = os.path.join(args.run_dir, "jobB", "gold_structural_newprompt.json")
    os.makedirs(os.path.dirname(rel(out_sub)), exist_ok=True)
    run([sys.executable, "eval/edit_output_for_official_eval.py",
         "--task", "B", "--model_name", "one_shot_summary",
         "--input_json_filepath", args.gen_json,
         "--output_json_filepath", out_sub], cwd=".")
    cs = None
    if not args.smoke:
        score_with_scorer([out_sub], "gprB_",
                          os.path.join(args.run_dir, "jobB", "results.csv"),
                          "[jobB] ")
        s = metric_series(os.path.join(args.run_dir, "jobB", "results.csv"),
                          "gprB_gold_structural_newprompt",
                          "post_mean_consistency_gold", 199)
        cs = float(s.mean())
        if abs(cs - JOB_B_CS_EXPECT) <= JOB_B_CS_TOL:
            status = "ok"
        else:
            status = "cs-off-skip-C"
            print(f"[jobB] CS {cs:.6f} NOT within {JOB_B_CS_TOL} of "
                  f"{JOB_B_CS_EXPECT} — job C will be SKIPPED; D/E/F continue.")
    else:
        status = "smoke-ok"
    if cs is not None:
        print(f"[jobB] CS (199 posts) = {cs:.6f} "
              f"(expected {JOB_B_CS_EXPECT} ± {JOB_B_CS_TOL})")
    result = {"status": status, "cs": cs, "expected_cs": JOB_B_CS_EXPECT,
              "gen_json": args.gen_json, "generation_runtime_s": args.runtime_s,
              "runtime_s": round(time.time() - t0, 1), "smoke": bool(args.smoke)}
    dump_json(result, os.path.join(args.run_dir, "jobB_result.json"))
    print(f"[jobB] status: {status}")
    return 0


# ── job C: condition verification ────────────────────────────────────────────

def _condition_stats(gen_dir, tag):
    files = sorted(glob.glob(rel(os.path.join(
        gen_dir, f"task_b_results_{tag}_*.json"))), key=os.path.getmtime)
    if not files:
        return None
    data = load_json(files[-1])
    n = len(data)
    n_summ = sum(1 for e in data if (e.get("one_shot_summary") or "").strip())
    return {"file": os.path.basename(files[-1]), "n_entries": n,
            "n_one_shot": n_summ}


def cmd_verify_conditions(args):
    out = {}
    for tag in SWEEP_TAGS:
        st = _condition_stats(args.gen_dir, tag)
        if st is None:
            print(f"[FAIL] {tag}: no task_b_results file in {args.gen_dir}")
            out[tag] = {"ok": False}
            continue
        okk = (st["n_entries"] == args.expected
               and st["n_one_shot"] == args.expected)
        out[tag] = {**st, "ok": okk}
        print(f"[{'PASS' if okk else 'FAIL'}] {tag}: "
              f"{st['n_entries']} entries, {st['n_one_shot']} one-shot "
              f"summaries (expected {args.expected}) — {st['file']}")
    dump_json(out, args.out_json)
    all_ok = all(v.get("ok") for v in out.values())
    print(f"verify_conditions result: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


def cmd_completed_conditions(args):
    done = [t for t in SWEEP_TAGS
            if (st := _condition_stats(args.gen_dir, t))
            and st["n_entries"] == 199 and st["n_one_shot"] == 199]
    print(",".join(done))
    return 0


# ── judges: rating verification ──────────────────────────────────────────────

def cmd_verify_judge_csv(args):
    import pandas as pd
    df = pd.read_csv(rel(args.path))
    n = len(df)
    per_system = df.groupby("system").size().to_dict()
    # parse failures = rows where every rating is NaN (a q3a NS is not a
    # failure; only fully-unparsed rows count)
    jc = [c for c in df.columns if c.startswith("q")]
    nan_rows = df[df[jc].isna().all(axis=1)].groupby("system").size().to_dict()
    okk = (n == args.expected
           and all(v == args.per_system for v in per_system.values())
           and len(per_system) == args.n_systems)
    print(f"[{'PASS' if okk else 'FAIL'}] {args.path}: {n} ratings "
          f"(expected {args.expected}); per system: {per_system}; "
          f"all-NaN (parse-failure) rows: {nan_rows}")
    if not okk:
        return 1
    return 0


# ── job F: EA against gold evidence spans ────────────────────────────────────

def cmd_job_f(args):
    import pandas as pd
    t0 = time.time()
    systems = EA_SYSTEMS[:1] if args.smoke else EA_SYSTEMS
    from pipelines.abcd_fidelity import load_gold
    gold = load_gold(rel("post_data.csv"))
    copies_dir = os.path.join(args.run_dir, "jobF", "ea_copies")
    os.makedirs(rel(copies_dir), exist_ok=True)
    copy_paths = []
    for name, src in systems:
        sub = load_json(src)
        n_ev = 0
        for tl in sub.values():
            for pid, entry in tl["post_level"].items():
                spans = gold.get(str(pid), [])
                entry["adaptive_evidence"] = [t for _, p, t in spans
                                              if p == "adaptive"]
                entry["maladaptive_evidence"] = [t for _, p, t in spans
                                                 if p == "maladaptive"]
                n_ev += 1 if spans else 0
        out_path = os.path.join(copies_dir, os.path.basename(src))
        with open(rel(out_path), "w", encoding="utf-8") as f:
            json.dump(sub, f, ensure_ascii=False)
        copy_paths.append(out_path)
        print(f"[jobF] {name}: copy with gold evidence on {n_ev} posts "
              f"-> {os.path.basename(out_path)}")
    results_csv = os.path.join(args.run_dir, "jobF", "results.csv")
    score_with_scorer(copy_paths, "gprF_", results_csv, "[jobF] ")

    rows = []
    for name, src in systems:
        stem = os.path.basename(src)[:-5]
        team, subm = scorer_team_and_submission("gprF_" + stem)
        cs = float(metric_series(results_csv, team,
                                 "post_mean_consistency_gold", 199,
                                 submission_id=subm).mean())
        ct = float(metric_series(results_csv, team,
                                 "post_max_contradiction_gold", 199,
                                 submission_id=subm).mean())
        ea_rows = metric_rows(results_csv, team, "post_max_entailment_evidence",
                              submission_id=subm)
        ea = float(ea_rows["value"].mean()) if len(ea_rows) else None
        exp_cs, exp_ct = EA_EXPECTED_CS_CT[stem]
        row = {"system": name, "stem": stem,
               "CS": round(cs, 6), "CS_expected": exp_cs,
               "CS_match": abs(cs - exp_cs) <= EA_MATCH_TOL,
               "CT": round(ct, 6), "CT_expected": exp_ct,
               "CT_match": abs(ct - exp_ct) <= EA_MATCH_TOL,
               "EA_evidence": (round(ea, 6) if ea is not None else "NA"),
               "n_EA_rows": len(ea_rows)}
        rows.append(row)
        print(f"[jobF] {name}: CS {row['CS']} (exp {exp_cs:.6f}, "
              f"{'match' if row['CS_match'] else 'CHANGED'}), "
              f"CT {row['CT']} (exp {exp_ct:.6f}, "
              f"{'match' if row['CT_match'] else 'CHANGED'}), "
              f"EA(evidence) {row['EA_evidence']} over {row['n_EA_rows']} posts")
    out_csv = os.path.join(args.run_dir, "jobF", "ea_results.csv")
    pd.DataFrame(rows).to_csv(rel(out_csv), index=False)
    n_changed = sum(1 for r in rows if not (r["CS_match"] and r["CT_match"]))
    result = {"status": "ok" if not args.smoke else "smoke-ok",
              "n_changed_cs_ct": n_changed, "rows": rows,
              "runtime_s": round(time.time() - t0, 1)}
    dump_json(result, os.path.join(args.run_dir, "jobF_result.json"))
    print(f"[jobF] {n_changed} system(s) with CHANGED CS/CT (see "
          f"{os.path.basename(out_csv)}); status {result['status']}")
    return 0


# ── job E: hash verification + seed-0 assembly + settings check ─────────────

def cmd_hashcheck_annotation(args):
    from pipelines.llm_judge import load_summaries
    judge = import_judge_module()
    ids = set(annotation_post_ids())
    seed0_dir = os.path.join(args.run_dir, "llm_judge_gptoss120b_seed0")
    os.makedirs(rel(seed0_dir), exist_ok=True)
    asm_json = os.path.join(args.run_dir, "jobE_seed0_assembly.json")

    raw_path = os.path.join(seed0_dir, "raw_outputs.jsonl")
    if os.path.exists(rel(raw_path)) and os.path.exists(rel(asm_json)):
        print("[jobE-hash] assembly already exists — skipping "
              f"(resume-safe; {asm_json})")
        return 0
    if os.path.exists(rel(raw_path)):
        raise SystemExit(f"[jobE-hash] {raw_path} exists without the assembly "
                         "JSON — refusing to overwrite; inspect manually")

    j4_specs = dict(judge.REBUTTAL_SYSTEMS)     # j4 label -> file
    j4_to_ann = judge.J4_TO_ANNOTATION          # j4 label -> annotation label

    # index J4 raw outputs by (j4 system, post)
    j4_raw = {}
    with open(rel(os.path.join(J4_DIR, "raw_outputs.jsonl")),
              encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            j4_raw[(rec["system"], str(rec["post_id"]))] = rec

    report = {"systems": {}}
    reused_records = []
    total_match = total_reuse = 0
    for ann_label, src in key_systems():
        j4_label = next(k for k, v in j4_to_ann.items() if v == ann_label)
        key_summ = {r["post_id"]: sha256_text(r["summary"])
                    for r in load_summaries(rel(src), ann_label)
                    if r["post_id"] in ids}
        j4_summ = {r["post_id"]: sha256_text(r["summary"])
                   for r in load_summaries(rel(j4_specs[j4_label]), j4_label)
                   if r["post_id"] in ids}
        matched, mismatched, missing = [], [], []
        for pid in sorted(ids):
            kh = key_summ.get(pid)
            jh = j4_summ.get(pid)
            if kh is None or jh is None:
                missing.append(pid)
            elif kh == jh:
                matched.append(pid)
            else:
                mismatched.append(pid)
        # a J4 record is reusable only if it parsed (not truncated/empty)
        reusable = [pid for pid in matched
                    if (j4_label, pid) in j4_raw
                    and not j4_raw[(j4_label, pid)].get("truncated")
                    and (j4_raw[(j4_label, pid)].get("final") or "").strip()]
        for pid in reusable:
            rec = j4_raw[(j4_label, pid)]
            reused_records.append({"system": ann_label, "post_id": pid,
                                   "finish_reason": rec["finish_reason"],
                                   "truncated": False,
                                   "raw_output": rec["raw_output"],
                                   "final": rec["final"]})
        to_generate = sorted(set(matched) - set(reusable) | set(mismatched)
                             | set(missing))
        report["systems"][ann_label] = {
            "j4_label": j4_label, "n_key": len(key_summ),
            "n_match": len(matched), "n_mismatch": len(mismatched),
            "n_missing": len(missing), "n_reused": len(reusable),
            "n_to_generate": len(to_generate),
            "mismatched_post_ids": mismatched, "missing_post_ids": missing,
            "to_generate_post_ids": to_generate}
        total_match += len(matched)
        total_reuse += len(reusable)
        print(f"[jobE-hash] {ann_label}: {len(matched)}/40 match the J4 seed-0 "
              f"file, {len(reusable)} reusable, {len(to_generate)} to generate "
              f"({len(mismatched)} hash-mismatch, {len(missing)} missing)")

    raw_path = os.path.join(seed0_dir, "raw_outputs.jsonl")
    with open(rel(raw_path), "w", encoding="utf-8") as f:
        for rec in reused_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    report["total_match"] = total_match
    report["total_reused"] = total_reuse
    report["total_to_generate"] = 160 - total_reuse
    dump_json(report, os.path.join(args.run_dir, "jobE_seed0_assembly.json"))
    print(f"[jobE-hash] totals: {total_match}/160 hash-match, {total_reuse} "
          f"reusable from J4, {160 - total_reuse} to generate at seed 0")
    return 0


def cmd_judge_settings_check(args):
    j4 = load_json(os.path.join(J4_DIR, "settings.json"))
    compare = ["model", "backend", "temperature", "max_tokens", "max_model_len"]
    out = {"j4": {k: j4[k] for k in compare}
           | {"reasoning_effort": j4["reasoning"]["effort"],
              "seed": j4["seed"], "tensor_parallel_size": j4["tensor_parallel_size"]},
           "seeds": {}, "ok": True}
    for seed in (1, 2):
        s = load_json(os.path.join(
            args.run_dir, f"llm_judge_gptoss120b_seed{seed}", "settings.json"))
        diffs = {}
        for k in compare:
            if s[k] != j4[k]:
                diffs[k] = (j4[k], s[k])
        if s["reasoning"]["effort"] != j4["reasoning"]["effort"]:
            diffs["reasoning_effort"] = (j4["reasoning"]["effort"],
                                         s["reasoning"]["effort"])
        out["seeds"][str(seed)] = {
            "seed": s["seed"], "tensor_parallel_size": s["tensor_parallel_size"],
            "n_raw_records": s.get("n_raw_records"),
            "diffs_vs_j4": diffs}
        if diffs:
            out["ok"] = False
            print(f"[FAIL] seed {seed} settings differ from J4: {diffs}")
        else:
            print(f"[PASS] seed {seed} settings identical to J4 except "
                  f"seed ({s['seed']}) and tp ({s['tensor_parallel_size']})")
    dump_json(out, os.path.join(args.run_dir, "jobE_settings_check.json"))
    print(f"judge_settings_check result: {'PASS' if out['ok'] else 'FAIL'}")
    return 0 if out["ok"] else 1


# ── SUMMARY.md ───────────────────────────────────────────────────────────────

def _read_json(path):
    try:
        return load_json(path)
    except Exception:
        return None


def cmd_summary(args):
    import pandas as pd
    rd = args.run_dir
    marker = args.marker_suffix
    lines = [f"# GPU run summary — {os.path.basename(rd.rstrip('/'))}",
             f"generated {time.strftime('%Y-%m-%d %H:%M:%S')} (aggregate "
             "numbers only)", ""]

    def sec(title):
        lines.extend(["", f"## {title}"])

    def job_done(job):
        return os.path.isfile(os.path.join(rd, "logs", job + marker))

    def job_line(job):
        j = _read_json(os.path.join(rd, f"job{job}_result.json"))
        done = job_done(job)
        if j is None:
            return f"- job {job}: {'done' if done else 'not run'}"
        rt = j.get("runtime_s")
        line = f"- job {job}: status **{j['status']}**" + \
               (f", {rt:.0f}s" if rt else "")
        if not done:
            line += " — INCOMPLETE (no done marker)"
        return line

    setup = _read_json(os.path.join(rd, "ollama_setup_report.json"))
    if setup:
        sec("Environment")
        lines.append(f"- ollama version: cluster "
                     f"{setup.get('cluster_ollama_version')}, laptop "
                     f"{setup.get('local_ollama_version')}")
        for tag, v in setup.get("models", {}).items():
            lines.append(f"- {tag}: digest {v.get('digest')}, "
                         f"quant {v.get('quantization')}, "
                         f"GPU {'yes' if v.get('gpu_ok') else 'NO'}")

    sec("Job status")
    for job in "ABCDEF":
        lines.append(job_line(job))
    e_asm = _read_json(os.path.join(rd, "jobE_seed0_assembly.json"))
    if e_asm:
        lines.append(f"- job E seed 0: {e_asm['total_reused']}/160 reused from "
                     f"J4, {e_asm['total_to_generate']} generated")

    a = _read_json(os.path.join(rd, "jobA_result.json"))
    if a:
        sec("A — scoring check")
        lines.append(f"- CS {a['cs']} (expected {a['expected_cs']}), "
                     f"F1 {a['f1']} (expected {a['expected_f1']}) over "
                     f"{a['n_fidelity_posts']} posts")

    b = _read_json(os.path.join(rd, "jobB_result.json"))
    if b and b.get("cs") is not None:
        sec("B — generation check")
        lines.append(f"- CS {b['cs']} vs {b.get('expected_cs')} (tol 0.005); "
                     f"generation {b.get('generation_runtime_s', '?')}s")

    try:
        res = pd.read_csv(rel(os.path.join(
            rd, "scoring_c", "results_missing.csv")))
        fid = pd.read_csv(rel(os.path.join(
            rd, "scoring_c", "abcd_fidelity", "abcd_fidelity_by_system.csv")),
            index_col=0)
        sec("C — missing conditions (CS / fidelity F1)")
        for tag in SWEEP_TAGS:
            team = "gprC_" + tag.replace("-", "_")
            m = res[(res["team_name"] == team)
                    & (res["metric"] == "post_mean_consistency_gold")]
            cs = float(m["value"].mean()) if len(m) == 199 else None
            f1 = float(fid.loc[tag, "f1"]) if tag in fid.index else None
            lines.append(f"- {tag}: CS {cs if cs is None else round(cs, 4)}, "
                         f"F1 {f1 if f1 is None else round(f1, 4)}")
        t10 = rel(os.path.join(rd, "scoring_c", "t10_rebuild",
                               "t10_cells_newprompt.csv"))
        if os.path.exists(t10):
            lines.append("- t10 rebuild: 18 cells written "
                         f"({os.path.basename(os.path.dirname(t10))})")
    except Exception:
        pass

    try:
        d = pd.read_csv(rel(os.path.join(rd, "judge20b",
                                         "llm_judge_per_summary.csv")))
        jc = [c for c in d.columns if c.startswith("q")]
        nan = d[d[jc].isna().all(axis=1)].groupby("system").size()
        sec("D — 20b judge (parse failures per system; cut-offs not recorded "
            "by llm_judge.py)")
        lines.append(f"- {len(d)} ratings; all-NaN rows: "
                     f"{nan.to_dict() if len(nan) else 'none'}")
    except Exception:
        pass

    sec("E — 120b judge")
    chk = _read_json(os.path.join(rd, "jobE_settings_check.json"))
    if chk:
        lines.append(f"- settings vs J4: "
                     f"{'identical (except seed/tp)' if chk['ok'] else 'DIFFER'}"
                     f"; J4 seed {chk['j4']['seed']}, tp "
                     f"{chk['j4']['tensor_parallel_size']}")
        for seed, v in chk["seeds"].items():
            lines.append(f"- seed {v['seed']}: tp {v['tensor_parallel_size']}, "
                         f"{v['n_raw_records']} ratings")
    for seed in (0, 1, 2):
        try:
            s = load_json(os.path.join(
                rd, f"llm_judge_gptoss120b_seed{seed}", "settings.json"))
            pf = s["parse_failures"]
            lines.append(
                f"- seed {seed}: {s['n_raw_records']} ratings, "
                f"{pf['unparsed_rows']} unparsed, "
                f"{s['empty_or_truncated']['count']} truncated, "
                f"runtime {s['runtime_seconds']:.0f}s; per-system unparsed: "
                + json.dumps(_per_system_unparsed(
                    os.path.join(rd, f"llm_judge_gptoss120b_seed{seed}",
                                 "llm_judge.csv"))))
        except Exception:
            pass

    f = _read_json(os.path.join(rd, "jobF_result.json"))
    if f:
        sec("F — EA against gold evidence spans (CS/CT vs stored values)")
        lines.append("- system | EA | CS (match) | CT (match)")
        for r in f["rows"]:
            lines.append(f"  - {r['system']}: EA {r['EA_evidence']}, "
                         f"CS {r['CS']} ({'match' if r['CS_match'] else 'CHANGED'}), "
                         f"CT {r['CT']} ({'match' if r['CT_match'] else 'CHANGED'})")

    # Smoke verdict: one line at the very end. Every job A-F must have its
    # .smoke_done marker (written only after output-count verification);
    # skipped/failed jobs are named with the reason.
    verdict = None
    if marker == ".smoke_done":
        problems = []
        b = _read_json(os.path.join(rd, "jobB_result.json"))
        for job in "ABCDEF":
            if job_done(job):
                continue
            j = _read_json(os.path.join(rd, f"job{job}_result.json"))
            why = None
            if job in "BC" and os.path.exists(
                    os.path.join(rd, "logs", "skip_B_C.model")):
                why = "skipped: qwen model check failed"
            elif job == "D" and os.path.exists(
                    os.path.join(rd, "logs", "skip_D.model")):
                why = "skipped: gpt-oss:20b model check failed"
            elif job == "C" and b is not None \
                    and b.get("status") == "cs-off-skip-C":
                why = "skipped: job B CS not within 0.005 of 0.8706"
            elif job == "C" and b is not None \
                    and b.get("status") not in (None, "ok", "smoke-ok"):
                why = f"skipped: job B status {b.get('status')}"
            elif job == "F" and not job_done("C"):
                why = "skipped: job C not completed"
            if why is None:
                why = (f"not completed (status: {j['status']})" if j
                       else "not run")
            problems.append(f"{job} ({why})")
        verdict = ("SMOKE PASS" if not problems
                   else "SMOKE FAIL: " + "; ".join(problems))
        lines.extend(["", f"**{verdict}**"])

    out = os.path.join(rd, "SUMMARY.md")
    with open(rel(out), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out}")
    if verdict is not None:
        print(verdict)
    return 0


def _per_system_unparsed(csv_path):
    import pandas as pd
    try:
        df = pd.read_csv(rel(csv_path))
        jc = [c for c in df.columns if c.startswith("q")]
        nan = df[df[jc].isna().all(axis=1)].groupby("system").size()
        return {str(k): int(v) for k, v in nan.items()}
    except Exception:
        return {}


# ── emergency cleanup ────────────────────────────────────────────────────────

def cmd_clean_submissions(args):
    subm_dir = rel("clpsych2025/evaluation/submissions_dev")
    removed = []
    for prefix in args.prefixes.split(","):
        prefix = prefix.strip()
        if not prefix:
            continue
        for name in os.listdir(subm_dir):
            if name.startswith(prefix):
                os.remove(os.path.join(subm_dir, name))
                removed.append(name)
    listing = sorted(os.listdir(subm_dir))
    print(f"removed {len(removed)} staged file(s): {removed}")
    print(f"submissions_dev now has {len(listing)} file(s): {listing}")
    return 0


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preflight")

    sp = sub.add_parser("ollama_setup")
    sp.add_argument("--report", required=True,
                    help="path for the setup report JSON (run dir)")

    sp = sub.add_parser("verify_model")
    sp.add_argument("--tag", required=True)

    sp = sub.add_parser("job_a")
    sp.add_argument("--run_dir", required=True)
    sp.add_argument("--smoke", action="store_true")

    sp = sub.add_parser("job_b_score")
    sp.add_argument("--run_dir", required=True)
    sp.add_argument("--gen_json", required=True)
    sp.add_argument("--runtime_s", type=float, default=0.0)
    sp.add_argument("--smoke", action="store_true")

    sp = sub.add_parser("verify_conditions")
    sp.add_argument("--gen_dir", required=True)
    sp.add_argument("--expected", type=int, default=199)
    sp.add_argument("--out_json", default=None)

    sp = sub.add_parser("completed_conditions")
    sp.add_argument("--gen_dir", required=True)

    sp = sub.add_parser("verify_judge_csv")
    sp.add_argument("--path", required=True)
    sp.add_argument("--expected", type=int, default=160)
    sp.add_argument("--per_system", type=int, default=40)
    sp.add_argument("--n_systems", type=int, default=4)

    sp = sub.add_parser("job_f")
    sp.add_argument("--run_dir", required=True)
    sp.add_argument("--smoke", action="store_true")

    sp = sub.add_parser("hashcheck_annotation")
    sp.add_argument("--run_dir", required=True)

    sp = sub.add_parser("judge_settings_check")
    sp.add_argument("--run_dir", required=True)

    sp = sub.add_parser("summary")
    sp.add_argument("--run_dir", required=True)
    sp.add_argument("--marker_suffix", default=".done",
                    help="'.done' (full run) or '.smoke_done' (smoke run); "
                         "drives the done/not-run lines and the SMOKE verdict")

    sp = sub.add_parser("confirm_gpu")
    sp.add_argument("--tag", required=True,
                    help="ollama model tag to test-load")
    sp.add_argument("--gpu", required=True,
                    help="assigned PHYSICAL gpu index (CUDA_VISIBLE_DEVICES)")
    sp.add_argument("--server_pid", type=int, required=True,
                    help="pid of OUR ollama server (from pids/ollama_*.pid)")
    sp.add_argument("--min_mb", type=float, default=4000,
                    help="minimum GPU memory the model must hold on the "
                         "assigned GPU")

    sp = sub.add_parser("clean_submissions")
    sp.add_argument("--prefixes", default="gprA_,gprB_,gprC_,gprF_")

    args = p.parse_args()
    fn = {"preflight": cmd_preflight,
          "ollama_setup": cmd_ollama_setup,
          "verify_model": cmd_verify_model,
          "confirm_gpu": cmd_confirm_gpu,
          "job_a": cmd_job_a,
          "job_b_score": cmd_job_b_score,
          "verify_conditions": cmd_verify_conditions,
          "completed_conditions": cmd_completed_conditions,
          "verify_judge_csv": cmd_verify_judge_csv,
          "job_f": cmd_job_f,
          "hashcheck_annotation": cmd_hashcheck_annotation,
          "judge_settings_check": cmd_judge_settings_check,
          "summary": cmd_summary,
          "clean_submissions": cmd_clean_submissions}[args.cmd]
    sys.exit(fn(args))


if __name__ == "__main__":
    main()
