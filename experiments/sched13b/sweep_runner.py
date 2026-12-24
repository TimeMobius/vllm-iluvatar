#!/usr/bin/env python3
"""Server-per-variant orchestrator for the 13B TP1 scheduling/config study.

Runs INSIDE the ilu-dev container (GPU4, port 8204).  For each variant in a
JSON batch file:
  * launch `vllm serve` (Model Runner V2 by default) with the variant config,
  * wait for /health, parse startup metrics from the server log,
  * run the requested benchmark suite (bench2.py / prefix_bench.py),
  * shut the server down (process group), save meta + per-bench JSON.

Usage:
  python3 sweep_runner.py --batch /path/to/phase1.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

EXP = Path("/mnt/data/Codes/experiments/sched13b")
LOGS = Path("/mnt/data/Codes/logs")
BENCH2 = str(EXP / "bench2.py")
PREFIX_BENCH = str(EXP / "prefix_bench.py")
CHECK_OUT = str(EXP / "check_outputs.py")
MIXED = str(EXP / "mixed_bench.py")
PROMPTS = EXP / "prompts"
MODEL = "/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
MODEL_NAME = "xiaoke-5-13b"
HOST = "127.0.0.1"
PORT = 8204
BASE_URL = f"http://{HOST}:{PORT}"
COREX_WORKTREE = "/mnt/data/Codes/worktrees/sched13b"

SERVER_PGID: int | None = None
SERVER_PROC: subprocess.Popen | None = None


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def health(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(BASE_URL + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def stop_server(grace: float = 20.0) -> None:
    global SERVER_PGID, SERVER_PROC
    if SERVER_PGID is not None:
        try:
            os.killpg(SERVER_PGID, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.time() + grace
        while time.time() < deadline:
            try:
                os.killpg(SERVER_PGID, 0)
            except ProcessLookupError:
                break
            time.sleep(0.5)
        else:
            try:
                os.killpg(SERVER_PGID, signal.SIGKILL)
            except ProcessLookupError:
                pass
            time.sleep(1.0)
    if SERVER_PROC is not None:
        try:
            SERVER_PROC.wait(timeout=5)
        except Exception:
            pass
    SERVER_PGID = None
    SERVER_PROC = None
    for _ in range(30):
        if not health(0.5):
            return
        time.sleep(1.0)


def _handle_sigterm(signum, frame):  # noqa: ARG001
    log(f"got signal {signum}, stopping server")
    stop_server(grace=5.0)
    sys.exit(1)


def build_server_cmd(variant: dict) -> tuple[list[str], dict]:
    env = os.environ.copy()
    env["PYTHONPATH"] = variant.get("pythonpath", COREX_WORKTREE)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    env.update({k: str(v) for k, v in (variant.get("env") or {}).items()})

    frontend = variant.get("frontend", "plugin")
    args = [
        "vllm", "serve", variant.get("model_path", MODEL),
        "--served-model-name", variant.get("model_name", MODEL_NAME),
        "--host", HOST,
        "--port", str(PORT),
        "--dtype", "bfloat16",
        "--tensor-parallel-size", str(variant.get("tp", 1)),
    ]
    if frontend == "plugin":
        args += [
            "--tokenizer-mode", "rwkv",
            "--reasoning-parser", "rwkv",
            "--tool-call-parser", "rwkv",
            "--enable-auto-tool-choice",
        ]
    elif frontend == "plugin_notools":
        args += ["--tokenizer-mode", "rwkv", "--reasoning-parser", "rwkv"]
    elif frontend == "plugin_min":
        args += ["--tokenizer-mode", "rwkv"]
    elif frontend == "checkpoint":
        args += ["--trust-remote-code"]
    else:
        raise ValueError(f"unknown frontend {frontend}")

    args += [
        "--max-model-len", str(variant.get("max_model_len", 32768)),
        "--max-num-seqs", str(variant.get("max_num_seqs", 16)),
        "--max-num-batched-tokens", str(variant.get("max_num_batched_tokens", 2048)),
        "--gpu-memory-utilization", str(variant.get("gpu_memory_utilization", 0.90)),
    ]
    prefix = variant.get("prefix_caching", "align")
    if prefix in (True, "align", "1", 1):
        args += ["--enable-prefix-caching", "--mamba-cache-mode", "align"]
    elif prefix in (False, "none", "0", 0):
        args += ["--no-enable-prefix-caching", "--mamba-cache-mode", "none"]
    elif prefix == "align_noflag":
        args += ["--enable-prefix-caching"]
    elif prefix == "skip":
        pass
    else:
        raise ValueError(f"unknown prefix_caching {prefix}")

    if variant.get("enforce_eager"):
        args += ["--enforce-eager"]
    args += [str(a) for a in variant.get("extra_args", [])]
    return args, env


def parse_server_log(text: str) -> dict:
    meta = {}
    m = re.search(r"Model loading took ([0-9.]+) GiB and ([0-9.]+) seconds", text)
    if m:
        meta["model_gib"] = float(m.group(1))
        meta["model_load_s"] = float(m.group(2))
    m = re.search(r"Available KV cache memory: ([0-9.]+) GiB", text)
    if m:
        meta["available_kv_gib"] = float(m.group(1))
    m = re.search(r"GPU KV cache size: ([0-9,]+) tokens", text)
    if m:
        meta["gpu_kv_tokens"] = int(m.group(1).replace(",", ""))
    m = re.search(
        r"Maximum concurrency for ([0-9,]+) tokens per request: ([0-9.]+)x", text
    )
    if m:
        meta["max_concurrency"] = float(m.group(2))
    m = re.search(r"Graph capturing finished in ([0-9.]+) secs", text)
    if m:
        meta["graph_capture_s"] = float(m.group(1))
    m = re.search(r"init engine .* took ([0-9.]+) s", text)
    if m:
        meta["init_engine_s"] = float(m.group(1))
    m = re.search(r"enforce_eager=(\w+)", text)
    if m:
        meta["enforce_eager"] = m.group(1)
    m = re.search(r"enable_prefix_caching=(\w+)", text)
    if m:
        meta["enable_prefix_caching"] = m.group(1)
    m = re.search(r"enable_chunked_prefill=(\w+)", text)
    if m:
        meta["enable_chunked_prefill"] = m.group(1)
    m = re.search(r"'cudagraph_mode': <CUDAGraphMode\.([A-Z_]+)", text)
    if m:
        meta["cudagraph_mode"] = m.group(1)
    m = re.search(r"'cudagraph_capture_sizes': \[([^\]]*)\]", text)
    if m:
        sizes = m.group(1).strip()
        meta["cudagraph_capture_sizes"] = (
            [int(x) for x in sizes.split(",") if x.strip()] if sizes else []
        )
    m = re.search(r"max_num_seqs=(\d+)", text)
    if m:
        meta["max_num_seqs"] = int(m.group(1))
    m = re.search(r"Using V(\d) Model Runner", text)
    if m:
        meta["runner"] = f"V{m.group(1)}"
    hits = re.findall(
        r"Prefix cache hit rate: ([0-9.]+)%", text
    )
    if hits:
        meta["last_prefix_hit_pct"] = float(hits[-1])
    usage = re.findall(r"GPU KV cache usage: ([0-9.]+)%", text)
    if usage:
        meta["last_kv_usage_pct"] = float(usage[-1])
    kw = re.findall(r"WARNING[^\n]*", text)
    meta["warning_lines"] = len(kw)
    meta["warning_samples"] = [w for w in kw if "falling back" in w or "OOM" in w][:5]
    relevant_errors = [
        ln for ln in text.splitlines()
        if " ERROR " in ln
        and "[__init__.py:102]" not in ln
        and "OOT module" not in ln
        and "ModuleNotFoundError" not in ln
        and "ILU: failed to import" not in ln
    ]
    meta["error_lines"] = len(relevant_errors)
    meta["error_samples"] = relevant_errors[:8]
    meta["enginecore_failed"] = "EngineCore failed to start" in text or "EngineDeadError" in text
    return meta


def run_cmd(cmd: list[str], logfile: Path, timeout: float = 1800.0) -> int:
    with logfile.open("w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode


def bench_specs(variant: dict) -> list[dict]:
    specs = []
    for name in variant.get("benches", ["std32"]):
        if name == "std32":
            specs.append(
                {
                    "name": "std32",
                    "levels": [(1, 8), (2, 8), (4, 8), (8, 16), (16, 16), (32, 32)],
                    "max_tokens": 32,
                }
            )
        elif name == "std64":
            specs.append(
                {
                    "name": "std64",
                    "levels": [(1, 4), (2, 8), (4, 8), (8, 16), (16, 16), (32, 32)],
                    "max_tokens": 64,
                }
            )
        elif name == "c1_128":
            specs.append({"name": "c1_128", "levels": [(1, 2)], "max_tokens": 128})
        elif name == "c1_256":
            specs.append({"name": "c1_256", "levels": [(1, 2)], "max_tokens": 256})
        elif name == "tp64":
            specs.append(
                {
                    "name": "tp64",
                    "levels": [(1, 8), (2, 8), (4, 8), (8, 16), (16, 16), (24, 24), (32, 32)],
                    "max_tokens": 64,
                }
            )
        elif name == "tp32":
            specs.append(
                {
                    "name": "tp32",
                    "levels": [(1, 8), (2, 8), (4, 8), (8, 16), (16, 16), (24, 24), (32, 32)],
                    "max_tokens": 32,
                }
            )
        elif name == "tp256":
            specs.append(
                {
                    "name": "tp256",
                    "levels": [(1, 2), (2, 4), (4, 8), (8, 16), (16, 16), (24, 24), (32, 32)],
                    "max_tokens": 256,
                }
            )
        elif name == "tp128":
            specs.append(
                {
                    "name": "tp128",
                    "levels": [(1, 4), (2, 8), (4, 8), (8, 16), (16, 16), (24, 24), (32, 32)],
                    "max_tokens": 128,
                }
            )
        elif name == "tail64":
            specs.append(
                {
                    "name": "tail64",
                    "levels": [(8, 32), (16, 64), (24, 48), (32, 64)],
                    "max_tokens": 64,
                }
            )
        elif name == "pad64":
            specs.append(
                {
                    "name": "pad64",
                    "levels": [(1, 4), (2, 8), (4, 8), (6, 12), (8, 16), (12, 12),
                               (16, 16), (20, 20), (24, 24), (32, 32)],
                    "max_tokens": 64,
                }
            )
        elif name == "c1_32":
            specs.append({"name": "c1_32", "levels": [(1, 8)], "max_tokens": 32})
        elif name == "levels":
            specs.append(
                {
                    "name": "levels",
                    "levels": [
                        tuple(x) for x in variant.get(
                            "levels", [[1, 8], [2, 8], [4, 8], [8, 16], [16, 16], [32, 32]]
                        )
                    ],
                    "max_tokens": variant.get("bench_max_tokens", 32),
                }
            )
        elif name == "long":
            specs.append(
                {
                    "name": "long",
                    "prompt_chars": variant.get(
                        "long_prompt_chars", [4000, 8000, 16000]
                    ),
                }
            )
        elif name == "prefix":
            specs.append({"name": "prefix"})
        elif name in ("ex194", "ex1024"):
            T = 194 if name == "ex194" else 1024
            specs.append(
                {
                    "name": name,
                    "prompt_file": str(PROMPTS / f"bench_{T}.txt"),
                    "levels": variant.get(
                        "ex_levels", [(1, 8), (2, 8), (4, 8), (8, 16), (16, 16), (32, 32)]
                    ),
                    "max_tokens": variant.get("ex_max_tokens", 32),
                }
            )
        elif name == "targets":
            specs.append(
                {
                    "name": "targets",
                    "targets": variant.get(
                        "target_tokens", [194, 1024, 2520, 4096, 8192]
                    ),
                    "max_tokens": variant.get("target_max_tokens", 32),
                }
            )
        elif name in ("outputs", "outputs_long", "mixed"):
            specs.append({"name": name})
        elif name == "prefix_targets":
            specs.append(
                {
                    "name": "prefix_targets",
                    "targets": variant.get(
                        "prefix_target_tokens", [2520, 8192]
                    ),
                }
            )
        else:
            raise ValueError(f"unknown bench {name}")
    return specs


def run_benches(variant: dict, tag: str, outdir: Path, result: dict) -> None:
    url = BASE_URL
    nonce_base = f"{tag}-{int(time.time())}"
    mname = variant.get("model_name", MODEL_NAME)
    summary = []
    for spec in bench_specs(variant):
        if spec["name"] == "long":
            for chars in spec["prompt_chars"]:
                out = outdir / f"long_{chars}.json"
                cmd = [
                    "python3", BENCH2,
                    "--url", url, "--model", mname,
                    "--levels", "1:1",
                    "--max-tokens", "32",
                    "--prompt-length", str(chars),
                    "--unique-mode", "prefix",
                    "--tag-style", "short", "--tag-nonce", "888888",
                    "--nonce", f"{nonce_base}-L{chars}",
                    "--warmup", "--timeout", "900",
                    "--save", str(out),
                ]
                rc = run_cmd(cmd, outdir / f"long_{chars}.log", timeout=1200)
                entry = {"bench": "long", "chars": chars, "rc": rc, "file": str(out)}
                if out.is_file():
                    lv = json.loads(out.read_text())["levels"][0]
                    entry.update(
                        {
                            "prompt_tokens": lv["prompt_tokens"],
                            "ttft_mean": lv["ttft_mean"],
                            "ttft_p95": lv["ttft_p95"],
                            "tpot_mean": lv["tpot_mean"],
                            "output_tps": lv["output_tps"],
                            "ok": lv["ok"],
                            "failed": lv["failed"],
                        }
                    )
                summary.append(entry)
                log(f"  long chars={chars}: {entry}")
            continue
        if spec["name"] == "prefix":
            for chars in variant.get(
                "prefix_chars_list", [variant.get("prefix_chars", 4000)]
            ):
                suffix = f"_{chars}" if len(variant.get("prefix_chars_list", [])) > 1 else ""
                out = outdir / f"prefix{suffix}.json"
                cmd = [
                    "python3", PREFIX_BENCH,
                    "--url", url, "--model", mname,
                    "--prefix-chars", str(chars),
                    "--max-tokens", str(variant.get("prefix_max_tokens", 32)),
                    "--nonce", nonce_base,
                    "--save", str(out),
                ]
                if variant.get("prefix_metrics"):
                    cmd += ["--metrics", "--settle", str(variant.get("prefix_settle", 1.3))]
                rc = run_cmd(cmd, outdir / f"prefix{suffix}.log", timeout=1200)
                entry = {"bench": "prefix", "chars": chars, "rc": rc, "file": str(out)}
                if out.is_file():
                    data = json.loads(out.read_text())
                    entry["cases"] = {
                        r["case"]: {
                            "ok": r["ok"],
                            "ttft": r.get("ttft"),
                            "prompt_tokens": r.get("prompt_tokens"),
                            "metrics_delta": r.get("metrics_delta"),
                        }
                        for r in data["results"]
                    }
                summary.append(entry)
                log(f"  prefix chars={chars}: {entry}")
            continue
        if spec["name"] == "mixed":
            out = outdir / "mixed.json"
            cmd = [
                "python3", MIXED,
                "--url", url, "--model", mname,
                "--long-file", str(PROMPTS / f"bench_{variant.get('mixed_long_tokens', 8192)}.txt"),
                "--short-file", str(PROMPTS / f"bench_{variant.get('mixed_short_tokens', 194)}.txt"),
                "--n-short", str(variant.get("mixed_n_short", 4)),
                "--delay", str(variant.get("mixed_delay", 0.05)),
                "--trials", str(variant.get("mixed_trials", 2)),
                "--max-tokens", "32", "--long-max-tokens", "8",
                "--save", str(out),
            ]
            rc = run_cmd(cmd, outdir / "mixed.log", timeout=1200)
            entry = {"bench": "mixed", "rc": rc, "file": str(out)}
            if out.is_file():
                data = json.loads(out.read_text())
                entry["trials"] = [
                    {"long_ttft": t["long"].get("ttft"),
                     "long_ptok": t["long"].get("prompt_tokens"),
                     "short_ttft": [r.get("ttft") for r in t["short"]],
                     "short_ttft_mean": t.get("short_ttft_mean"),
                     "short_ttft_max": t.get("short_ttft_max"),
                     "long_ok": t["long"].get("ok"),
                     "short_ok": sum(1 for r in t["short"] if r.get("ok"))}
                    for t in data.get("trials", [])
                ]
            summary.append(entry)
            log(f"  mixed: {entry}")
            continue
        if spec["name"] in ("outputs", "outputs_long"):
            out = outdir / f"{spec['name']}.json"
            if spec["name"] == "outputs":
                pfiles = [str(PROMPTS / f"prefix_{t}.txt") for t in (194, 1024, 2520)]
                conc, nreq, mt = 32, 32, 32
            else:
                pfiles = [str(PROMPTS / f"prefix_{t}.txt") for t in (4096, 8192)]
                conc, nreq, mt = 4, 4, 16
            cmd = [
                "python3", CHECK_OUT,
                "--url", url, "--model", mname,
                "--prompt-files", *pfiles,
                "--concurrency", str(conc),
                "--num-requests", str(nreq),
                "--max-tokens", str(mt),
                "--save", str(out),
            ]
            rc = run_cmd(cmd, outdir / f"{spec['name']}.log", timeout=1800)
            entry = {"bench": spec["name"], "rc": rc, "file": str(out)}
            if out.is_file():
                data = json.loads(out.read_text())
                entry["cases"] = [
                    {"prompt": r["prompt_file"], "match": r["match"],
                     "batch_ok": r["batch_ok"], "batch_failed": r["batch_failed"],
                     "match_count": r["hash_match_count"],
                     "batch_hashes": len(r["batch_hashes"])}
                    for r in data["results"]
                ]
            summary.append(entry)
            log(f"  {spec['name']}: {entry}")
            continue
        if spec["name"] == "targets":
            tag_nonce = "333333"
            for T in spec["targets"]:
                out = outdir / f"target_{T}.json"
                prompt_file = str(PROMPTS / f"bench_{T}.txt")
                cmd = [
                    "python3", BENCH2,
                    "--url", url, "--model", mname,
                    "--levels", "1:1",
                    "--max-tokens", str(spec["max_tokens"]),
                    "--prompt-file", prompt_file,
                    "--unique-mode", "prefix",
                    "--tag-style", "short", "--tag-nonce", tag_nonce,
                    "--nonce", f"{nonce_base}-T{T}",
                    "--warmup", "--timeout", "1200",
                    "--save", str(out),
                ]
                rc = run_cmd(cmd, outdir / f"target_{T}.log", timeout=1800)
                entry = {"bench": "targets", "target": T, "rc": rc, "file": str(out)}
                if out.is_file():
                    lv = json.loads(out.read_text())["levels"][0]
                    entry.update(
                        {
                            "prompt_tokens": lv["prompt_tokens"],
                            "ttft_mean": lv["ttft_mean"],
                            "ttft_p95": lv["ttft_p95"],
                            "tpot_mean": lv["tpot_mean"],
                            "output_tps": lv["output_tps"],
                            "ok": lv["ok"],
                            "failed": lv["failed"],
                        }
                    )
                summary.append(entry)
                log(f"  target {T}: {entry}")
            continue
        if spec["name"] == "prefix_targets":
            for T in spec["targets"]:
                out = outdir / f"prefix_{T}.json"
                cmd = [
                    "python3", PREFIX_BENCH,
                    "--url", url, "--model", mname,
                    "--prompt-file", str(PROMPTS / f"prefix_{T}.txt"),
                    "--warm-file", str(PROMPTS / f"prefix_warm_{T}.txt"),
                    "--miss-file", str(PROMPTS / f"prefix_miss_{T}.txt"),
                    "--max-tokens", str(variant.get("prefix_max_tokens", 32)),
                    "--nonce", f"{nonce_base}-P{T}",
                    "--save", str(out),
                ]
                if variant.get("prefix_metrics"):
                    cmd += ["--metrics", "--settle", str(variant.get("prefix_settle", 1.3))]
                rc = run_cmd(cmd, outdir / f"prefix_{T}.log", timeout=1800)
                entry = {"bench": "prefix_targets", "target": T, "rc": rc, "file": str(out)}
                if out.is_file():
                    data = json.loads(out.read_text())
                    entry["cases"] = {
                        r["case"]: {
                            "ok": r["ok"],
                            "ttft": r.get("ttft"),
                            "prompt_tokens": r.get("prompt_tokens"),
                            "metrics_delta": r.get("metrics_delta"),
                        }
                        for r in data["results"]
                    }
                summary.append(entry)
                log(f"  prefix_targets {T}: {entry}")
            continue
        if spec.get("prompt_file"):
            levels_arg = ",".join(f"{c}:{n}" for c, n in spec["levels"])
            out = outdir / f"{spec['name']}.json"
            tn = {"ex194": "121212", "ex1024": "131313"}.get(spec["name"], "141414")
            cmd = [
                "python3", BENCH2,
                "--url", url, "--model", mname,
                "--levels", levels_arg,
                "--max-tokens", str(spec["max_tokens"]),
                "--prompt-file", spec["prompt_file"],
                "--timeout", "1200",
                "--unique-mode", "prefix",
                "--tag-style", "short", "--tag-nonce", tn,
                "--nonce", f"{nonce_base}-{spec['name']}",
                "--warmup",
                "--save", str(out),
            ]
            rc = run_cmd(cmd, outdir / f"{spec['name']}.log", timeout=2400)
            if out.is_file():
                data = json.loads(out.read_text())
                for lv in data["levels"]:
                    entry = {
                        "bench": spec["name"],
                        "concurrency": lv["concurrency"],
                        "num_requests": lv["num_requests"],
                        "max_tokens": spec["max_tokens"],
                        "rc": rc,
                        "file": str(out),
                        "ok": lv["ok"],
                        "failed": lv["failed"],
                        "prompt_tokens": lv["prompt_tokens"],
                        "ttft_mean": lv["ttft_mean"],
                        "ttft_p95": lv["ttft_p95"],
                        "tpot_mean": lv["tpot_mean"],
                        "tpot_p95": lv["tpot_p95"],
                        "latency_mean": lv["latency_mean"],
                        "latency_p95": lv["latency_p95"],
                        "output_tps": lv["output_tps"],
                        "wall_s": lv["wall_s"],
                    }
                    summary.append(entry)
                    log(
                        f"  {spec['name']} C{lv['concurrency']}: "
                        f"TTFT={lv['ttft_mean']:.3f}s p95={lv['ttft_p95']:.3f}s "
                        f"TPOT={(lv['tpot_mean'] or 0)*1000:.2f}ms "
                        f"tps={lv['output_tps']:.1f} ok={lv['ok']}/{lv['num_requests']} ptok={lv['prompt_tokens']}"
                    )
            else:
                summary.append({"bench": spec["name"], "rc": rc, "file": str(out), "failed_to_save": True})
                log(f"  {spec['name']} FAILED rc={rc}")
            continue
        levels_arg = ",".join(f"{c}:{n}" for c, n in spec["levels"])
        out = outdir / f"{spec['name']}.json"
        tag_nonces = {
            "std32": "111111", "std64": "111112", "c1_128": "222222",
            "c1_256": "222223", "c1_32": "999999", "tp64": "444444",
            "tp32": "444445", "pad64": "666666", "levels": "777777",
            "tp256": "454545", "tp128": "474747", "tail64": "464646",
        }
        cmd = [
            "python3", BENCH2,
            "--url", url, "--model", mname,
            "--levels", levels_arg,
            "--max-tokens", str(spec["max_tokens"]),
            "--timeout", "900",
            "--unique-mode", "prefix",
            "--tag-style", "short",
            "--tag-nonce", tag_nonces.get(spec["name"], "555555"),
            "--nonce", f"{nonce_base}-{spec['name']}",
            "--warmup",
            "--save", str(out),
        ]
        rc = run_cmd(cmd, outdir / f"{spec['name']}.log", timeout=2400)
        if out.is_file():
            data = json.loads(out.read_text())
            for lv in data["levels"]:
                entry = {
                    "bench": spec["name"],
                    "concurrency": lv["concurrency"],
                    "num_requests": lv["num_requests"],
                    "max_tokens": spec["max_tokens"],
                    "rc": rc,
                    "file": str(out),
                    "ok": lv["ok"],
                    "failed": lv["failed"],
                    "prompt_tokens": lv["prompt_tokens"],
                    "ttft_mean": lv["ttft_mean"],
                    "ttft_p95": lv["ttft_p95"],
                    "tpot_mean": lv["tpot_mean"],
                    "tpot_p95": lv["tpot_p95"],
                    "latency_mean": lv["latency_mean"],
                    "latency_p95": lv["latency_p95"],
                    "output_tps": lv["output_tps"],
                    "wall_s": lv["wall_s"],
                }
                summary.append(entry)
                log(
                    f"  {spec['name']} C{lv['concurrency']}: "
                    f"TTFT={lv['ttft_mean']:.3f}s p95={lv['ttft_p95']:.3f}s "
                    f"TPOT={(lv['tpot_mean'] or 0)*1000:.2f}ms p95={(lv['tpot_p95'] or 0)*1000:.2f}ms "
                    f"tps={lv['output_tps']:.1f} ok={lv['ok']}/{lv['num_requests']}"
                )
        else:
            summary.append({"bench": spec["name"], "rc": rc, "file": str(out), "failed_to_save": True})
            log(f"  {spec['name']} FAILED rc={rc}")
    result["bench_summary"] = summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--only", default="", help="comma separated tags")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, _handle_sigterm)

    batch = json.loads(Path(args.batch).read_text())
    batch_name = batch.get("batch", Path(args.batch).stem)
    only = {x for x in args.only.split(",") if x}
    outroot = EXP / "results"
    outroot.mkdir(parents=True, exist_ok=True)
    log(f"batch {batch_name}: {len(batch['variants'])} variants, pid={os.getpid()}")

    probe = subprocess.run(
        ["python3", "-c",
         "import vllm_iluvatar, torch; print('ilu', vllm_iluvatar.__file__); "
         "print('torch', torch.__version__); print('dev', torch.cuda.get_device_name(0))"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": COREX_WORKTREE},
    )
    log("probe: " + (probe.stdout.strip().replace("\n", " | ")) + " " + probe.stderr.strip()[-300:])
    if health(1.0):
        log("ERROR: port 8204 already serving; refusing to start")
        return 2

    for variant in batch["variants"]:
        tag = variant["tag"]
        if only and tag not in only:
            continue
        outdir = outroot / tag
        outdir.mkdir(parents=True, exist_ok=True)
        log(f"=== variant {tag}: {variant.get('desc', '')}")
        result = {
            "tag": tag,
            "batch": batch_name,
            "desc": variant.get("desc", ""),
            "variant": variant,
            "started_at": now_iso(),
        }
        cmd, env = build_server_cmd(variant)
        result["cmd"] = cmd
        result["env_overrides"] = {
            k: env[k]
            for k in ("VLLM_USE_V2_MODEL_RUNNER",)
            if k in env
        }
        for k in sorted(variant.get("env") or {}):
            result["env_overrides"][k] = env.get(k)
        logfile = LOGS / f"sched13b_{tag}.log"
        global SERVER_PGID, SERVER_PROC
        with logfile.open("w") as f:
            t0 = time.time()
            SERVER_PROC = subprocess.Popen(
                cmd, env=env, cwd="/mnt/data/Codes/vllm-iluvatar",
                stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
            )
            SERVER_PGID = os.getpgid(SERVER_PROC.pid)
            result["server_pid"] = SERVER_PROC.pid
            result["logfile"] = str(logfile)
            healthy = False
            deadline = time.time() + 900
            while time.time() < deadline:
                if SERVER_PROC.poll() is not None:
                    break
                if health(2.0):
                    healthy = True
                    break
                time.sleep(2.0)
            result["startup_wall_s"] = round(time.time() - t0, 2)
            log(f"  server healthy={healthy} startup={result['startup_wall_s']}s")
            if healthy:
                time.sleep(2.0)
                result["startup"] = parse_server_log(logfile.read_text(errors="ignore"))
                result["status"] = "running"
                try:
                    run_benches(variant, tag, outdir, result)
                except Exception as exc:  # noqa: BLE001
                    result["bench_error"] = f"{type(exc).__name__}: {exc}"
                    log(f"  bench error: {result['bench_error']}")
            else:
                result["status"] = "startup_failed"
                log(f"  server exited rc={SERVER_PROC.poll()}")
            result["final"] = parse_server_log(logfile.read_text(errors="ignore"))
            stop_server()
            result["finished_at"] = now_iso()
        (outdir / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        log(
            f"=== done {tag}: status={result.get('status')} "
            f"load={result.get('startup', {}).get('model_load_s')}s "
            f"kv={result.get('startup', {}).get('available_kv_gib')}GiB "
            f"conc={result.get('startup', {}).get('max_concurrency')} "
            f"errors={result.get('final', {}).get('error_lines')}"
        )
    (outroot / f"{batch_name}.done").write_text(now_iso() + "\n")
    log(f"batch {batch_name} complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
