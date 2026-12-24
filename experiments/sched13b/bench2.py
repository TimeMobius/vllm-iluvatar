#!/usr/bin/env python3
"""Streaming benchmark for an OpenAI-compatible vLLM server (13B study).

Based on /mnt/data/Codes/benchmarks/bench_rwkv7.py (same SSE parsing / TTFT /
TPOT definitions) with two important changes:

  * ``--unique-mode prefix`` places the unique run/request tag at the START of
    the user content, so prefix caching cannot hit the shared benchmark prompt.
    (bench_rwkv7.py only appends the tag, which still leaves the base prompt
    cached and inflates TTFT when prefix caching is on.)
  * ``--levels C:N,...`` gives per-concurrency request counts and reports
    mean/p50/p95/p99 latency stats.

Defaults mirror the lead's baseline: prompt ~193 tokens, 32 output tokens,
temperature=0, stream=True.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import asdict, dataclass

import aiohttp

DEFAULT_PROMPT = (
    "你是一个严谨的中文助手。请阅读下面的材料并回答问题。\n"
    "材料：小可模型是一套面向中文场景的大语言模型，采用 RWKV7 纯循环架构，"
    "不使用传统注意力 KV cache，而是维护每层的循环状态和 token shift 状态。"
    "推理引擎需要为每个请求单独维护这些状态，并支持批量调度与多轮对话。\n"
    "问题：请用三句话总结上述材料。"
)

CHUNK = (
    "材料：小可模型采用 RWKV7 架构，状态在层间逐 token 递推，"
    "推理时每个请求维护自己的循环状态，不依赖常见注意力 KV cache。"
)


@dataclass
class Result:
    ok: bool
    status: int
    ttft: float | None
    latency: float
    completion_tokens: int
    prompt_tokens: int
    tpot: float | None
    error: str | None = None


def make_prompt(min_chars: int | None) -> str:
    if not min_chars:
        return DEFAULT_PROMPT
    reps = max(1, (min_chars + len(CHUNK) - 1) // len(CHUNK))
    return CHUNK * reps


async def one_request(session, url, model, messages, max_tokens, timeout) -> Result:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None
    completion_tokens = 0
    prompt_tokens = 0
    status = 0
    try:
        async with session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)
        ) as resp:
            status = resp.status
            if resp.status != 200:
                text = await resp.text()
                return Result(False, status, None, time.perf_counter() - t0, 0, 0, None, text[:500])
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage") or {}
                if usage:
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                for choice in obj.get("choices") or []:
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content")
                    if content not in (None, "") or reasoning not in (None, ""):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                    if obj.get("choices") and not completion_tokens:
                        if content or reasoning:
                            completion_tokens += 1
    except Exception as exc:  # noqa: BLE001
        return Result(False, 0, None, time.perf_counter() - t0, 0, 0, None, f"{type(exc).__name__}: {exc}")
    latency = time.perf_counter() - t0
    tpot = None
    if completion_tokens > 1 and ttft is not None:
        tpot = max(latency - ttft, 0.0) / (completion_tokens - 1)
    return Result(True, status, ttft, latency, completion_tokens, prompt_tokens, tpot)


def content_for(args, prompt, idx, run_tag, concurrency):
    if args.tag_style == "short":
        tag = f"[{args.tag_nonce}{run_tag[0]}{concurrency:02d}{idx:02d}]"
    else:
        tag = f"（{run_tag} {args.nonce} 请求编号：{idx}）"
    if args.unique_mode == "prefix":
        return tag + "\n" + prompt
    if args.unique_mode == "suffix":
        return prompt + "\n" + tag
    if args.unique_mode == "both":
        return tag + "\n" + prompt + "\n" + tag
    return prompt


def pct(values, q):
    if not values:
        return None
    vals = sorted(values)
    k = max(0, min(len(vals) - 1, int(round((q / 100.0) * (len(vals) - 1)))))
    return vals[k]


async def run_level(args, concurrency, num_requests, prompt, max_tokens, run_tag):
    url = args.url.rstrip("/") + "/v1/chat/completions"
    connector = aiohttp.TCPConnector(limit=concurrency + 4)
    async with aiohttp.ClientSession(connector=connector) as session:
        sem = asyncio.Semaphore(concurrency)

        async def guarded(idx):
            async with sem:
                content = content_for(args, prompt, idx, run_tag, concurrency)
                return await one_request(
                    session, url, args.model,
                    [{"role": "user", "content": content}],
                    max_tokens, args.timeout,
                )

        wall0 = time.perf_counter()
        results = await asyncio.gather(*(guarded(i) for i in range(num_requests)))
        wall = time.perf_counter() - wall0
    ok = [r for r in results if r.ok]
    ttfts = [r.ttft for r in ok if r.ttft is not None]
    tpots = [r.tpot for r in ok if r.tpot is not None]
    lats = [r.latency for r in ok]
    summary = {
        "concurrency": concurrency,
        "num_requests": num_requests,
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "wall_s": wall,
        "prompt_tokens": ok[0].prompt_tokens if ok else 0,
        "completion_tokens_sum": sum(r.completion_tokens for r in ok),
        "output_tps": (sum(r.completion_tokens for r in ok) / wall if wall > 0 else 0.0),
        "ttft_mean": statistics.mean(ttfts) if ttfts else None,
        "ttft_p50": pct(ttfts, 50),
        "ttft_p95": pct(ttfts, 95),
        "latency_mean": statistics.mean(lats) if lats else None,
        "latency_p95": pct(lats, 95),
        "tpot_mean": statistics.mean(tpots) if tpots else None,
        "tpot_p50": pct(tpots, 50),
        "tpot_p95": pct(tpots, 95),
        "per_request": [asdict(r) for r in results],
    }
    return summary


async def main_async(args):
    if args.prompt_file:
        prompt = open(args.prompt_file, encoding="utf-8").read()
    else:
        prompt = make_prompt(args.prompt_length)
    results = []
    for level, nreq in args.levels:
        if args.warmup:
            await run_level(
                args, level, level, prompt, min(args.max_tokens, 6), "warmup"
            )
        summary = await run_level(args, level, nreq, prompt, args.max_tokens, "timed")
        results.append(summary)
        print(
            f"C={level} req={nreq} ok={summary['ok']}/{summary['num_requests']} "
            f"prompt_tok={summary['prompt_tokens']} "
            f"TTFT_mean={summary['ttft_mean']}s TTFT_p95={summary['ttft_p95']}s "
            f"TPOT_mean={summary['tpot_mean']}s TPOT_p95={summary['tpot_p95']}s "
            f"out_tps={summary['output_tps']:.2f} wall={summary['wall_s']:.2f}s"
        )
        for r in summary["per_request"]:
            if not r["ok"]:
                print("  FAIL", r["error"])
    if args.save:
        with open(args.save, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "model": args.model,
                    "url": args.url,
                    "max_tokens": args.max_tokens,
                    "prompt_length": args.prompt_length,
                    "unique_mode": args.unique_mode,
                    "tag_style": args.tag_style,
                    "tag_nonce": args.tag_nonce,
                    "prompt_file": args.prompt_file,
                    "nonce": args.nonce,
                    "levels": results,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        print("saved", args.save)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8204")
    p.add_argument("--model", default="xiaoke-5-13b")
    p.add_argument("--levels", default="1:4,2:8,4:8,8:16,16:16,32:32")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--prompt-length", type=int, default=0)
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--save", default="")
    p.add_argument("--unique-mode", choices=["none", "prefix", "suffix", "both"], default="prefix")
    p.add_argument("--nonce", default="bench")
    p.add_argument("--tag-style", choices=["long", "short"], default="long")
    p.add_argument("--tag-nonce", default="123456", help="6-digit tag nonce for short tags")
    p.add_argument("--prompt-file", default="", help="read prompt content from file")
    p.add_argument("--warmup", action="store_true")
    a = p.parse_args()
    if len(a.tag_nonce) != 6:
        p.error("--tag-nonce must be exactly 6 chars")
    raw_levels = a.levels
    a.levels = []
    for part in raw_levels.split(","):
        if not part:
            continue
        c, n = (part.split(":") + [""])[:2]
        a.levels.append((int(c), int(n) if n else int(c)))
    return a


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
