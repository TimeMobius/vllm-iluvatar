#!/usr/bin/env python3
"""Prefix-cache probe for the RWKV7 OpenAI server (13B study).

Sequential streaming requests over one session:
  warmup         : long prompt with an unrelated nonce (JIT / graph warmup)
  cold           : long unique prompt (cache miss)
  repeat         : identical prompt (full-prefix hit)
  repeat2        : identical prompt again
  shared_suffix  : same long prefix + a different short suffix
  shared_suffix2 : same long prefix + another short suffix
  shared_half    : different prompt sharing the first half of the prefix
  miss_same_len  : different prompt of the same length (cache miss)

The shared prefix ends with the nonce, so the prefix text is identical across
cold/repeat/shared_suffix*; suffixes differ.  Prints a compact table + JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
import urllib.request

import aiohttp

CHUNK = (
    "材料：小可模型采用 RWKV7 架构，状态在层间逐 token 递推，"
    "推理时每个请求维护自己的循环状态，不依赖常见注意力 KV cache。"
)


def scrape_metrics(base: str) -> dict:
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=3) as resp:
            text = resp.read().decode()
    except Exception:
        return {}
    out: dict[str, float] = {}
    keys = (
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
    )
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for key in keys:
            if line.startswith(key + "{"):
                try:
                    out[key] = out.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    return out


def make_prompt(chars: int, nonce: str) -> str:
    reps = max(1, (chars + len(CHUNK) - 1) // len(CHUNK))
    return CHUNK * reps + f"\n（前缀测试 {nonce}）"


async def one_request(session, url, model, content, max_tokens, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None
    completion_tokens = 0
    prompt_tokens = 0
    text = []
    status = 0
    try:
        async with session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)
        ) as resp:
            status = resp.status
            if resp.status != 200:
                body = await resp.text()
                return {
                    "ok": False, "status": status, "error": body[:500],
                    "ttft": None, "latency": time.perf_counter() - t0,
                }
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
                    c = delta.get("content")
                    r = delta.get("reasoning_content")
                    if c:
                        text.append(c)
                    if c not in (None, "") or r not in (None, ""):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False, "status": status,
            "error": f"{type(exc).__name__}: {exc}",
            "ttft": None, "latency": time.perf_counter() - t0,
        }
    latency = time.perf_counter() - t0
    tpot = None
    if completion_tokens > 1 and ttft is not None:
        tpot = max(latency - ttft, 0.0) / (completion_tokens - 1)
    return {
        "ok": True, "status": status, "ttft": ttft, "latency": latency,
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "tpot": tpot, "text": "".join(text)[:120],
        "text_sha1": hashlib.sha1("".join(text).encode("utf-8")).hexdigest(),
        "text_len": len("".join(text)),
    }


async def main_async(args):
    url = args.url.rstrip("/") + "/v1/chat/completions"
    nonce = args.nonce or f"pt-{int(time.time() * 1000)}"
    if args.prompt_file:
        prefix = open(args.prompt_file, encoding="utf-8").read()
        warm_text = (
            open(args.warm_file, encoding="utf-8").read()
            if args.warm_file else prefix
        )
        miss_text = (
            open(args.miss_file, encoding="utf-8").read()
            if args.miss_file else prefix
        )
        half = prefix[: max(1, len(prefix) // 2)]
        warm_half = warm_text[: max(1, len(warm_text) // 2)]
    else:
        prefix = make_prompt(args.prefix_chars, nonce)
        warm_text = make_prompt(args.prefix_chars, nonce + "-warmup")
        miss_text = make_prompt(args.prefix_chars, nonce + "-other")
        half = make_prompt(args.prefix_chars // 2, nonce + "-half")
        warm_half = make_prompt(args.prefix_chars // 2, nonce + "-warmhalf")
    suffix = "\n请用一句话回答：上述材料的核心观点是什么？"
    suffix2 = "\n请列出上述材料中提到的三个要点。"
    cases = [
        ("warmup", warm_text),
        ("cold", prefix),
        ("repeat", prefix),
        ("repeat2", prefix),
        ("shared_suffix", prefix + suffix),
        ("shared_suffix2", prefix + suffix2),
        ("warmup_half", warm_half),
        ("shared_half", half + "\n请用一句话回答：上述材料的核心观点是什么？"),
        ("miss_same_len", miss_text),
    ]
    results = []
    base = args.url.rstrip("/")
    if "/v1/" in base:
        base = base.split("/v1/")[0]
    async with aiohttp.ClientSession() as session:
        for name, content in cases:
            m0 = scrape_metrics(base) if args.metrics else {}
            r = await one_request(
                session, url, args.model, content, args.max_tokens, args.timeout
            )
            if args.metrics:
                time.sleep(args.settle)
                m1 = scrape_metrics(base)
                r["metrics_delta"] = {
                    k: round(m1.get(k, 0.0) - m0.get(k, 0.0), 1) for k in m1
                }
            r["case"] = name
            results.append(r)
            extra = ""
            if r.get("metrics_delta"):
                d = r["metrics_delta"]
                extra = (
                    f" hits={d.get('vllm:prefix_cache_hits_total')}"
                    f" queries={d.get('vllm:prefix_cache_queries_total')}"
                )
            print(
                f"{name:14s} ok={r['ok']} ttft={r['ttft'] and round(r['ttft'],4)} "
                f"latency={r['latency']:.3f} prompt_tok={r.get('prompt_tokens')} "
                f"tpot={r.get('tpot') and round(r['tpot']*1000,2)}{extra}"
            )
    out = {
        "url": url, "model": args.model, "nonce": nonce,
        "prefix_chars": args.prefix_chars, "max_tokens": args.max_tokens,
        "prompt_file": args.prompt_file, "warm_file": args.warm_file,
        "miss_file": args.miss_file,
        "results": results,
    }
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("saved", args.save)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8204")
    p.add_argument("--model", default="xiaoke-5-13b")
    p.add_argument("--prefix-chars", type=int, default=4000)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--nonce", default="")
    p.add_argument("--save", default="")
    p.add_argument("--metrics", action="store_true", help="scrape /metrics deltas")
    p.add_argument("--settle", type=float, default=1.3)
    p.add_argument("--prompt-file", default="")
    p.add_argument("--warm-file", default="")
    p.add_argument("--miss-file", default="")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
