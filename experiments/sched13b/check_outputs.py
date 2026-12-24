#!/usr/bin/env python3
"""Greedy-output consistency check for the RWKV7 server.

For each prompt file:
  1. send one request alone (C1, cold for that prompt) -> reference text
  2. send `num_requests` requests of the *same* prompt concurrently at
     `concurrency` (these exercise batch decode and, when prefix caching is on,
     the prefix-hit state restore) -> every response must equal the reference.
Also prints a SHA1 per output.  Exit code 2 if any mismatch.
"""
import argparse, asyncio, hashlib, json, time
import aiohttp

async def one(session, url, model, content, max_tokens, timeout):
    payload = {"model": model, "messages": [{"role": "user", "content": content}],
               "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    t0 = time.perf_counter()
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        status = r.status
        body = await r.json()
    dt = time.perf_counter() - t0
    if status != 200:
        return {"ok": False, "status": status, "error": str(body)[:300], "latency": dt}
    msg = body["choices"][0]["message"]
    text = msg.get("content") or ""
    usage = body.get("usage") or {}
    return {"ok": True, "status": status, "text": text, "text_sha1": hashlib.sha1(text.encode()).hexdigest(),
            "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
            "latency": dt}

async def main(args):
    url = args.url.rstrip("/") + "/v1/chat/completions"
    results = []
    async with aiohttp.ClientSession() as session:
        for pf in args.prompt_files:
            content = open(pf, encoding="utf-8").read()
            ref = await one(session, url, args.model, content, args.max_tokens, args.timeout)
            sem = asyncio.Semaphore(args.concurrency)
            async def guarded(i):
                async with sem:
                    return await one(session, url, args.model, content, args.max_tokens, args.timeout)
            batch = await asyncio.gather(*(guarded(i) for i in range(args.num_requests)))
            ok = [r for r in batch if r.get("ok")]
            hashes = {r["text_sha1"] for r in ok}
            ref_hash = ref.get("text_sha1")
            match = all(r["text_sha1"] == ref_hash for r in ok) and len(hashes) == 1 and len(ok) == len(batch)
            entry = {"prompt_file": pf, "ref": ref, "batch_ok": len(ok), "batch_failed": len(batch) - len(ok),
                     "batch_hashes": sorted(hashes), "match": match,
                     "hash_match_count": sum(1 for r in ok if r["text_sha1"] == ref_hash),
                     "latency_mean": sum(r["latency"] for r in ok) / max(len(ok), 1)}
            results.append(entry)
            print(f"{pf}: ref={ref.get('text_sha1')} batch={len(ok)}/{len(batch)} match={match} "
                  f"hashes={len(hashes)} match_count={entry['hash_match_count']}")
            if not match:
                print("  ref text:", repr(ref.get("text", ""))[:200])
                for r in ok[:3]:
                    if r["text_sha1"] != ref_hash:
                        print("  bad:", r["text_sha1"], repr(r.get("text", ""))[:200])
    if args.save:
        json.dump({"results": results}, open(args.save, "w"), ensure_ascii=False, indent=2)
    return 0 if all(r["match"] for r in results) else 2

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8204")
    p.add_argument("--model", default="xiaoke-5-13b")
    p.add_argument("--prompt-files", nargs="+", required=True)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--num-requests", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--save", default="")
    return p.parse_args()

if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main(parse_args())))
