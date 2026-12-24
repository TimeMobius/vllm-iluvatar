#!/usr/bin/env python3
"""Mixed long-prefill + short-request scheduling probe.

Starts one long-prompt request (default 8192 tokens), waits `delay` seconds,
then fires `n_short` short requests (default 194 tokens) concurrently.  Reports
TTFT of the long request and of each short request (streaming SSE, same TTFT
definition as bench2).  Unique tags at the front avoid prefix-cache hits.
"""
import argparse, asyncio, json, time
import aiohttp

async def one(session, url, model, content, max_tokens, timeout):
    payload={"model":model,"messages":[{"role":"user","content":content}],
             "max_tokens":max_tokens,"temperature":0.0,"stream":True,
             "stream_options":{"include_usage":True}}
    t0=time.perf_counter(); ttft=None; ctok=0; ptok=0; err=None
    try:
        async with session.post(url,json=payload,timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            if r.status!=200:
                return {"ok":False,"status":r.status,"error":(await r.text())[:300],"ttft":None,"latency":time.perf_counter()-t0}
            async for raw in r.content:
                line=raw.decode("utf-8","ignore").strip()
                if not line.startswith("data:"): continue
                d=line[5:].strip()
                if d=="[DONE]": break
                try: obj=json.loads(d)
                except Exception: continue
                u=obj.get("usage") or {}
                if u:
                    ctok=u.get("completion_tokens",ctok); ptok=u.get("prompt_tokens",ptok)
                for ch in obj.get("choices") or []:
                    dl=ch.get("delta") or {}
                    if (dl.get("content") not in (None,"")) or (dl.get("reasoning_content") not in (None,"")):
                        if ttft is None: ttft=time.perf_counter()-t0
    except Exception as e:
        err=f"{type(e).__name__}: {e}"
    lat=time.perf_counter()-t0
    return {"ok":err is None and ttft is not None,"ttft":ttft,"latency":lat,"completion_tokens":ctok,"prompt_tokens":ptok,"error":err}

async def main(args):
    url=args.url.rstrip("/")+"/v1/chat/completions"
    long_base=open(args.long_file,encoding="utf-8").read()
    short_base=open(args.short_file,encoding="utf-8").read()
    out={"trials":[]}
    nonce=args.nonce or str(int(time.time()*1000))[-6:]
    async with aiohttp.ClientSession() as session:
        for trial in range(args.trials):
            lt=f"[m{nonce}{trial}L]"
            long_content=lt+"\n"+long_base
            async def run_long():
                return await one(session,url,args.model,long_content,args.long_max_tokens,args.timeout)
            long_task=asyncio.create_task(run_long())
            await asyncio.sleep(args.delay)
            short_tasks=[]
            for i in range(args.n_short):
                st=f"[m{nonce}{trial}s{i}]"
                short_tasks.append(asyncio.create_task(one(session,url,args.model,st+"\n"+short_base,args.max_tokens,args.timeout)))
            short_res=await asyncio.gather(*short_tasks)
            long_res=await long_task
            trial_out={"trial":trial,"long":long_res,"short":short_res,
                       "short_ttft_mean":sum(r["ttft"] for r in short_res if r["ok"] and r["ttft"] is not None)/max(1,sum(1 for r in short_res if r["ok"])),
                       "short_ttft_max":max([r["ttft"] for r in short_res if r["ok"] and r["ttft"] is not None] or [0])}
            out["trials"].append(trial_out)
            print(f"trial={trial} long_ttft={long_res.get('ttft')} long_ptok={long_res.get('prompt_tokens')} "
                  f"short_ttft={[round(r['ttft'],3) if r.get('ttft') else None for r in short_res]} "
                  f"short_max={trial_out['short_ttft_max']:.3f}")
    if args.save: json.dump(out,open(args.save,"w"),indent=2,ensure_ascii=False)
    return 0

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8204")
    p.add_argument("--model",default="xiaoke-5-13b")
    p.add_argument("--long-file",default="/mnt/data/Codes/experiments/sched13b/prompts/bench_8192.txt")
    p.add_argument("--short-file",default="/mnt/data/Codes/experiments/sched13b/prompts/bench_194.txt")
    p.add_argument("--n-short",type=int,default=4)
    p.add_argument("--delay",type=float,default=0.05)
    p.add_argument("--trials",type=int,default=1)
    p.add_argument("--max-tokens",type=int,default=32)
    p.add_argument("--long-max-tokens",type=int,default=8)
    p.add_argument("--timeout",type=float,default=600.0)
    p.add_argument("--nonce",default="")
    p.add_argument("--save",default="")
    return p.parse_args()

if __name__=="__main__":
    import sys; sys.exit(asyncio.run(main(parse_args())))
