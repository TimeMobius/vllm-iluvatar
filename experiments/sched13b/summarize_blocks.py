#!/usr/bin/env python3
import json, glob, os, sys
root="/mnt/data/Codes/experiments/sched13b/results"
tags = sys.argv[1:] or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(root+"/*/meta.json"))
for tag in tags:
    p=f"{root}/{tag}/meta.json"
    if not os.path.exists(p): continue
    m=json.load(open(p)); v=m.get("variant",{}); st=m.get("startup",{}); fi=m.get("final",{})
    print(f"== {tag}: kv={st.get('available_kv_gib')} conc={st.get('max_concurrency')} load={st.get('model_load_s')} cap={st.get('cudagraph_capture_sizes')} capS={st.get('graph_capture_s')} args={v.get('extra_args')} prefix={v.get('prefix_caching')} bt={v.get('max_num_batched_tokens')} ms={v.get('max_num_seqs')} util={v.get('gpu_memory_utilization')} err={fi.get('error_lines')} status={m.get('status')}")
    for b in m.get("bench_summary", []):
        bn=b.get("bench")
        if bn=="ex194" and "concurrency" in b:
            print(f"  ex194 C{b['concurrency']}: TTFT={b['ttft_mean']:.3f} TPOT={(b.get('tpot_mean') or 0)*1000:.2f} tps={b.get('output_tps',0):.1f}")
        elif bn=="targets" and "target" in b:
            print(f"  cold T{b['target']}: TTFT={b['ttft_mean']:.3f} TPOT={(b.get('tpot_mean') or 0)*1000:.2f}")
        elif bn=="prefix_targets" and "target" in b:
            cs=b.get("cases",{})
            def g(k,field):
                x=cs.get(k) or {}
                if field=="ttft": return x.get("ttft")
                d=x.get("metrics_delta") or {}
                return d.get("vllm:prefix_cache_hits_total")
            print(f"  prefix T{b['target']}: cold={g('cold','ttft') and round(g('cold','ttft'),3)} repeat={g('repeat','ttft') and round(g('repeat','ttft'),3)}(hit={g('repeat','hits')}) shared={g('shared_suffix','ttft') and round(g('shared_suffix','ttft'),3)}(hit={g('shared_suffix','hits')}) miss={g('miss_same_len','ttft') and round(g('miss_same_len','ttft'),3)}")
        elif bn in ("tp64","tp32","pad64","tp256","tail64") and "concurrency" in b:
            print(f"  {bn} C{b['concurrency']}: TTFT={b['ttft_mean']:.3f} TPOT={(b.get('tpot_mean') or 0)*1000:.2f} tps={b.get('output_tps',0):.1f} p95ttft={b.get('ttft_p95') and round(b['ttft_p95'],3)}")
        elif bn=="c1_128" and "concurrency" in b:
            print(f"  c1_128: TTFT={b['ttft_mean']:.3f} TPOT={(b.get('tpot_mean') or 0)*1000:.2f}")
        elif bn in ("outputs","outputs_long"):
            print(f"  {bn}: cases={b.get('cases')}")
