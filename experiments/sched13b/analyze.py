#!/usr/bin/env python3
"""Summarize sweep_runner results into compact tables."""
import json, sys
from pathlib import Path
EXP = Path("/mnt/data/Codes/experiments/sched13b")
root = EXP / "results"

def load():
    tags = []
    for p in sorted(root.glob("*/meta.json")):
        try:
            m = json.loads(p.read_text())
        except Exception:
            continue
        tags.append(m)
    return tags

def fmt(x, nd=3):
    if x is None: return "-"
    if isinstance(x, float): return f"{x:.{nd}f}"
    return str(x)

def main():
    metas = load()
    print("== configs ==")
    for m in metas:
        st = m.get("startup", {}); fi = m.get("final", {})
        v = m.get("variant", {})
        print(f"{m['tag']:18s} status={m.get('status'):14s} load={fmt(st.get('model_load_s'),1)}s "
              f"kvgib={fmt(st.get('available_kv_gib'),2)} conc={fmt(st.get('max_concurrency'),1)} "
              f"cap={st.get('cudagraph_capture_sizes')} capS={fmt(st.get('graph_capture_s'),1)} "
              f"maxseq={v.get('max_num_seqs')} util={v.get('gpu_memory_utilization')} "
              f"bt={v.get('max_num_batched_tokens')} prefix={v.get('prefix_caching')} "
              f"args={v.get('extra_args')} env={v.get('env')} err={fi.get('error_lines')}")
    print("\n== performance (cold unique) ==")
    for m in metas:
        segs = []
        for b in m.get("bench_summary", []):
            if b.get("bench") in ("std32", "tp64", "tp32", "tp128", "tp256", "tail64", "pad64", "levels"):
                if "concurrency" not in b: continue
                segs.append(f"{b['bench']}C{b['concurrency']}:TTFT={fmt(b.get('ttft_mean'))}/TPOT={fmt((b.get('tpot_mean') or 0)*1000,1)}ms/tps={fmt(b.get('output_tps'),1)}")
            elif b.get("bench") in ("c1_128", "c1_256", "c1_32"):
                if "concurrency" not in b: continue
                segs.append(f"{b['bench']}:TTFT={fmt(b.get('ttft_mean'))}/TPOT={fmt((b.get('tpot_mean') or 0)*1000,2)}ms")
            elif b.get("bench") == "targets":
                if "target" not in b: continue
                segs.append(f"T{b['target']}({b.get('prompt_tokens')}):{fmt(b.get('ttft_mean'))}s/TPOT={fmt((b.get('tpot_mean') or 0)*1000,1)}")
            elif b.get("bench") == "prefix_targets":
                if "target" not in b: continue
                cs = b.get("cases", {})
                segs.append("P" + str(b["target"]) + ":" + ",".join(
                    f"{k}={fmt(x.get('ttft'),3)}" for k, x in cs.items() if k in ("cold","repeat","shared_suffix","miss_same_len")))
            elif b.get("bench") == "prefix":
                if "chars" not in b: continue
                cs = b.get("cases", {})
                segs.append("Pchars" + str(b.get("chars")) + ":" + ",".join(
                    f"{k}={fmt(x.get('ttft'),3)}" for k, x in cs.items() if k in ("cold","repeat","shared_suffix","miss_same_len")))
        print(f"{m['tag']:18s} " + " | ".join(segs))
        print()

if __name__ == "__main__":
    main()
