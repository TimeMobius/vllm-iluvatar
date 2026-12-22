# sched-13b: 13B TP1 (single GPU) scheduling/config study — status

Owner: sched-13b (GPU4 / port 8204). Worktree: `/mnt/data/Codes/worktrees/sched13b`
(branch `exp/sched-13b`). Server logs: `/mnt/data/Codes/logs/sched13b_*.log`.
Raw JSON: `/mnt/data/Codes/experiments/sched13b/results/` (copied subset here).

Code baseline for the runs in this snapshot: main `29f4bda` (no 83e808b yet).
`83e808b` (hoist slot/mask + full-graph logits graph) and later decode-kernel
commits are cherry-picked/merged for the next round; exact-prompt prompts are
generated and verified offline (prompts/).

## Benchmark harness (validated)

* `bench2.py` — copy of `benchmarks/bench_rwkv7.py` SSE/TTFT/TPOT logic with:
  - unique run/request tag **prepended** to the user content (bench_rwkv7 only
    appends it, so with prefix caching on most of the prompt is still cached);
  - per-concurrency request counts (`--levels C:N,...`), p50/p95 stats;
  - optional exact-prompt files + fixed-width short tag (pending one server run).
* `prefix_bench.py` — sequential cold/repeat/repeat2/shared-suffix/shared-half/miss
  probe; with `--metrics` scrapes `/metrics` deltas for
  `vllm:prefix_cache_queries_total` / `vllm:prefix_cache_hits_total` (set
  `VLLM_LOG_STATS_INTERVAL=1.0`), giving exact cached-token counts per request.
* `sweep_runner.py` — launches `vllm serve` per variant on 127.0.0.1:8204 with
  PYTHONPATH=worktree, waits for `/health`, parses startup metrics
  (load time, available KV GiB, GPU KV tokens, max concurrency, capture
  sizes/time, errors), runs the requested benchmarks, kills the process group,
  saves `<tag>/meta.json` + per-bench JSON. `launch_sweep.sh <batch.json>`
  starts a batch detached inside `ilu-dev` with `CUDA_VISIBLE_DEVICES=4`.
* `gen_prompts.py` — builds exact-token prompt files for 194/1024/2520/4096/
  8192/16384/24576 tokens (template + 8-token tag verified with the plugin
  tokenizer): `prompts/bench_T.txt` (tagged prompt = T tokens),
  `prompts/prefix_T.txt`, `prefix_warm_T.txt`, `prefix_miss_T.txt` (untagged T).
* `tok_probe.py`, `verify_prompts.py` — tokenizer/template CPU timing and
  prompt-token verification.
* Repro (inside ilu-dev, GPU4):
  `python3 /mnt/data/Codes/experiments/sched13b/sweep_runner.py --batch .../batch_phase1.json`
  or `launch_sweep.sh batch_phase1.json`.
  Per-bench: `python3 bench2.py --levels 1:8,2:8,4:8,8:16,16:16,32:32
  --max-tokens 32 --unique-mode prefix --warmup --nonce X --save out.json`.

## Measurement findings / caveats

1. **Prefix-cache contamination**: `bench_rwkv7.py --unique-prompts` appends the
   tag, so with `align` prefix caching the shared base prompt hits the cache
   (cold C1 TTFT 0.250s vs hit 0.115s; C16 cold 2.14s vs leaky 0.40s). All
   numbers below use tag-at-front cold prompts unless marked "hit".
2. **Prompt length mod 16 changes cold TTFT by ~0.08s** with align/block16:
   `Scheduler._mamba_block_aligned_split` splits a prompt at the last block
   boundary before prompt end (`192+2` for 194 tokens), adding one full-model
   forward. Observed 0.17s (prompt 208, multiple of 16, 1 forward) vs 0.25s
   (204/205/207, 2 forwards) for the same benchmark. Exact prompt files fix this.
3. **Prefix state snapshots are only written at prefill step ends**:
   budget-aligned chunk ends plus the last block boundary before prompt end.
   /metrics probe (3304-token prompt, block16, bt2048, 2 forwards+tail):
   cold hit 2048 (from warmup's chunk-1 state), exact repeat hit 3296
   (TTFT 0.118-0.139s), shared-prefix+different-suffix hit only 2048
   (TTFT 0.78s vs miss 0.79s). Single-chunk 1064-token prompt: exact repeat
   hits 1056 (TTFT 0.137 vs cold 0.733), shared-prefix+different-suffix hits 0.
   So shared-prefix reuse depends on chunking/block alignment, not just cache on.
4. **System noise**: same config C1 TPOT ranged 48.3-51.7ms across minutes;
   TTFT/throughput ±5-10%. Interleave baselines and repeat; do not compare
   non-adjacent runs for <3% effects.
5. **Frontend CPU cost is negligible**: plugin tokenizer 139-token prompt
   encode ~1ms, chat template ~0.06ms, 3.3K-token prompt template ~0.7ms
   (CPU, no fast backend installed). Parser/tokenizer A/B is scheduled.

## Cold-unique baseline (V2 non-eager FULL_DECODE_ONLY, 32768/16/util0.90/align/bt2048)

probe_base (GPU4, 29f4bda; prompt ~207 tokens with long tag; prefix cache on but
tag at front):

| C | TTFT mean (s) | TPOT (ms) | out tok/s (32 tok) |
|---:|---:|---:|---:|
| 1 | 0.250 | 49.5 | 17.9 |
| 2 | 0.358 | 50.7 | 33.1 |
| 4 | 0.397 | 52.3 | 63.2 |
| 8 | 0.769 | 55.3 | 102.8 |
| 16 | 2.138 | 57.8 | 128.9 |
| 32 (maxseq16 → 2 waves) | 4.308 | 65.5 | 124.9 |

Long-prompt cold TTFT (probe_base, warm JIT, unique tag):
1689 tok 1.019s; 3313 tok 1.979s; 6505 tok 3.875s; 12890 tok 7.449s.
TPOT stays ~53.4ms. Prefix probe: 3.3K prompt cold 0.79s, repeat 0.12s,
shared-suffix 0.78s; 1.06K prompt cold 0.73s, repeat 0.14s, shared-suffix 0.76s.

Graph/runner A/B (same config, 29f4bda; 32-token horizon; prefixed-tag prompts
with 204-211 tokens; treat C1 TPOT/TTFT deltas as noisy):

| variant | C1 TTFT | C1 TPOT | C4 TPOT | C8 TPOT | C16 TPOT | C8 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| V2 non-eager FULL graph | 0.25 | 49.5 | 52.3 | 55.4 | 57.8 | 102.5 |
| V2 --enforce-eager (private graphs) | 0.26 | 49.3 | 54.5 | 57.4 | 60.2 | 99.4 |
| V2 non-eager + cc cudagraph_mode=NONE (private) | 0.26 | 48.4 | 51.3 | 54.2 | 58.1 | 103.8 |
| V2 --enforce-eager, no logits graph | 0.17* | 48.3 | 51.3 | 53.7 | 57.8 | 93.7 |
| V2 --enforce-eager, no private graphs (pure eager) | 0.25 | 93.1 | 94.6 | 94.1 | 95.6 | 62.8 |
| V1 non-eager FULL graph | 0.26 | 51.8 | 55.4 | 57.2 | 59.6 | 98.7 |

`*` prompt length multiple of 16 (single prefill forward); not a graph effect.
Private decode graph is worth ~2x TPOT vs pure eager; V2 vs V1 ~4% faster;
non-eager FULL graph vs private graph quiet within noise (needs interleaved
rerun on 83e808b + exact prompts).

## In progress / next (lead priorities)

1. Cherry-pick/merge 83e808b (+ current main) and rerun graph/runner A/B with
   exact 194/1024/2520/4096/8192 prompts (interleaved, repeated).
2. block-size 256/512/2048, mamba-block-size 256, prefix off/mamba none,
   max-num-batched-tokens 512/4096/8192: cold TTFT (exact token targets),
   state memory / max concurrency, repeat/shared-prefix hits.
3. max-num-seqs 16/24/32 × util 0.88/0.90/0.95/0.97/0.98 (align needs ~0.95
   for 32 real concurrent; prefix-off fits 32 at 0.90 with 55 blocks).
4. Capture sizes / padding with C=6/12/20/24 (default vs custom vs dense vs
   eager exact-B).
5. Frontend A/B (plugin full vs tokenizer-only vs checkpoint tokenizer).
6. W8A8 (full + FFN-only) concurrency/state sweep once BF16 matrix is done.
7. Stability/tail: C8/C16 with >concurrency requests, C32 soak, output checks,
   mixed long+decode; final best-config matrix + reproducibility.
