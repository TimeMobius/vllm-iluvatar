# sched-13b: 13B TP1 (single GPU) scheduling/config study — status

Owner: sched-13b (GPU4 / port 8204). Worktree: `/mnt/data/Codes/worktrees/sched13b`
(branch `exp/sched-13b`, code synced with main through `db1171c`: 83e808b +
c1783a5 + 138668f + fusion A4/B4/LN+shift/state + prefill kernels + W8A8).
Server logs: `/mnt/data/Codes/logs/sched13b_*.log`. Raw JSON:
`/mnt/data/Codes/experiments/sched13b/results/` (JSON subset copied here;
bench command logs excluded). Prompt files: `prompts/`.

## Benchmark harness

* `bench2.py` — copy of `benchmarks/bench_rwkv7.py` SSE/TTFT/TPOT logic with:
  - unique run/request tag **prepended** to the user content (bench_rwkv7 only
    appends it, so with prefix caching on most of the prompt is still cached);
  - per-concurrency request counts (`--levels C:N,...`), p50/p95 stats;
  - `--tag-style short` with a 6-digit `--tag-nonce` + fixed-width
    `[nnnnnntCCII]` tag (8 tokens, verified constant) and `--prompt-file` for
    exact-token prompts. `prompts/bench_T.txt` + short tag = exactly T tokens
    for T in 194/1024/2520/4096/8192/16384/24576.
* `prefix_bench.py` — sequential warmup/cold/repeat/repeat2/shared-suffix/
  shared-suffix2/shared-half/miss probe. With `--metrics` scrapes `/metrics`
  deltas for `vllm:prefix_cache_queries_total` / `vllm:prefix_cache_hits_total`
  (env `VLLM_LOG_STATS_INTERVAL=1.0`), giving exact cached-token counts.
  Exact prompt files: `prefix_T.txt`, `prefix_warm_T.txt`, `prefix_miss_T.txt`.
  Outputs include full text sha1 (`text_sha1`) for correctness comparison.
* `check_outputs.py` — greedy reference vs C=32/4 batch outputs (same prompt)
  for output/state-index consistency; `mixed_bench.py` — long 8192-token
  prefill + short 194-token requests arriving 50 ms later (scheduling delay).
* `sweep_runner.py` — launches `vllm serve` per variant on 127.0.0.1:8204,
  waits for `/health`, parses startup metrics (load time, available KV GiB,
  GPU KV tokens, max concurrency, capture sizes/time, errors), runs the
  requested benches, kills the process group, saves `<tag>/meta.json` +
  per-bench JSON. `launch_sweep.sh <batch.json>` starts a batch detached in
  `ilu-dev` with `CUDA_VISIBLE_DEVICES=4`. `--pythonpath` variant key selects
  the code tree (used for W8A8 later).
* `analyze.py`, `summarize_blocks.py` — result tables.
* Repro: inside ilu-dev / GPU4:
  `launch_sweep.sh batch_phase2b.json` (or `python3 sweep_runner.py --batch ...`).
  Per-bench: `python3 bench2.py --levels 1:8,2:8,4:8,8:16,16:16,32:32
  --max-tokens 32 --prompt-file prompts/bench_194.txt --tag-style short
  --tag-nonce 121212 --unique-mode prefix --warmup --save out.json`.

## Measurement findings / caveats

1. **Prefix-cache contamination**: `bench_rwkv7.py --unique-prompts` appends the
   tag, so with `align` prefix caching the shared base prompt hits the cache
   (cold C1 TTFT 0.250s vs hit 0.115s; C16 cold 2.14s vs leaky 0.40s).
   bench2 prepends the tag; all "cold" numbers below are true misses.
2. **Prompt length mod block changes cold TTFT**: with align/block16,
   `Scheduler._mamba_block_aligned_split` splits a prompt at the last block
   boundary before prompt end (`last_cache_position`), adding one full-model
   forward (~0.08-0.10s at 194 tokens). Example: 194 tokens -> 192+2 (2
   forwards, 0.267s); 208 tokens -> 1 forward (0.17s). Exact prompt files fix
   this. The same stop creates the extra tail chunk for 2520 -> 2048+464+8
   (block16) vs 2048+472 (block512+).
3. **Prefix state snapshots are written only at prefill step ends**. Under
   align, `MambaManager.cache_blocks` caches the state blocks at each chunk end
   (budget-aligned chunks + `last_cache_position` before prompt end); the
   prompt's final state is not reused by a *different* continuation. Exact
   probes (block512, bt2048, /metrics hits):
   - 194 tok (<block) and 1024 tok (single chunk): 0 hits on repeat/shared;
   - 2520 tok: repeat and shared-suffix both hit 2048 tokens, TTFT 0.285/0.297s
     vs cold 1.351s (miss 1.358s);
   - 8192 tok: repeat/shared hit 6144 tokens, TTFT 1.066/1.178s vs cold 4.410s;
   - shared half (4136 tok): hits 4096.
   Block16 adds finer intermediate hit points (2520 -> 2512; 194 -> 192 if the
   tail split is kept), block256 hits 2520 at 2304, block512/1024/2048 at 2048,
   block4096 at 0 (2520) / 4096 (8192). So shared-prefix reuse depends on
   whether the shared prefix includes a cached chunk-end state.
4. **`--prefix-match-unit` is ignored for this model**: RWKV7 has a single
   merged Mamba KV group, and `resolve_kv_cache_block_sizes` returns
   `hash_block_size = block_size` for a single group. `--block-size N
   --prefix-match-unit 1` behaved identically to `--block-size N` alone
   (2520 hit 2048, 194/1024 hit 0); `_cache_partial_tail_block` never runs.
5. **System noise**: TPOT drifts by ±5% across minutes on the shared host
   (baseline C16 TPOT 59.72ms at 19:12 vs 56.45ms at 20:01 for the identical
   config; C1 49.57 vs 48.28). Block-size TPOT differences seen in individual
   runs were drift, not block effects. Interleave baselines; do not trust <3%
   differences. Multi-request TTFT (C2-C8) is also sensitive to other agents'
   load. An external SIGTERM killed one server at 19:28:56 (one miss_same_len
   probe lost); shutdown races can add benign `EngineDeadError` lines in logs.
6. **Frontend CPU cost is negligible**: plugin tokenizer 139-token prompt
   encode ~1ms, chat template ~0.06ms, 3.3K-token prompt template ~0.7ms
   (CPU, no fast backend installed).

## Graph / runner A/B (post 83e808b+c1783a5+138668f, exact prompts, GPU4)

C1_128 = 2 req x 128 tok TPOT; std32 levels = 32-tok horizon; each variant
repeated once (p2_none_rep / p2_eager_rep) to bracket drift.

| variant | c1_128 TPOT (ms) | C8 TPOT | C16 TPOT | C32 TPOT | C8 TTFT | KV GiB / max seq |
|---|---:|---:|---:|---:|---:|---|
| V2 non-eager FULL_DECODE_ONLY | 51.06 / 51.14 | 55.99 / 57.01 | 58.52 / 59.63 | 67.77 / 68.59 | 1.068 / 1.084 | 3.26 / 26.5 |
| V2 --enforce-eager (private graphs) | 51.21 / 51.25 | 56.09 / 57.18 | 58.45 / 59.84 | 68.03 / 68.86 | 1.061 | 3.33 / 27.5 |
| V2 non-eager + cc cudagraph_mode=NONE | 51.25 | 56.96 | 59.75 | 67.24 | 1.074 | 3.33 / 27.5 |
| V1 non-eager FULL graph (phase1) | 50.48 | 57.16 | 59.62 | 69.34 | 0.816 | 3.23 / 26.5 |
| V2 --enforce-eager, private graphs off (phase1) | 96.15 | 94.06 | 95.57 | 106.1 | 1.157 | 3.33 / 27.5 |

Graph mode is performance-neutral with 83e808b (non-eager captures the logits
graph; TTFT/TPOT equal within noise). Eager/compnone use ~0.07 GiB less graph
memory (one extra state block, +1 max seq at util 0.90). Private decode graph
is worth ~2x TPOT vs pure eager; V2 ~2-4% faster than V1.

## Cold-unique baseline and block-size sweep (c1_128 not used here)

Config unless noted: V2 non-eager, align, bt2048, maxseq16, util0.90,
maxlen32768, block16, GPU4, 19:12-20:01Z. Exact prompt tokens; TTFT is mean of
8 requests (C1-C4), 16 (C8/C16), 32 (C32, maxseq16 -> two waves).

| variant (block) | 194 TTFT C1/C4/C8/C16/C32 (s) | 194 TPOT C1/C4/C8/C16/C32 (ms) | cold TTFT 1024/2520/4096/8192 (s) | KV/conc |
|---|---|---|---|---|
| block16 (base_s) | 0.267/0.793/1.167/2.164/4.301 | 49.6/53.9/57.0/59.7/69.5 | 0.548/1.493/2.497/4.587 | 3.26/26.5 |
| block16 (base_e) | 0.265/0.770/1.140/2.199/4.244 | 48.3/51.4/53.9/56.5/68.2 | 0.547/1.478/2.321/4.715 | 3.26/26.5 |
| block256 | 0.168/0.712/1.071/2.058/3.979 | 47.9/50.9/53.5/56.8/68.4 | 0.552/1.483/2.317/4.596 | 3.26/26.5 |
| block512 | 0.172/0.709/1.041/2.013/4.000 | 48.4/51.7/54.3/57.7/69.2 | 0.547/1.387/2.308/4.603 | 3.27/26.5 |
| block1024 | 0.173/0.729/1.012/2.053/3.911 | 50.9/54.4/54.8/58.0/69.2 | 0.542/1.387/2.310/4.598 | 3.26/26.5 |
| block2048 | 0.171/0.718/1.054/2.029/3.942 | 48.4/51.7/54.3/57.5/69.3 | 0.543/1.378/2.308/4.589 | 3.26/26.5 |
| block4096 | 0.173/0.710/1.069/2.041/3.979 | 48.5/51.8/54.4/58.0/?? | 0.547/1.390/2.312/4.599 | 3.26/26.5 |
| prefix off / mamba none | 0.172/0.714/1.102/2.048/3.946 | 51.2/54.7/57.3/60.8/72.4 | 0.556/1.406/2.322/4.596 | 3.26/**53.0** |

- block256/512/1024/2048/4096 all remove the 194-token tail split (C1 TTFT
  0.267 -> ~0.17; C4/C8/C16 also ~0.07-0.15s lower). block512/1024/2048 also
  remove the extra tail chunk at 2520 (3 -> 2 forwards: 1.493 -> 1.387s).
- block256 keeps 3 forwards at 2520 (1.483s) and caches it at 2304; block4096
  loses 2520 caching entirely. block512/1024/2048 cache 2520 at 2048, 8192 at
  6144.
- block512 is the best balanced choice so far; block1024/2048 identical on the
  measured points (block512 caches from 512 tokens, block1024 from 1024).
- prefix-off/mamba-none has the same cold TTFT as block512 (no advantage there)
  but **doubles max concurrency at the same util** (1 vs 2 state blocks/req:
  53 vs 26.5), at the cost of all prefix hits. Useful if C32 at util 0.90 is
  wanted; for caching workloads align+block512 wins.
- State memory/concurrency is unchanged by block size (3.26-3.27 GiB / 26.5 at
  util0.90 with full graph + logits graph; 27.5 for eager/compnone).

Prefix hit matrix (exact /metrics hits; TTFT seconds):

| block | 194 repeat/shared | 1024 repeat/shared | 2520 repeat/shared | 8192 repeat/shared |
|---|---|---|---|---|
| 16 (old probe, non-exact 3304) | 192? (tail split kept) | - | 2048-3296 (see note) | - |
| 256 | 0 / 0 | 0 / 0 | 2304 (0.191/0.205) | 6144 (1.072/1.186) |
| 512 | 0 / 0 | 0 / 0 | 2048 (0.285/0.297) | 6144 (1.066/1.178) |
| 1024 | 0 / 0 | 0 / 0 | 2048 (0.285/0.296) | 6144 (1.073/1.187) |
| 2048 | 0 / 0 | 0 / 0 | 2048 (0.277/0.295) | 6144 (1.067/1.193) |
| 4096 | 0 / 0 | 0 / 0 | 0 / 0 | 4096 (2.127/2.335) |

Cold vs repeat output sha1 matched for every block size (greedy identical);
block256 and block512 cold outputs are byte-identical for all four prompts.

## In progress

- `sync1` batch (post-fusion main code): block512 align bt2048 with defaults /
  RWKV7_USE_FUSED_LN_SHIFT=1 / FUSED_STATE+LORA_MAX_BATCH=16.
- Then phase2c (maxseq 16/24/32, util 0.88/0.95/0.97/0.98), phase2d
  (capture sizes/padding C6/12/20/24), phase2e (frontend/parser A/B), phase2f
  (maxlen 2048/86016, long-prefill-token-threshold 256, block64, async off),
  phase2b2 (bt 512/4096/8192, bt+off), mixed long+short scheduling, outputs at
  C32, tail latency, steady-state tp256, W8A8 (full/FFN/ATTN) if time.

---
See `FINAL_MATRIX.md` for the final best-config matrix and lever summary (code baseline main d947b47).
