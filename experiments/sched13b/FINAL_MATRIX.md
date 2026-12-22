# sched-13b final config matrix — XiaoKe-5 13B, TP=1, Model Runner V2 (BF16)

Code baseline: main `d947b47` = `83e808b` (hoist + full-graph logits graph) +
`c1783a5`/`138668f` (decode kernel) + fusion commits (`7b40e7a`..`db1171c`) +
`ff54d00` (serve script: 13B TP1 block512 default) + `0156efa` (private prefill
CUDA graph buckets 16/32/64 default) + `f811e72` (torch.matmul large prefill
GEMM default, min 1024 tokens). Worktree branch `exp/sched-13b` =
this code + this experiments directory. Hardware: node06, BI-V150 32GB, GPU4,
port 8204. All TTFT/TPOT are **cold unique** prompts (tag prepended, exact
prompt tokens 194/1024/2520/4096/8192); "64-tok" = 64-token horizon; host was
shared with other agents so TPOT/TTFT drift ±5% (bracketed baselines in
STATUS.md). Server logs: `logs/sched13b_*.log`; raw JSON:
`experiments/sched13b/results/`.

## 1. Recommended configurations

### A. Balanced / prefix-cache ON (default recommendation, BF16)

```bash
vllm serve /hikscale/models/XiaoKe/Xiaoke-5-13B-2608 \
  --served-model-name xiaoke-5-13b --host 0.0.0.0 --port 8204 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 32768 --max-num-seqs 16 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 --block-size 512 \
  --enable-prefix-caching --mamba-cache-mode align \
  --tokenizer-mode rwkv --reasoning-parser rwkv --tool-call-parser rwkv \
  --enable-auto-tool-choice
# defaults: V2 runner, non-eager vLLM FULL_DECODE_ONLY + full-graph logits graph
# (serve_xiaoke.sh 13b with RWKV7_TP_SIZE=1 now defaults to block512 too)
```

Measured (final code, d_base): C1_128 TPOT **46.91 ms**; 32-token horizon
C1/C4/C8/C16/C32 = 46.95 / 51.84 / 57.55 / 60.62 / 70.98 ms (C32 = 2 waves at
maxseq16); cold TTFT C1 0.161s (188-tok default prompt), exact 194 = 0.163s,
1024 = 0.526s, 2520 = 1.298s, 4096 = 2.093s, 8192 = 4.201s; 64-token
throughput C8 ≈110, C16 ≈176 out tok/s; state cache 3.30 GiB / max 27 seqs.
Prefix hits (block512, /metrics): 2520 repeat & shared-suffix hit 2048 tokens
(TTFT 0.285 / 0.297s vs cold 1.351s), 8192 hit 6144 (1.066 / 1.178s vs 4.410s);
194 and 1024 hit 0 (short/single-chunk prompts: final-state snapshot is not
reusable by a different continuation; 194 < block512).
Outputs: cold vs repeat greedy sha1 identical at C1; block256 vs block512 cold
outputs byte-identical for all target prompts. C32 concurrent output check was
not run before wrap-up.

### B. C24 one-wave throughput

Same as A with `--max-num-seqs 24` (util 0.90 fits: 48/54 state blocks).
64-token horizon: C16 176, **C24 211 tps** (TPOT 71 ms), C32 171 tps (24+8
queue), C1/C8 unchanged. State 3.3 GiB / 27 seq.

### C. C32 throughput

Same as A with `--max-num-seqs 32 --gpu-memory-utilization 0.95`
(state 4.90 GiB / 40 seq; 64/80 blocks).
64-token horizon: C8 111, C16 177, C24 209, **C32 243 tps** (TPOT 81.5 ms,
TTFT 3.17s); C1/C4 unchanged. `util 0.97` (5.54 GiB/45.5 seq) gave no extra
gain over 0.95 for C32. `util 0.98` at maxseq16 also starts fine
(5.85 GiB/48 seq) but buys nothing at fixed maxseq.

### D. Max throughput, no prefix cache needed

`--no-enable-prefix-caching --mamba-cache-mode none --max-num-seqs 32
--gpu-memory-utilization 0.90 --block-size 512`: 1 state block/req, state
3.29 GiB / **54 max seqs**; 64-token C32 **252 tps** (C24 215, C16 177); cold
TTFT identical to block512 (0.172 / 1.406 / 2.322 / 4.596s on db1171c); no
prefix hits. Useful when C32 is needed at util 0.90; loses all cache reuse.

### E. Short-prompt cache-heavy alternative (block16)

With final code's prefill graph (tail buckets 16/32/64), block16 keeps the
best cache granularity: 194 -> 192+2, 2-token tail captured (~0.225s cold,
~0.10s prefix-hit per commit 0156efa) vs block512 0.163-0.18s cold with no 194
cache. Choose block16/64 only if short-prompt hit rate is high; block512 wins
cold/single-turn and 2520/4096/8192 TTFT.

### F. W8A8 (recommended profile, not rerun by sched-13b before wrap-up)

`RWKV7_MODEL_DIR=/hikscale/models/XiaoKe/Xiaoke-5-13B-2608-W8A8-ATTN_FFN_NOEDGE
RWKV7_TP_SIZE=1 RWKV7_MAX_NUM_SEQS=16 RWKV7_GPU_MEMORY_UTILIZATION=0.90
RWKV7_BLOCK_SIZE=512 scripts/serve_xiaoke.sh 13b` (PPL +1.43%; lead measured
C1 TPOT 30.3 ms, C16 44.5 ms, C16 ~188 tps). Weights 14 GiB leave large state
headroom, so maxseq24/32 should also fit at util 0.90 (unverified here).

## 2. Lever summary (measured)

| lever | recommendation | evidence |
|---|---|---|
| Runner | V2 (default) | V1 C1_128 50.48 vs V2 49.5-51.1 ms (phase1, +2-4% slower); TTFT same |
| Graph mode | non-eager vLLM FULL_DECODE_ONLY (default) | equal to `--enforce-eager` private graphs and to non-eager `cudagraph_mode=NONE` (c1_128 51.06/51.21/51.25 ms; C8/C16/C32 within noise). Pure eager (private graphs off) 2x slower (93-96 ms). Eager/compnone use 3.33 GiB/27.5 seq vs 3.26/26.5 (one state block); only relevant at a concurrency cliff |
| Block size | **512** (256/1024/2048 equivalent on tested points; 4096 loses cache) | block256-4096 remove 194 tail split: C1 TTFT 0.267 -> 0.168-0.173s; C4 0.793 -> 0.71; C8 1.167 -> 1.01-1.07; C16 2.164 -> 2.01-2.06. block512/1024/2048 also make 2520 2 forwards (1.493 -> 1.387s) while caching 2520 at 2048 and 8192 at 6144. block256: 2520 still 3 forwards, hit 2304; block4096: 2520 0 hits, 8192 hit 4096. block16: best cache granularity, worst cold tail splits (prefill graph mitigates) |
| Prefix caching | ON + align + block512 for chat/shared; OFF + mamba none for unique high-concurrency | hits only at prefill step-end snapshots (budget chunk ends + last block boundary); final prompt state not reused across continuations; 2520 hit 2048, 8192 hit 6144; 194/1024 hit 0. `--prefix-match-unit` is ignored for this model (single merged KV group; block+pmu1 == block alone) |
| max-num-seqs / util | 16/0.90 default; 24/0.90 for C24; 32/0.95 for C32; util 0.88-0.98 same perf at fixed maxseq | C24 211 tps at maxseq24 vs 146 at maxseq16; C32 243 tps at maxseq32/u0.95 vs 174 at maxseq16; u0.97/u0.98 no gain. State GiB / max seq: u0.88 2.65/21.5, u0.90 3.30/27, u0.95 4.89/40, u0.97 5.54/45.5, u0.98 5.85/48 (all started, no OOM) |
| max-num-batched-tokens | keep 2048 | not re-swept on final code before wrap-up; larger bt reduces long-prompt forwards (bt4096: 4096 prompt 1 forward; bt8192: 8192 1 forward) but raises peak activation and lowers state blocks. Final code prefill graph + torch.matmul already cut long TTFT 6-9% (8192 4.587 -> 4.201s) |
| Capture sizes / padding | default sizes fine | C6/C12/C20 (maxseq24, pad64): custom [1..24 select] / dense 1..24 / eager exact-B all within ~1-2% of default (C6 57.2 -> 56.3-56.5 ms; C20 68.2 -> 67.5-67.8 ms); dense costs 5s capture + 0.14 GiB; not worthwhile |
| Frontend | plugin tokenizer/parser default fine | plugin full vs tokenizer-only vs plugin+reasoning vs checkpoint tokenizer all identical within noise (C1 46.7-47.0 ms; 194 TTFT 0.163-0.165s; 8192 4.18-4.23s; prompt_tokens identical). Tokenizer/template CPU ~1ms / 0.06ms |
| Fusion env | keep defaults (state/lora gated B<=4; LN_SHIFT off) | LN_SHIFT=1: no gain (c1_128 47.04 vs 46.96; C16 59.7 vs 60.5). Raising FUSED_STATE/LORA_MAX_BATCH=16: +25% TPOT at C8-C32 (C16 74-76 vs 60.5 ms) |
| max-model-len | 32768 (86016 supported by config) | not re-measured after main sync; align/none state-cache size is independent of max_model_len in vLLM (2 or 1 blocks/req), so memory should be neutral |
| async scheduling | default on | `--no-async-scheduling`, mixed long+short scheduling, bt>2048 and maxlen re-check were prepared (`batch_mixed.json`, `batch_phase2f.json`, `batch_phase2b2.json`) but skipped for the quiet window |

## 3. Repro

* Batch runner: `experiments/sched13b/launch_sweep.sh batch_phase2d.json`
  (runs on GPU4/8204 inside `ilu-dev`, starts server, parses startup metrics,
  runs benches, stops server, writes `results/<tag>/meta.json`).
* Per bench: `python3 experiments/sched13b/bench2.py --levels 1:8,2:8,4:8,8:16,16:16,32:32
  --max-tokens 64 --prompt-file prompts/bench_194.txt --tag-style short
  --tag-nonce 121212 --unique-mode prefix --warmup --save out.json`.
* Prefix probe: `python3 prefix_bench.py --prompt-file prompts/prefix_2520.txt
  --warm-file prompts/prefix_warm_2520.txt --miss-file prompts/prefix_miss_2520.txt
  --metrics --settle 1.3 --save prefix_2520.json` (needs
  `VLLM_LOG_STATS_INTERVAL=1.0` on the server).
* Key batches/results: `batch_phase2a` graph A/B, `batch_phase2b`
  block/pmu/prefix-off, `batch_phase2c` maxseq/util, `batch_phase2d`
  capture/padding, `batch_phase2e` frontend, `batch_sync1` fusion env A/B.
  Not run: `batch_phase2b2` (bt), `batch_phase2f` (maxlen/longprefill/async),
  `batch_mixed`, `batch_w8a8`.

## 4. Known caveats

* Host shared with other agents: TPOT drifts ±5% over minutes; identical
  config measured C16 59.72 vs 56.45 ms, C1 49.57 vs 48.28 ms. Compare
  interleaved/repeated runs, not non-adjacent single runs.
* Prefix-cache state snapshots are only reusable at intermediate chunk ends;
  prompt-final states are not reused by a different continuation (see
  STATUS.md §3). `--prefix-match-unit` is a no-op for single-group RWKV7.
* One external SIGTERM killed a server mid-probe at 19:28:56Z (one request
  lost); benign shutdown-race `EngineDeadError` lines can appear in logs.
* C32 concurrent output/state consistency check and W8A8 config sweep were not
  completed before the quiet-window cutoff.
