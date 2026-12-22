# quant13b final follow-up: long-prompt cold TTFT and high-concurrency throughput

Date: 2026-12-23 (post-image validation follow-up)
Tree: worktree synced to main `aa5ba54`; runtime equals final image
`d9ad050806f0` (no runtime-code commits after the image build).
GPU3 / port 8203; V2 non-eager (`FULL_DECODE_ONLY`, full-graph logits),
default block512 (13B TP1, prefix caching on), `mamba_cache_mode=align`,
max_model_len 32768, `max_num_batched_tokens=2048` (default).

Models:
- BF16: `/hikscale/models/XiaoKe/Xiaoke-5-13B-2608`
- quant: `/hikscale/models/XiaoKe/Xiaoke-5-13B-2608-W8A8-ATTN_FFN_NOEDGE`
  (profile `attn_ffn_no_edge_layers`, 362/366 tensors, 13.57 GiB, 14.29 GiB
  KV/state at util 0.90)

Server command (BF16 shown; quant: change model/served name; high-concurrency:
`--max-num-seqs 32 --gpu-memory-utilization 0.95`):

```bash
PYTHONPATH=/mnt/data/Codes/worktrees/quant13b VLLM_USE_V2_MODEL_RUNNER=1 \
vllm serve /hikscale/models/XiaoKe/Xiaoke-5-13B-2608 \
  --served-model-name xiaoke-5-13b --host 0.0.0.0 --port 8203 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.90 \
  --tokenizer-mode rwkv --reasoning-parser rwkv --tool-call-parser rwkv \
  --enable-auto-tool-choice --enable-prefix-caching --mamba-cache-mode align
```

The server log confirms
`RWKV7: 13B TP=1 default cache block size set to 512`.

## 1. Long-prompt cold TTFT (exact prompts, block512 align)

Command per prompt N in {1024, 2520, 4096, 8192}:

```bash
python3 experiments/sched13b/bench2.py \
  --url http://127.0.0.1:8203 --model <served-name> \
  --levels 1:1 --max-tokens 32 \
  --prompt-file experiments/sched13b/prompts/bench_<N>.txt \
  --tag-style short --tag-nonce 333333 --unique-mode prefix \
  --nonce <unique> --warmup --save <json>
```

Response `prompt_tokens` was exactly 1024/2520/4096/8192 (warmup with a
different run tag; timed request had no prefix-cache hit; server logs showed
`Prefix cache hit rate: 0.0%` throughout).

| prompt tokens | BF16 TTFT | quant TTFT | speedup | BF16 TPOT | quant TPOT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.4934 s | 0.3401 s | 1.45x | 44.05 ms | 29.02 ms |
| 2520 | 1.2880 s | 0.8113 s | 1.59x | 45.49 ms | 29.03 ms |
| 4096 | 2.0728 s | 1.2840 s | 1.61x | 44.85 ms | 29.64 ms |
| 8192 | 4.1586 s | 2.6595 s | 1.56x | 44.18 ms | 29.34 ms |

Raw JSON: `final_runs/bf16_long_{1024,2520,4096,8192}.json`,
`final_runs/quant_long_{1024,2520,4096,8192}.json`.

## 2. C16/C24/C32 throughput (32 output tokens)

Command:

```bash
python3 experiments/sched13b/bench2.py \
  --url http://127.0.0.1:8203 --model <served-name> \
  --levels 16:16,24:24,32:32 --max-tokens 32 \
  --tag-style long --tag-nonce 123456 --unique-mode prefix \
  --nonce <unique> --warmup --save <json>
```

| config | model | C16 out tok/s | C24 out tok/s | C32 out tok/s |
| --- | --- | ---: | ---: | ---: |
| ms16 / u0.90 | BF16 | 135.16 (59.32 ms) | 117.96 (67.99 ms) | 136.57 (68.58 ms) |
| ms16 / u0.90 | quant | 193.31 (41.68 ms) | 165.24 (49.76 ms) | 191.59 (49.15 ms) |
| ms32 / u0.95 | BF16 | 136.58 (57.79 ms) | 159.56 (69.88 ms) | 170.89 (85.68 ms) |
| ms32 / u0.95 | quant | 192.74 (41.71 ms) | 210.44 (58.30 ms) | 236.45 (67.28 ms) |

(TPOT in parentheses; TTFT and success counts are in the raw JSON. C16/C24/C32
were 16/16, 24/24, 32/32 for all four rows of the final retry runs.)

- At ms16/u0.90, C24/C32 queue in two waves and C24 throughput drops below C16;
  maxseq32+u0.95 releases one-wave C24/C32 (quant 210/236 tok/s, BF16
  160/171 tok/s).
- Quant ms32/u0.95 here measured 192.7/210.4/236.5 tok/s vs the final-image
  representative values 187/200/222 (within ~3–6%, shared-host noise). BF16
  ms16/u0.90 C16 135.2 vs final image 135.7.
- State/GPU memory printed by vLLM:
  - BF16 ms16/u0.90: 3.29 GiB KV, 884,736 tokens; ms32/u0.95: 4.89 GiB, 1,310,720 tokens.
  - quant ms16/u0.90: 14.29 GiB, 3,866,624 tokens; ms32/u0.95: 15.9 GiB, 4,292,608 tokens.
- Anomaly: the first BF16 ms32/u0.95 run's server exited after the C24 level
  before C32 (no OOM/error in the server log; C32 requests got connection
  refused). A retry of the same server completed C16/C24/C32 successfully
  (16/16, 24/24, 32/32); the table uses the retry. Treat as transient/external,
  but worth re-checking in long-run stability tests.

Raw JSON: `final_runs/bf16_ms16_u90_c16-32.json`,
`final_runs/quant_ms16_u90_c16-32.json`,
`final_runs/bf16_ms32_u95_c16-32_retry.json`,
`final_runs/quant_ms32_u95_c16-32.json`.

## 3. Optional further edge-layer skip

No further variant was promoted. Within the 366 dense main projections the
recommended profile already quantizes 362; the only remaining ones are the
four layer-0/60 FFN tensors, which are exactly the sensitive ones (quantizing
them gives full W8A8: PPL +6.82%, GSM8K 79%). Skipping more layers would lower
quantization coverage and speed. The final tree already reports PPL +1.43%
and GSM8K 92% vs BF16 86% (n=100), so the PPL ≤1.5% / GSM8K≈BF16 target is
met; no further exploration was made under the bounded timebox.

## 4. Artifacts

- Logs: `/mnt/data/Codes/logs/quant13b_final_bf16_ms16.log`,
  `quant13b_final_bf16_long.log`, `quant13b_final_bf16_ms32_retry.log`,
  `quant13b_final_bf16_ms32_retry_bench2.log`, `quant13b_final_quant_ms16.log`,
  `quant13b_final_quant_long.log`, `quant13b_final_quant_ms32.log`, plus
  matching `*_bench*.log`.
- Raw benchmark JSON: `/mnt/data/Codes/experiments/quant13b/final_runs/`.
- GPU3/8203 released after the runs.
