# RWKV7 / XiaoKe-5 support in vllm-iluvatar

This document describes the out-of-tree RWKV7 implementation added to the
vllm-iluvatar plugin for the XiaoKe-5 models:

- `/hikscale/models/XiaoKe/Xiaoke-5-3B-2611`
- `/hikscale/models/XiaoKe/Xiaoke-5-13B-2608`

The implementation is plugin-side only.  The community vLLM source tree is
not modified.

## 1. Architecture and provenance

RWKV7 here is the HuggingFace `RWKV7ForCausalLM` architecture
(`model_type="rwkv7"`), not the older RWKV-5/6 token-shift models:

- no attention matrix and no KV cache;
- each block has three per-request states:
  1. attention token-shift state `[hidden_size]`;
  2. recurrent state `[num_heads / TP, head_dim, value_dim / num_heads]` in
     FP32;
  3. FFN token-shift state `[hidden_size]`;
- `v_first` (layer 0's raw value projection) is passed between layers inside
  one forward pass; it is not part of the Mamba state;
- layer 0 additionally has a `pre_norm` LayerNorm when `norm_first` is true.

Sources used for this port:

| Source | Role |
| --- | --- |
| `Xiaoke-5-3B-2611/modeling_rwkv7.py` and `configuration_rwkv7.py` | HF reference semantics used for CPU parity tests and checkpoint format |
| <https://github.com/TimeMobius/vllm/tree/codex/rwkv7-sp-fast> (`/mnt/data/Codes/reference/vllm-rwkv7-nvidia`) | vLLM RWKV7 model/state/TP structure and CUDA/Triton optimisations |
| `/hikscale/infer/Codes/xiaoke-vllm/vllm-ascend` | Ascend RWKV7/AscendC/Triton implementation and prior optimization notes |
| vLLM v0.27.1 (`/mnt/data/Codes/vllm`) and vllm-iluvatar release/v0.27.1 | MambaBase/MambaSpec/LinearAttentionMetadata integration points |

The NVIDIA branch targets a newer vLLM revision with prefill-checkpoint
extensions (`num_prefill_checkpoint_blocks`, checkpoint metadata, `all` cache
mode).  Those extensions are not present in vLLM v0.27.1 and are deliberately
not used here.  The first port is a correctness-first pure PyTorch
implementation; NVIDIA/CoreX fused kernels can be added later behind flags
without changing the state layout or public model interface.

## 2. Repository integration

New files:

- `vllm_iluvatar/models/rwkv7/configuration_rwkv7.py` — HF config.
- `vllm_iluvatar/models/rwkv7/model.py` — model, blocks, attention, FFN,
  state hooks, `register_model()`.
- `vllm_iluvatar/models/rwkv7/plugin_config.py` — config registration and
  cache/compilation defaults.
- `vllm_iluvatar/ilu_patch/general_patches/patch_rwkv7.py` — maps
  `RWKV7ForCausalLM` to the plugin config handler and registers the config.
- `tests/models/rwkv7/rwkv7_cpu_reference_check.py` — CPU parity and
  checkpoint coverage check.
- `scripts/serve_xiaoke.sh` — serving launcher for 3B/13B.

Existing files touched:

- `vllm_iluvatar/ilu_register/__init__.py` — adds
  `vllm_iluvatar.models.rwkv7` to `_OOT_MODEL_PACKAGES`.
- `vllm_iluvatar/__init__.py` — registers `rwkv7` with `transformers.AutoConfig`
  at platform activation so `config.json` loads without
  `--trust-remote-code`.

## 3. vLLM integration

### 3.1 State and metadata

Each `RWKV7Block` is a `MambaBase` layer with `mamba_type=LINEAR`.  Its three
states are exposed as one `MambaSpec` in the fixed order
`(attn_shift, recurrent, ffn_shift)`.  All three are FP32 and use the temporal
copy function (`get_temporal_copy_spec`), so vLLM's generic state cache
allocation, block-aligned state copying, and prefix caching work without core
changes.

Metadata comes from the community `LinearAttentionMetadata`:
`num_decodes`, `num_prefills`, `query_start_loc`, `seq_lens`, and
`state_indices_tensor`.  The model computes
`context_len = seq_len - query_len` per request:

- `context_len == 0` → start from zero state (new request or first chunk);
- `context_len > 0` → read state from the request's state slot (continuation,
  chunked prefill, prefix-cache hit, or normal decode).

This also handles the subtle case where vLLM classifies a brand-new
one-token prompt as a decode request (`seq_lens == 1`): its slot is zeroed
before use instead of consuming stale data from a previous request.

### 3.2 Cache modes and runner

| Feature | Status |
| --- | --- |
| `mamba_cache_mode=none` (no prefix caching) | Supported; `mamba_block_size=max_model_len` |
| `mamba_cache_mode=align` (`--enable-prefix-caching`) | Supported; scheduler splits prefill at block boundaries and the V1 runner copies state between blocks |
| `mamba_cache_mode=all` | Rejected with `NotImplementedError` (vLLM 0.27.1 lacks the required checkpoint metadata) |
| Model Runner V1 | Default for attention-free models; supported |
| Model Runner V2 | Not default; explicit `VLLM_USE_V2_MODEL_RUNNER=1` is wired to `MambaHybridModelState` for align state migration |
| Compile / CUDA graph | Disabled by default for RWKV7 (eager).  `VLLM_ILUVATAR_RWKV7_ENABLE_COMPILE=1` keeps explicit user settings, but compiled/full-graph paths are not yet validated |
| Tensor parallelism | Head-sharded projections/LoRAs; state shape uses `num_heads / TP`; 3B tested structurally at TP=1, 13B designed for TP=2 |
| Pipeline parallelism | Unsupported (explicit error) |
| Speculative decoding | Unsupported (explicit error) |
| LoRA adapters | Unsupported (explicit error) |
| KV transfer / PD disaggregation | Not supported by this model integration |

The `RWKV7ModelConfig` handler extends vLLM's in-tree `MambaModelConfig`:

- prefix caching enabled → default `mamba_cache_mode=align`,
  `mamba_block_size=cache_config.block_size`;
- prefix caching disabled → `mamba_cache_mode=none`,
  `mamba_block_size=max_model_len`;
- user compile/CUDA-graph defaults are overridden to eager unless
  `VLLM_ILUVATAR_RWKV7_ENABLE_COMPILE=1`.

### 3.3 Weight loading

The XiaoKe checkpoints use the canonical HF names (`model.embed_tokens.weight`,
`model.layers.N.attn.w_lora.lora.0.weight`, ...).  The plugin modules use the
same names and shapes, so `AutoWeightsLoader` loads them directly with no
alias/transpose table.  The CPU check validates that all 1,059 tensors of the
3B checkpoint and all 2,016 tensors of the 13B checkpoint are covered with
matching shapes.

## 4. Launching

Inside the SDK 5.0.0 development container:

```bash
# 3B, single GPU, prefix caching (align)
/mnt/data/Codes/vllm-iluvatar/scripts/serve_xiaoke.sh 3b

# 13B, 2 GPUs
/mnt/data/Codes/vllm-iluvatar/scripts/serve_xiaoke.sh 13b

# First correctness pass without prefix caching
RWKV7_PREFIX_CACHING=0 /mnt/data/Codes/vllm-iluvatar/scripts/serve_xiaoke.sh 3b
```

Equivalent explicit command for 3B:

```bash
vllm serve /hikscale/models/XiaoKe/Xiaoke-5-3B-2611 \
  --served-model-name xiaoke-5-3b \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 32768 --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code --enforce-eager \
  --enable-prefix-caching --mamba-cache-mode align
```

### Tokenizer and chat template notes

The checkpoints do not ship `tokenizer.json`; they use the custom
`RwkvTokenizer` in `hf_rwkv_tokenizer.py` with `auto_map`.  Pass
`--trust-remote-code` so the tokenizer code in the model directory can be
loaded.  The config itself is registered natively by the plugin and does not
need remote code.

- EOS = 65531 (`<|im_end|>`); BOS/PAD = 65532 (`<|endoftext|>`).
- 3B-2611's embedded `tokenizer_config.json` template is identical to its
  `chat_template.jinja` (the older 2026-08 protocol; it does **not** read
  `enable_thinking`).
- 13B-2608's `tokenizer_config.json` embeds the older template while
  `chat_template.jinja` is a newer 2026-09-20 template with XML `<invoke>`
  tool calls and `enable_thinking` support.  vLLM/HF uses the embedded
  template unless `--chat-template /hikscale/models/XiaoKe/Xiaoke-5-13B-2608/chat_template.jinja`
  is passed.  Choose the template matching your client protocol and keep it
  fixed when prefix caching is enabled.
- vLLM 0.27.1 has no built-in parser for XiaoKe's `<think>` blocks or its
  JSON/XML `<tool_call>` formats.  Responses may expose these markers as text
  until a matching reasoning/tool parser plugin is supplied.

## 5. Verification

CPU parity and checkpoint coverage (no GPU required):

```bash
cd /mnt/data/Codes/vllm-iluvatar
PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_cpu_reference_check.py
```

The check compares the plugin model against the checkpoint's
`modeling_rwkv7.py` for:

- single-request prefill and decode;
- packed prefill over two requests;
- batched decode;
- continuation prefill consuming saved state;
- a fresh one-token request classified as decode with a stale state slot;
- all checkpoint tensor names and shapes for 3B and 13B.

Last result in the SDK 5.0.0 container: all comparisons passed (exact match
for single-request/packed prefill and states; max abs difference ≤ 7.2e-7 for
batched decode/continuation).

## 6. Known limitations and next steps

1. **GPU runtime requires CoreX SDK 5.0.0 kernel driver.** The current node06
   host runs CoreX 4.4.0.  The official SDK 5.0.0 image imports torch 2.10 and
   vLLM 0.27.1, and the plugin builds against SDK 5.0.0, but device execution
   reports an unsupported driver/runtime combination until the 5.0.0 kernel
   driver is installed.  Do not treat CPU parity tests as end-to-end GPU
   verification.
2. **Performance.** Prefill uses a per-sequence, per-token Python loop; decode
   is vectorised over requests but still uses unfused PyTorch elementwise
   math.  This is expected to be slow on BI-V150.  Next optimisations (behind
   flags, preserving the same state interface): chunked/parallel recurrent
   scan, fused q/k/v/LoRA projections, fused token-shift/epilogue, and CoreX
   Triton kernels.
3. `all` prefix-cache mode, speculative decoding, pipeline parallelism, LoRA,
   KV connectors, and CUDA graph capture are not implemented.
4. Reasoning/tool-call parsers and a standalone tokenizer mode (avoiding
   `--trust-remote-code`) are follow-up work.
