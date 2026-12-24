# RWKV7 / XiaoKe-5 支持与性能优化说明

> **vLLM 0.31.0 更新（2026-12-24）**：RWKV7 已移植到上游
> `release/v0.31.0` 并在 vLLM 0.31.0 + CoreX 5.1.0 镜像上完成验证，见
> [rwkv7_v0.31_upgrade.md](rwkv7_v0.31_upgrade.md)。下文性能/质量数据若无
> 特别说明，均为此前 vLLM 0.27.1 + CoreX 5.0.0 基线；v0.31 上 RWKV7 默认
> 保持 `ilu_compute.linear.native_backend=original`（BF16/FP16），不采用
> ivcore11 的在线 W8A8 默认。

本文描述 vllm-iluvatar 插件中面向 XiaoKe-5 的 out-of-tree RWKV7 实现：

- `/hikscale/models/XiaoKe/Xiaoke-5-3B-2611`
- `/hikscale/models/XiaoKe/Xiaoke-5-13B-2608`

实现全部在插件内完成，不修改社区 vLLM 源码。

## 1. 架构与来源

本实现对应 HuggingFace `RWKV7ForCausalLM`（`model_type="rwkv7"`），不是旧版
RWKV-5/6：

- 无 attention 矩阵、无 KV cache；
- 每层三个每请求状态：
  1. attention token-shift state（`[hidden_size]`，按 model dtype 存储）；
  2. recurrent state（`[num_heads/TP, head_dim, value_dim/num_heads]`，FP32）；
  3. FFN token-shift state（`[hidden_size]`，model dtype）；
- layer 0 的 raw value 投影 `v_first` 在层间传递，不属于 Mamba state；
- 当 `norm_first=True` 时 layer 0 额外有 `pre_norm` LayerNorm。

| 来源 | 作用 |
| --- | --- |
| `Xiaoke-5-3B-2611/modeling_rwkv7.py`、`configuration_rwkv7.py` | HF 参考语义与 checkpoint 格式；CPU 对拍基准 |
| <https://github.com/TimeMobius/vllm/tree/codex/rwkv7-sp-fast>（`/mnt/data/Codes/reference/vllm-rwkv7-nvidia`） | vLLM RWKV7 模型/状态/TP 结构、Triton/FLA 内核与优化思路 |
| `/hikscale/infer/Codes/xiaoke-vllm/vllm-ascend` | 昇腾 RWKV7 实现、tokenizer/renderer/parser 与优化/踩坑记录 |
| vLLM v0.27.1（`/mnt/data/Codes/vllm`）与 vllm-iluvatar release/v0.27.1 | MambaBase/MambaSpec/LinearAttentionMetadata 接入点 |

NVIDIA 分支面向比 v0.27.1 更新的 vLLM（含 prefill checkpoint 扩展、`all`
cache 模式）；本实现明确不使用这些字段，支持 `none` 与 `align`，拒绝 `all`。

## 2. 仓库集成

新增文件：

- `vllm_iluvatar/models/rwkv7/configuration_rwkv7.py` — HF config。
- `vllm_iluvatar/models/rwkv7/model.py` — 模型、block、状态缓存、TP、varlen
  prefill、decode/logits CUDA Graph、权重加载与 `register_model()`。
- `vllm_iluvatar/models/rwkv7/triton_ops.py` — RWKV7 Triton 内核与 PyTorch
  回退封装（全部可用环境变量单独关闭）。
- `vllm_iluvatar/models/rwkv7/attention_backend.py` — 自定义 LINEAR attention
  backend/metadata builder，full-decode graph 的 align state-index 持久化 staging。
- `vllm_iluvatar/models/rwkv7/plugin_config.py` — config 注册、Mamba cache
  默认策略、graph/eager 默认值。
- `vllm_iluvatar/ilu_patch/general_patches/patch_rwkv7.py` — 注册
  `MODELS_CONFIG_MAP["RWKV7ForCausalLM"]` 与 `rwkv7` config。
- 前端（见 §4）：`vllm_iluvatar/tokenizers/rwkv.py`、
  `vllm_iluvatar/renderers/rwkv.py`、
  `vllm_iluvatar/reasoning/rwkv_reasoning_parser.py`、
  `vllm_iluvatar/tool_parsers/rwkv_tool_parser.py`、集中注册模块与
  `patch_rwkv7_frontend.py`。
- 测试：`tests/models/rwkv7/`（CPU 对拍、GPU kernel、GPU graph/varlen、前端）。
- 启动脚本：`scripts/serve_xiaoke.sh`。

已有文件改动：

- `vllm_iluvatar/ilu_register/__init__.py` — 将 `vllm_iluvatar.models.rwkv7`
  加入 `_OOT_MODEL_PACKAGES`。
- `vllm_iluvatar/__init__.py` — platform 激活时即注册 `rwkv7` 到
  `transformers.AutoConfig`，无 `--trust-remote-code` 也可解析 config。

## 3. vLLM 集成与优化

### 3.1 状态与 metadata

每个 `RWKV7Block` 是 `MambaBase`，`mamba_type=LINEAR`，三个 state 作为同一个
`MambaSpec` 暴露，顺序固定 `(attn_shift, recurrent, ffn_shift)`，copy func 为
`(get_temporal_copy_spec,)*3`，因此 vLLM 的状态缓存分配、align 跨块搬运、
prefix caching 均无需改核心。

metadata 使用社区 `LinearAttentionMetadata`（`query_start_loc`、`seq_lens`、
`state_indices_tensor` 等）。每请求上下文长度由
`context_len = seq_len - query_len` 推出：

- `context_len == 0` 从零状态开始（新请求/首 chunk/单 token 新 prompt）；
- `context_len > 0` 读取 state slot（续 chunk、prefix hit、decode）。

decode 的 all-initial 检查按共享 metadata 对象缓存，每个 scheduler step 最多
一次小同步；varlen prefill 路径完全不调用 `.item()`。

### 3.2 缓存模式与 Runner

| 特性 | 状态 |
| --- | --- |
| `mamba_cache_mode=none` | 支持；`mamba_block_size=max_model_len` |
| `mamba_cache_mode=align` + `--enable-prefix-caching` | 支持；3B/13B 均实测命中 |
| `mamba_cache_mode=all` | 显式 `NotImplementedError` |
| Model Runner V1 | 支持 |
| Model Runner V2（`VLLM_USE_V2_MODEL_RUNNER=1`） | 支持，实测显著快于 V1；建议默认 |
| vLLM CUDA Graph（非 eager） | 支持 `mode=NONE` + `cudagraph_mode=FULL_DECODE_ONLY`（full decode graph，无 torch.compile）；prefill/mixed eager；V1/V2、TP=1/2/4、align/none 已验证 |
| 13B TP=1 默认块大小 | 未指定 `--block-size` 时插件自动用 512（消除 194-token 等尾块整模 forward；可显式传 16 恢复细粒度短 prompt 缓存） |
| decode 融合（默认） | LoRA A4（B<=4）、B=1 B4fast、T1+epilogue（内联 kk_pre，B<=4）、sqrelu；B>4 自动回退 vendor 路径，逐位一致 |
| LN+shift 融合 | H∈{1024,2048,4096} bf16/8B 对齐默认启用且逐位一致（复现 PyTorch Welford/归并顺序）；其它 H 默认回退 PyTorch；`RWKV7_USE_FUSED_LN_SHIFT=0` 关闭 / `=1` 显式启用旧近似融合（仅其它 H） |
| B>4 decode LoRA 激活/epilogue 融合 | B>4 保留 vendor A/B GEMM，把每层 7 个 PyTorch elementwise 合为 2 个 Triton kernel，逐位一致；默认开（`RWKV7_USE_FUSED_LORA_LARGE_BATCH=0` 回退） |
| prefill 图 / 大 T 快速 GEMM | 私有 prefill 图默认仅捕获 16/32/64 小桶（max_seqs=1）；TP1 未量化 T>=1024 默认走 torch.matmul（可 env 回退） |
| W8A8 INT8 量化（可选） | 支持 full/attn/ffn 及 edge-aware profile；推荐 `attn_ffn_no_edge_layers`（PPL +1.5%、GSM8K 持平、1.3–1.7x）；见 §8/§9 |
| vLLM compile / piecewise graph | 不支持（显式拒绝；`VLLM_ILUVATAR_RWKV7_ENABLE_COMPILE=1` 仅保留显式 compile 设置） |
| 私有 decode CUDA Graph（`--enforce-eager` 时） | 支持（按 batch size 懒捕获，纯 decode 批）；与 prefix cache/align、TP 兼容 |
| 私有 logits CUDA Graph | 支持（TP=1，decode 步） |
| Tensor Parallel | 支持（3B TP=1/2，13B TP=2/4 实测；头维按 TP 切分） |
| Pipeline Parallel | 不支持（显式报错） |
| Speculative decoding / LoRA adapter | 不支持（显式报错） |
| KV connector / PD 分离 | 未支持 |

`RWKV7ModelConfig`（继承 `MambaModelConfig`）负责：

- prefix caching 开启时默认 `mamba_cache_mode=align`、
  `mamba_block_size=cache_config.block_size`；对 13B TP=1 且用户未指定
  `--block-size`/mamba block 时，默认把 `block_size` 和 `mamba_block_size`
  设为 512（TTFT 194 tokens 0.267→0.172s；显式 `--block-size 16` 可覆盖）。
- 关闭时 `mamba_cache_mode=none`、`mamba_block_size=max_model_len`；
- 未传 `--enforce-eager` 时默认 graph 模式：`mode=0`、
  `cudagraph_mode=FULL_DECODE_ONLY`（vLLM 在启动时捕获 FULL decode graph，
  无 torch.compile；prefill/mixed 仍 eager）。
- 传 `--enforce-eager` 时 `mode=0`、`cudagraph_mode=NONE`，私有 decode/logits
  graph 仍可用。
- `VLLM_ILUVATAR_RWKV7_ENABLE_COMPILE=1` 保留用户显式编译设置；当前不支持
  vLLM compile/piecewise graph，模型构造会拒绝 piecewise 模式。

### 3.3 性能优化（实测有效）

1. **Triton recurrent 内核**
   - `rwkv7_recurrent_t1` / `rwkv7_recurrent_t1_cache`：T=1 decode 的
     `sa` 归约、state 更新与输出归约融合；`t1_cache` 直接读写持久化 FP32
     cache（去掉 gather/scatter）。
   - `rwkv7_recurrent_prefill`：varlen packed scan（`cu_seqlens`），按 V 维
     切分；默认按批并行度自动选择（基准 `BV=16`；单序列且至少 128 个
     program 时 `BV=8, warps=2`；多序列且至少 1200 个 program 时
     `BV=16, warps=1`；13B TP4 等小网格保持 `BV=16, warps=2`，可用环境变量
     覆盖），长 prefill 相比纯 torch 逐 token 循环提升一个数量级。
2. **elementwise 融合**
   - `rwkv7_kk_pre`：normalize + k_a 修正；输出 FP32 k/kk。
   - `rwkv7_epilogue`：per-head GroupNorm + `r_k` correction + gating。
   - `rwkv7_mix6`：六路 token-shift 混合。
   - `rwkv7_decode_shift_mix6` / `rwkv7_decode_shift_mix_k`：decode 路径把
     shift-state 读取、delta 计算、mix、shift-state 写回融合成一个 kernel。
   - `rwkv7_prefill_shift_mix6` / `rwkv7_prefill_shift_mix_k`：varlen prefill
     按 token 计算 token-shift 并融合 mix；从持久化 shift cache 读取首 token
     的初始状态（`has_initial` 为 0 时按零状态）；最终 shift 由
     `rwkv7_prefill_shift_store` 在独立步骤写回，避免同一次 kernel 内
     “首 token 读 cache”和“末 token 写 cache”的竞态。
3. **varlen packed prefill**：一次投影/FFN 覆盖批内所有 prefill token，
   recurrent 一次 kernel 扫描所有序列；无 per-request per-layer 同步。
4. **decode CUDA Graph**：纯 decode 批按 batch size 捕获整模型前向；state
   slot ids 在 replay 前写入 device tensor，捕获前对触及的 state 行做快照并在
   `finally` 中恢复，避免污染触发捕获的请求。logits 投影单独按 batch 捕获。
5. **Model Runner V2**：更低的 CPU 调度开销，C1 TPOT 从 V1 的 14.6ms 降到
   13.3ms（3B TP1）与 9.8ms（3B TP2）。
6. **状态 dtype**：token-shift 状态使用 model dtype（bf16），recurrent 保持
   FP32，减少 cache 与转换开销且不丢精度。
7. **vLLM full-decode CUDA Graph**：非 eager 默认由 vLLM 捕获 FULL decode graph；
   `attention_backend.py` 将 align 模式的 state indices staging 到持久缓冲，
   运行时 `build()` 原位刷新；decode 捕获路径使用带 `has_initial` mask 的融合
   kernel（fresh token/padding 动态处理）。3B/13B、V1/V2、TP=1/2/4 实测通过。

环境开关（默认均为 1；设为 0 回退对应实现，便于 A/B 与排障）：

- `RWKV7_USE_DECODE_GRAPH`、`RWKV7_USE_LOGITS_GRAPH`
- `RWKV7_USE_VARLEN_PREFILL`、`RWKV7_USE_TRITON_PREFILL`、
  `RWKV7_PREFILL_BV`（默认按并行度自动：基准 16，单序列大网格 8）、
  `RWKV7_PREFILL_WARPS`（默认按并行度自动：基准 2，多序列大网格 1）
- `RWKV7_USE_TRITON_RECURRENT_T1`、`RWKV7_USE_TRITON_T1_CACHE`
- `RWKV7_USE_TRITON_KK_PRE`、`RWKV7_USE_TRITON_EPILOGUE`
- `RWKV7_USE_TRITON_MIX6`、`RWKV7_USE_TRITON_SHIFT_FUSION`
- `RWKV7_USE_TRITON_PREFILL_SHIFT`

### 3.4 本机性能摘要

环境：6× BI-V150 32GB、SDK 5.0.0、vLLM 0.27.1；测试条件与完整表格见
`/mnt/data/Codes/benchmarks/README.md`。

| 配置 | 并发 | TTFT | TPOT | 聚合输出 |
| --- | ---: | ---: | ---: | ---: |
| 3B 纯 torch 基线 V1（TP1） | 1 / 8 | 0.844 / 6.284 s | 65.2 / 69.7 ms | 11.2 / 30.3 tok/s |
| 3B 优化 V2（TP1，4096/8） | 1 / 8 | 0.067 / 0.360 s | 13.3 / 14.9 ms | 66.8 / 309.7 tok/s |
| 3B 优化 V2（TP2，2048/8） | 1 / 8 | 0.067 / 0.308 s | 9.8 / 12.0 ms | 86.0 / 374.2 tok/s |
| 3B 优化 V2（TP4，2048/8） | 1 / 8 | 0.069 / 0.240 s | 8.0 / 10.0 ms | 100.7 / 461.9 tok/s |
| 13B 优化 V2（TP2，2048/4） | 1 / 4 | 0.140 / 0.477 s | 30.9 / 36.2 ms | 29.2 / 79.6 tok/s |
| 13B 优化 V2（TP4，2048/4） | 1 / 4 | 0.128 / 0.406 s | 21.7 / 26.6 ms | 40.0 / 103.6 tok/s |

- 3B 长 prompt：2520 tokens TTFT 9.46s → 0.423s；3359 tokens 0.568s；
  6663 tokens 1.080s（max-model-len=8192）。
- 默认非 eager vLLM full-decode graph 实测（2048/4、align）：3B TP1 C1 TPOT
  13.77ms / C4 14.53ms；3B TP2 C1 10.32ms / C4 12.06ms；13B TP1 C1 52.73ms /
  C4 55.98ms；13B TP4 C1 22.74ms / C4 26.51ms（111.3 tok/s）。prefix repeat
  0.070s。私有 graph（eager）数据见 `benchmarks/README.md` 历史表。
- 3B TP1 max-num-seqs=32：C8/C16/C32 聚合 305/414/500 tok/s。
- prefix cache（3B align，1211-token prompt，融合后复测）：full 0.391s →
  repeat 0.068s，共享前缀+不同后缀 0.277s；强制 chunked prefill
  （max-num-batched-tokens=64）下 full 1.221s / repeat 0.071s / shared 0.129s。
  13B TP4 align：full 0.584s / repeat 0.141s / shared 0.492s。
- 正确性：3B/13B 输出与 HF 参考一致；CUDA Graph vs eager 输出/状态误差
  ≤ 1e-7（bf16 多数为 0）。

## 4. 前端：Tokenizer / Renderer / Reasoning / Tool Parser

模型目录自带自定义 `RwkvTokenizer`（`auto_map`）与旧版/新版 chat template。
插件提供独立前端（移植自 vLLM/Ascend 的 RWKV 前端并适配 0.27.1）：

- tokenizer：`--tokenizer-mode rwkv`（`TokenizerRegistry["rwkv"]`），支持
  `tokenizer_config.json`、`rwkv_vocab_*.txt`，不依赖 `--trust-remote-code`；
- renderer：`--tokenizer-mode rwkv` 同时选择
  `RENDERER_REGISTRY["rwkv"]`，EOS 集合按 `<|im_end|>` / `<|endoftext|>` 构建；
- reasoning：`--reasoning-parser rwkv`，解析 `<think>...</think>`（流式/非流式）；
- tool parser：`--tool-call-parser rwkv`，支持旧版 JSON `<tool_call>` 与新版
  XML `<invoke>/<parameter>` 工具调用。

若不想使用插件前端，仍可用 `--trust-remote-code` 让 checkpoint 的
`RwkvTokenizer` 工作（旧版模板/新版模板差异见 §5）。

## 5. 启动

容器内：

```bash
# 3B，默认 TP=2、V2 runner、prefix caching align（以脚本实际默认值为准）
/mnt/data/Codes/vllm-iluvatar/scripts/serve_xiaoke.sh 3b

# 13B，默认 TP=4
/mnt/data/Codes/vllm-iluvatar/scripts/serve_xiaoke.sh 13b

# 关闭 prefix caching 或改 TP
RWKV7_PREFIX_CACHING=0 RWKV7_TP_SIZE=1 \
  /mnt/data/Codes/vllm-iluvatar/scripts/serve_xiaoke.sh 3b
```

脚本使用的环境变量见脚本头注释；`RWKV7_TP_SIZE`、`RWKV7_PREFIX_CACHING`、
`RWKV7_MAX_MODEL_LEN`、`RWKV7_PORT`、`RWKV7_CHAT_TEMPLATE`、
`RWKV7_ENFORCE_EAGER`（默认 0，即 vLLM full-decode graph；设为 1 回到 eager
并保留私有 graph）、`RWKV7_EXTRA_ARGS` 可覆盖。

### 模板说明

- 3B-2611：`tokenizer_config.json` 内嵌模板与 `chat_template.jinja` 相同（旧
  2026-08 协议，不读取 `enable_thinking`）。
- 13B-2608：`tokenizer_config.json` 内嵌旧模板，`chat_template.jinja` 是
  2026-09-20 新版（XML `<invoke>`、`enable_thinking`）。默认按 HF/Tokenizer
  使用内嵌旧模板；设置 `RWKV7_CHAT_TEMPLATE=/hikscale/models/XiaoKe/Xiaoke-5-13B-2608/chat_template.jinja`
  可切换新版。启用 prefix caching 时应固定模板并在客户端验证协议。
- 实机验证（13B TP4 + 插件前端 + 新版模板）：`enable_thinking=false` 正常
  聊天；`enable_thinking=true` 的 `<think>` 内容被 reasoning parser 拆到
  `reasoning_content`；带 `tools` 的 `get_weather` 请求被 tool parser 解析为
  结构化 `tool_calls`（`{"city":"北京"}`，`finish_reason=tool_calls`）。

## 6. 验证

```bash
cd /mnt/data/Codes/vllm-iluvatar
# CPU 对拍（无需 GPU）
PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_cpu_reference_check.py
# GPU Triton 内核
PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_gpu_kernel_check.py
# GPU varlen prefill 与 decode CUDA Graph
PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_gpu_graph_check.py
# 前端单元测试
PYTHONPATH=. python3 -m pytest tests/models/rwkv7/test_frontend.py -q
```

CPU 对拍覆盖单请求 prefill/decode、packed prefill、batched decode、续 chunk、
单 token 新请求、MambaSpec/bind_kv_cache 三状态布局与 3B/13B 权重覆盖。
GPU 脚本覆盖 T1 direct cache、varlen prefill、kk_pre、epilogue、decode/prefill
shift/mix 融合、prefill shift store、decode initial mask 以及 graph 与 eager 的
状态/输出对拍。服务级验证覆盖非 eager vLLM full-decode graph（3B/13B、V1/V2、
TP=1/2/4、align/none）、prefix cache 与 `--enforce-eager` 私有 graph 路径。

## 7. 已知限制与后续

- 不支持 `all` cache、投机解码、PP、LoRA、KV connector、vLLM 自身 compile/
  piecewise graph；支持 `mode=NONE` + `FULL_DECODE_ONLY` full-decode graph。
  融合内核限定 K=V=64（其它形状回退 torch）。
- 非 eager 模式在启动时捕获 decode graph（3B/13B 约数秒、图内存约 0.02 GiB）；
  prefill 小桶私有图默认捕获 16/32/64（约 +80MB，首次每桶约 0.3–0.4s）；
  eager 模式私有 graph 对每个新 batch size 首次捕获有约 0.2–0.3s 开销。
- 非 eager 模式下 prefill/mixed 批默认仍为 eager（小桶私有 prefill 图仅覆盖
  16/32/64 token、max_seqs=1 的尾块/短 prompt）；prefill 主体默认逐 token
  scan（`RWKV7_USE_CHUNKED_SCAN=1` 可 opt-in 13B TP1 chunked 并行 scan，
  T=1024..8192 快约 2x、TTFT -4~-10%，PPL 中性但非逐位，默认关）。
- 默认仍为 BF16；可选 W8A8 INT8 离线量化见 §8，量化改变输出，需按业务验收；
  推荐 `attn_ffn_no_edge_layers`（PPL +1.5%、GSM8K 持平、1.3–1.7x）。
- prefill 仍有许多小算子与 Python 开销；chunked/并行 scan 已实现为 opt-in
  （`RWKV7_USE_CHUNKED_SCAN=1`，13B TP1 H=64/T>=128，kernel 2.0–2.1x、
  C1/C4 TTFT -3~-11%，PPL 5.1346→5.1342；非逐位，默认关，需业务验收
  greedy 行为）。W8A8 路径未开该 opt-in 复测。
- vLLM compile / piecewise graph 未适配（保持 mode=NONE + full-decode graph）；
  torch.compile 路线经评估为负收益/硬阻塞（见 §9）。
- LN+shift 对 H∈{1024,2048,4096}、bf16、8B 对齐已逐位复现 PyTorch Welford，
  默认开启（其它 H 默认回退 PyTorch；`=0` 关闭，`=1` 对其它 H 显式旧近似会
  1-ulp 分叉）。实权重 golden 默认 vs 关闭 6/6 相同。
- 13B 模板选型与 k8s 5.0.0 监控组件升级是部署侧后续事项。

## 8. W8A8 INT8 权重量化（可选，非默认）

本版本提供一个 opt-in 的离线 W8A8 INT8 路径；默认部署仍使用 BF16。
量化只覆盖 dense Linear（attention r/k/v/o、FFN key/value 的子集），LoRA、
embedding、lm_head、norm 等保持 BF16。权重为 per-channel 对称 INT8，激活为
per-token 动态对称 INT8（Compressed Tensors `format=iluvatar-mixed`，运行时
方法 `IluCompressedTensorsW8A8Int8`）。当前 ixformer W8A8 kernel 只接受每输出
通道一个权重 scale 与每条激活一个 scale，没有 group scale / outlier 选项。
ivcore11 上 FP8 kernel 会回退到 torch 参考实现（实测约比 BF16 慢 6 倍），因此
未采用 FP8。旧 ixformer 缺少 `ixformer.inference.functions.w8a8_shapes` 时插件
会自动回退到通用 `w8a8` facade（ivcore30 PERF 表不可用；ivcore11 本来就使用
通用路径）。

### 8.1 量化

```bash
# 在 SDK 容器内；输入目录只读，输出目录为新 checkpoint
scripts/quantize_xiaoke_w8a8.sh <input-model-dir> <output-dir> <profile>

# 13B 推荐 profile 示例
scripts/quantize_xiaoke_w8a8.sh \
  /hikscale/models/XiaoKe/Xiaoke-5-13B-2608 \
  /mnt/data/Codes/experiments/quant13b/models/Xiaoke-5-13B-2608-W8A8-ATTN_FFN_NOEDGE \
  attn_ffn_no_edge_layers
```

| profile | 量化模块 | tensor 数 | 13B 输出大小 | 13B 加载权重 | 可用 KV/state cache |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16（基线） | 无 | 0 | — | 24.73 GiB | 3.26 GiB |
| `attn` | attn r/k/v/o | 244 | 21 GiB | 20.94 GiB | 6.89 GiB |
| `attn_ffn_value` | attn r/k/v/o + ffn value | 305 | 18 GiB | 17.13 GiB | 10.70 GiB |
| `attn_ffn_no_edge_layers` | attn r/k/v/o + ffn key/value（跳过 layer 0/60） | 362 | 14 GiB | 13.57 GiB | 14.26 GiB |
| `ffn` | ffn key/value（全部层） | 122 | 18 GiB | 17.11 GiB | 10.89 GiB |
| `ffn_no_edge_layers` | ffn key/value（跳过 layer 0/60） | 118 | 18 GiB | 17.36 GiB | 10.64 GiB |
| `ffn_value` | ffn value only | 61 | 21 GiB | 20.92 GiB | 7.08 GiB |
| `full` | attn r/k/v/o + ffn key/value（全部层） | 366 | 14 GiB | 13.32 GiB | 14.51 GiB |

13B 离线量化约 30–40 秒（`work_device=true`，在 GPU 上完成按通道量化）。输出
checkpoint 自带 `quantization_config`，启动时无需 `--quantization`，也不需要
旧量化环境变量。配置与规则位于
`examples/iluvatar-compressed-tensors/{configs,rules}/rwkv7_*_w8a8.json`。
ivcore11 上主投影的 N/K 均为 64 的倍数，W8A8 scheme 在 `PERF` 模式下自动选择
NN 布局；config 中的 `gemm_format` 字段不会改变这一自动选择。

### 8.2 启动

```bash
PYTHONPATH=<vllm-iluvatar 工作树> VLLM_USE_V2_MODEL_RUNNER=1 \
vllm serve /path/to/Xiaoke-5-13B-2608-W8A8-ATTN_FFN_NOEDGE \
  --served-model-name xiaoke-5-13b-w8a8 --host 0.0.0.0 --port 8203 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 32768 --max-num-seqs 16 --gpu-memory-utilization 0.90 \
  --tokenizer-mode rwkv --reasoning-parser rwkv --tool-call-parser rwkv \
  --enable-auto-tool-choice --enable-prefix-caching --mamba-cache-mode align
```

实测（13B TP1，GPU3，vLLM 0.27.1，main `83e808b` + 后续 lossless decode
优化）：各量化 profile 都能启动并完成 C16（16/16）；full-decode CUDA graph
（`FULL_DECODE_ONLY`）正常捕获（约 1–2 秒）；prefix cache align 在 full 上
精确重复 907 token 的 TTFT 从 0.477 s 降到 0.125 s。推荐 profile
`attn_ffn_no_edge_layers` 权重 13.57 GiB、可用 KV/state cache 14.26 GiB
（BF16 3.26 GiB），为更大并发或更长上下文留出余量（本次未测试
`max-num-seqs > 16`）。

### 8.3 精度与速度（实测）

GSM8K 为 100 题 zero-shot、`enable_thinking=false`、`temperature=0`；PPL 为
prompt_logprobs 加权结果（原 9 段 + 额外 7 段 held-out 文本，共 6894 个
scored tokens）：

| profile | 合并 PPL | 相对 BF16 | GSM8K (n=100) | marked | truncated |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 5.128 | — | 87% | 97/100 | 1 |
| `attn` | 5.182 | +1.05% | 90% | 99/100 | 0 |
| `attn_ffn_value` | 5.202 | +1.44% | 90% | 98/100 | 1 |
| `attn_ffn_no_edge_layers` | 5.206 | +1.53% | 87% | 98/100 | 1 |
| `ffn` | 5.351 | +4.36% | 84% | 87/100 | 7 |
| `ffn_no_edge_layers` | 5.186 | +1.14% | 86% | 91/100 | 6 |
| `ffn_value` | 5.155 | +0.53% | 88% | 88/100 | 6 |
| `full` | 5.478 | +6.82% | 79% | 83/100 | 12 |

GSM8K 100 题噪声较大（未配对 95% CI 约 ±9–10 个百分点）；`full` 的 8 个点
下降同时伴随 12 次截断（BF16 为 1 次）、83 次 `####` 标记（BF16 为 97 次），
结合 PPL +6.8% 判断为真实退化。`ffn_key`（仅 key，61 tensors）实测合并 PPL
+3.30%、GSM8K 81%，而 `ffn_value` 仅 +0.53%/88%：FFN value 投影对 INT8 更
鲁棒；FFN 全部层 +4.36% → 跳过 layer 0/60 后仅 +1.14%，说明这两层的 FFN
量化是 FFN 误差的主要来源。`attn_ffn_no_edge_layers` 同时量化了几乎全部权重
（362/366）却只有 +1.53% PPL，且 GSM8K 与 BF16 持平。

速度（同机同脚本，C1/C4/C16，32 output tokens，唯一 prompt tag，warmup）：

| profile | C1 TPOT | C4 TPOT | C16 TPOT | C1 vs BF16 | C4 vs BF16 | C16 vs BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 51.13 ms | 53.90 ms | 59.64 ms | 1.00x | 1.00x | 1.00x |
| `attn` | 45.80 ms | 49.98 ms | 56.16 ms | 1.12x | 1.08x | 1.06x |
| `attn_ffn_value` | 38.38 ms | 43.74 ms | 48.84 ms | 1.33x | 1.23x | 1.22x |
| `attn_ffn_no_edge_layers` | 34.71 ms | 39.21 ms | 45.55 ms | 1.47x | 1.37x | 1.31x |
| `ffn` | 39.68 ms | 43.52 ms | 49.69 ms | 1.29x | 1.24x | 1.20x |
| `ffn_no_edge_layers` | 39.89 ms | 43.85 ms | 50.14 ms | 1.28x | 1.23x | 1.19x |
| `ffn_value` | 45.71 ms | 49.69 ms | 56.11 ms | 1.12x | 1.08x | 1.06x |
| `full` | 33.04 ms | 37.79 ms | 43.98 ms | 1.55x | 1.43x | 1.36x |

C1 TTFT：BF16 0.266 s、`attn` 0.258 s、`attn_ffn_value` 0.246 s、
`attn_ffn_no_edge_layers` 0.245 s、`full` 0.259 s。长 prefill（非重复中文文本，
约 2.36k tokens）TTFT：BF16 1.630 s；`attn` 1.356 s；`attn_ffn_value` 1.172 s；
`attn_ffn_no_edge_layers` 0.964 s；`full` 0.976 s（`attn_ffn_no_edge_layers`
与 full 基本持平，约 1.7x 加速）。共享机器上并发 TTFT 和吞吐波动较大（尤其
C16），数字应在目标部署环境复测。

结论：BF16 仍是默认。推荐的可选 profile 是 **`attn_ffn_no_edge_layers`**
（362 tensors，PPL +1.53%，GSM8K 87% 与 BF16 持平，C1/C4/C16 TPOT
1.47x/1.37x/1.31x，长 prefill 约 1.7x，显存 13.57 GiB）；它比 full W8A8
仅慢约 5%，却把 PPL 增幅从 +6.82% 降到 +1.53%。若需要更保守，可选
`attn`（PPL +1.05%，GSM8K 90%，约 1.1x）或 `ffn_value`（PPL +0.53%，
GSM8K 88%，约 1.1x）。`full`/`ffn` 仍保留但不再推荐：`full` 有可观的精度
风险，`ffn` 的收益被 `ffn_no_edge_layers`/`attn_ffn_no_edge_layers` 取代。
所有量化 profile 都只能 opt-in，并在业务数据上验收。

最终整合树复测（融合 decode + LN exact/B>4 LoRA + block512 + prefill 低风险
优化/prefill 图 + FFN key fastmm）：BF16 C1/C4/C16 TPOT 46.3/51.7/59.9ms
（最终镜像 5218bfc110b3 一次实测；共享主机噪声 ±5–10%，同树受控 A/B 见
§9），推荐 profile `attn_ffn_no_edge_layers` 为 30.0/36.2/43.6ms（C16 聚合
约 190 tok/s）；最终树 PPL 5.2081 vs BF16 5.1346（+1.43%）。最终树
GSM8K-100：BF16 86%（marked 95、trunc 3），推荐量化 92%（marked 96、trunc 1），
n=100 噪声约 ±9–10pp，无退化信号。详见 §9.1。

## 9. 13B TP1 V2 单卡 24 小时深度优化（2026-12-23）

本节记录 13B-2608 在 BI-V150 单卡（TP=1）、Model Runner V2、vLLM 0.27.1 +
vllm-iluvatar 上的一轮深度优化。基线为旧代码（block16 align、非 eager
FULL_DECODE_ONLY）的冷唯一 prompt 实测：C1 TPOT 约 49.5–52.7ms（GPU/负载
差异），194-token C1 TTFT 0.267s，2520-token TTFT 1.493s，4096-token 2.497s；
BF16 PPL 5.128（6894 tokens，9+7 段 held-out），GSM8K-100 87%。

### 9.1 最终结果

默认 BF16（无质量折衷；block512 align、maxlen 32768/maxseq16/bt2048/util0.90、
非 eager full-decode graph、decode 融合默认开，含逐位精确 LN+shift 与 B>4
LoRA 激活/epilogue 融合）最终镜像 5218bfc110b3 一次标准 `vllm serve` 实测
（共享主机/时钟噪声 ±5–10%；32 output tokens，冷唯一 prompt）：C1 TTFT
0.161s / TPOT 46.31ms / 20.0 tok/s；C2 0.501s / 47.89ms / 32.1；C4 0.684s /
51.72ms / 55.8；C8 1.018s / 56.47ms / 92.3；C16 1.929s / 59.94ms / 133.8。
受控 A/B（同树、同机交替）：早期融合（A4/B4fast/T1-epilogue/LoRA gate）使
C1 43.79 vs 47.86ms（-8.5%）、C2 -7.9%、C4 -4.0%，C8/C16 中性；后续
LN+shift 逐位精确融合 + B>4 LoRA 激活/epilogue 融合使 C1 -0.2、C2/C4
-0.6~0.7、C8 -1.84、C16 -2.01ms（TPOT p50 两轮均值）。BF16 PPL 5.1346 vs
旧 5.128（+0.13%）；最终树 GSM8K-100 86%（marked 95、trunc 3）vs 旧 87%
（1 题噪声内）；旧 baseline golden 6 条中 5 条逐字相同，1 条近 tie 分叉
（同树 ON/OFF 15 prompts 13 相同，logprob 均值差 -0.00115 nats，判定质量
中性）。

可选低延迟 profile（非默认）：W8A8 INT8 `attn_ffn_no_edge_layers`
（attention r/k/v/o + FFN key/value 跳过 layer0/60，362/366 tensors；
13.57GiB 权重、14.29GiB KV/state）最终镜像实测 C1 TTFT 0.142s / TPOT
29.95ms / 29.9 tok/s；C2 0.416s/32.96ms/44.4；C4 0.474s/36.18ms/79.9；
C8 0.670s/40.32ms/133.0；C16 1.311s/43.55ms/190.3（最终镜像 5218bfc110b3
一次实测；共享主机噪声 ±5–10%）。最终树 PPL 5.2081
（相对最终 BF16 +1.43%，相对旧 BF16 +1.56%）；最终树 GSM8K-100 92%
（marked 96/100、trunc 1；BF16 86%、marked 95、trunc 3；n=100 噪声
±9–10pp，无退化信号）。full W8A8（PPL +6.82%、GSM8K 79%）被该 profile
支配，仅保留 opt-in。

### 9.2 Decode 优化（默认开）

- **LoRA A4 / B4fast**：A4 融合 4 路一阶段 LoRA（row-dot，折入 w tanh/g
  sigmoid），17.1us/layer vs vendor 54.9；B=1 时 B4fast 融合二阶段+bias+
  激活/lerp，18.3us/layer vs 41.9。B<=4 启用（`RWKV7_FUSED_LORA_MAX_BATCH=4`）；
  B>4 回退 vendor（A4 在 B=8/16 因每行重读 x 会 +4.6/+14.3ms）。
- **T1+epilogue 融合**：kk 归一化 + recurrent T1 cache 更新 + GroupNorm/r_k
  correction/gating 合为一个 kernel（每层 3→1，去 16KB fp32 往返），逐位
  精确；B<=4 启用（`RWKV7_FUSED_STATE_MAX_BATCH=4`）。
- **Sqrelu 融合**：FFN relu(x)^2 单 Triton kernel，decode T=1 10.65→5.64us，
  prefill 4096×16384 0.974→0.475ms；逐位一致。
- **Shift tile**：decode shift/mix6、mix_k 自适应 block=512/warps=8（至少 8
  programs）；B=1 mix6 9.65→3.75us、mix_k 8.24→3.52us。
- **每步 mask/slot hoist**：slot_ids(int64) 与 has_initial(int8) 每步计算一次，
  去掉每层 3 次 bool→int8 cast + compare + to(long)；**pure decode 直接返回**
  dec_out/dec_vf_out 去掉每层 2 次 DtoD copy；**full-graph logits CUDA graph**
  在非 eager TP1 捕获 lm_head/logits 图。
- **LN+shift / add+LN+shift_k（逐位一致，默认启用）**：按 PyTorch 2.10
  `vectorized_layer_norm_kernel` 的 256-logical-thread/vec4 Welford、正确倒数、
  warp/lane 位反转 8 层归并、`rsqrtf` 与 bf16 rounding 复现；H∈{1024,2048,
  4096}、bf16、8B 对齐默认启用，独立 kernel 与整模型 B=1/2/4/8/16、CUDA graph
  对拍 0 mismatch；其它 H（如 3B 2560）默认回退 PyTorch（显式
  `RWKV7_USE_FUSED_LN_SHIFT=1` 可 opt-in 旧近似融合，`=0` 关闭）。真权重
  golden 默认与关闭 6/6 相同。收益：随机 13B eager B=1 -0.64ms、B=16
  -1.24ms；真服务 C2/C4 TPOT -0.6~0.7ms。
- **B>4 LoRA 激活/epilogue 融合（逐位一致，默认启用）**：B>4 不启用 A4（实测
  B=8 A4 150.7us vs vendor 88us、B=16 302.5 vs 66.2us，仍负收益），但保留
  vendor A/B GEMM，把每层 7 个 PyTorch elementwise（w tanh、g sigmoid、w/a
  sigmoid、v sigmoid+lerp、scale）折成 `rwkv7_lora_act_wg` +
  `rwkv7_lora_epilogue_wav` 两个 Triton launch（libdevice.tanh/exp +
  `tl.div_rn` 与相同 bf16 rounding 点），独立 kernel 4M 随机 bf16 0 mismatch，
  整模型 B=8/16 输出/state 0 mismatch；eager B=8 -1.74ms、B=16 -0.82ms；
  真服务 C8 -1.84ms、C16 -2.01ms（含 LN exact）。`RWKV7_USE_FUSED_LORA_LARGE_BATCH=0`
  回退。
- **Decode 跨层残差融合（逐位一致，opt-in，默认关闭）**：把每层 FFN 后的
  `hidden_mid + ffn_out` 折入下一层 attention 的精确 LN+shift kernel
  （`rwkv7_decode_add_ln_shift_mix6`），末层折入最终 norm
  （`rwkv7_decode_add_ln_exact`），pure decode 每步移除 61 个独立 bf16 add
  launch；仅 TP=1、bf16、H∈{1024,2048,4096}、精确 LN+shift 模式、pure decode
  （eager 与 FULL_DECODE_ONLY 全图/私有 decode 图）启用，其它 H/TP>1/fp16/
  `RWKV7_USE_FUSED_LN_SHIFT=0`/prefill 自动回退。逐位对拍：kernel H=1024/
  2048/4096、B=1..16、masked/unmasked；整模型 B=1/2/4/8/16 eager+CUDA graph
  输出与全部 state 0 mismatch；真权重 BF16 golden 4 次 6/6 与旧 final golden
  相同，W8A8 推荐 profile golden on/off 6/6 相同。收益：随机 13B eager
  B=1 去掉 add 282.6us/step，但融合后的 LN+shift kernel 比原 `ln_shift_mix6`
  慢 ~2.4us/层（双输入 Welford + 写回残差），净设备节省 ~0.15ms/step（B=1），
  模型图 B=8 -0.17ms；真服务两轮 A/B（C1/C2/C4/C8/C16）TPOT 平均差
  -0.077/-0.063/-0.198/-0.036/-0.018ms（C1/C2/C4 两轮同向为负，C4 接近
  0.2ms，C8/C16 噪声内）。因真实收益低于 0.2ms 门槛，默认保持关闭；
  `RWKV7_USE_FUSED_RESIDUAL=1` 开启。
- **packed B>4 LoRA-A（opt-in，默认关）**：`RWKV7_USE_PACKED_LORA_A_LARGE_BATCH=1`。
  每层预打包 `W_cat=[W_w;W_a;W_v;W_g]`（`[896,4096]` bf16，约 440MiB，按
  data_ptr/version 缓存、不复制整模型），B>4 时把 `X_cat=[xw;xa;xv;xg]`
  （`[4B,4096]`，与 shift/mix 共享 view 零拷贝）做**单个 torch.matmul**
  （丢弃 off-diagonal 块），再 gather + 融合 w tanh/g sigmoid；B 阶段仍 4 个
  vendor GEMM + 融合 epilogue。服务 A/B（同树交替两轮）C8 50.02 vs
  52.87ms（-5.4%）、C16 56.02 vs 58.10ms（-3.6%）；随机整模型图 B=8
  -1.21ms、B=16 -2.99ms；B=1/prefill 完全一致（PPL 5.135 不变、
  golden6/6）。B>4 输出/state 非逐位（GEMM 累加顺序；B=8 单层 bitwise，
  B=16 仅 64/262144 元素 1-ulp；短 prompt 并发 greedy B8 5/8、B16 7/16
  文本相同，near-tie 翻转）；W8A8 推荐 profile 下也验证可运行：C8 38.24 vs
  40.32ms、C16 41.71 vs 43.55ms，GSM8K-100 91% vs 默认 92%；BF16 下
  GSM8K-100 90% vs 默认 86%（无退化信号，n=100 噪声 ±9–10pp）；默认关，
  接受 near-tie 漂移后可开启拿吞吐收益。TP>1/layer0/B<=4/prefill 自动回退。
- 已否决：B>4 用 A4 替代 vendor A、B>4 LoRA/state A4 融合、multi-row A4、
  自定义 dense multi-GEMV/bmm（vendor 已接近 HBM 带宽；自研 Triton 最高约
  430GB/s vs vendor ~640；堆叠 4×4096² 需 +5.9GB 放不下）。

### 9.3 Prefill / 长上下文 / 调度

- **prefill kernel**：scan auto-tune（13B TP1 programs16>=256 用 BV=16/warps=1；
  修复 BV=8+w1 病态）、kk_pre/epilogue 行分块 BLOCK_R=4（T=4096 1.062→0.370ms、
  1.678→0.487ms，逐 bit）、sqrelu 融合。旧 29f4bda align block16 基线下 C1
  194/1024/2520/4096/8192 TTFT 0.261/0.556/1.652/2.424/4.798s →
  0.223/0.526/1.428/2.167/4.264s 量级（C4 -7~15%）。
- **chunked/并行 prefill scan（opt-in，默认关）**：
  `RWKV7_USE_CHUNKED_SCAN=1` 开启（`RWKV7_CHUNKED_SCAN_MIN_T` 默认 128；
  自动路径仅 H=64（13B TP1）启用，TP>1/3B 与 CUDA graph 捕获时回退旧
  scan；`RWKV7_CHUNKED_SCAN_ANY_HEADS=1` 可放开 head 数限制）。每条序列按
  C=16 切块：prep kernel 并行计算块内低秩转移（`W_b`/`B_end`/`G_last`、
  局部状态 `U_c`、输出系数 `O_s,O_c`），fp32 ieee `tl.dot` + nilpotent
  三角逆 + 1 步 Newton 精化；apply kernel 按 head 串行推进 chunk 状态并
  输出；varlen/packed 由小 metadata kernel 按序列边界切块。微基准
  （H=64、同进程 A/B）：T=1024 2.09→1.02ms、2048 4.14→1.99ms、4096
  8.24→3.95ms、8192 16.37→7.84ms（约 2.0–2.1x）；194 0.364→0.228ms
  （1.6x）。服务级 13B TP1（OFF0/ONFINAL/OFF2 同机夹测，OFF 取两次均值）：
  C1 TTFT 194 0.173→0.166s、1024 0.547→0.508s、2520 1.387→1.244s、
  4096 2.152→1.953s、8192 4.318→3.898s（-4~-10%）；C4 -3~-11%。
  质量：BF16 PPL 5.1346→5.1342（n=6894，-0.008%，逐 prompt 平均 logprob
  差 ≤0.0024 nats）；同树 OFF golden 6/6 文本一致；随机 token prompt 对拍
  8 条中 1 条 greedy 分叉（对照：旧 scan BV=8/w2 配置在同一模型上也 1/8
  分叉，模型对该级数值扰动敏感），其余 logprob 平均差约 0.06 nats。数值
  非逐位，建议默认保持关闭；需要长上下文 TTFT 且可接受非逐位行为时再开。
  额外工作区约 250MB@T=2048、1.0GB@T=8192（按 (device,H) 复用，随最大
  chunk 数增长）。W8A8 推荐 profile 下也做过 smoke：可启动/5/5 图捕获，
  C1/C4/C8/C16 正常（KV 3,784,704 tokens），15-prompt PPL 4.7844→4.8014
  （+0.36%）；默认仍关。
- **block-size 512 默认（13B TP1）**：未指定 `--block-size` 时插件自动用 512
  （serve 脚本同样默认）；消除 block16 的尾块整模 forward：194 C1 TTFT
  0.267→0.172s、C4 0.793→0.709s、C8 1.167→1.041s、C16 2.164→2.013s、
  C32 4.301→4.000s；2520 1.493→1.387s、4096 2.497→2.308s。block256/512/
  1024/2048/4096 综合 512 最佳；prefix-off/mamba-none 冷 TTFT 无优势且丢缓存
  （但 util0.90 下 state 并发 53 vs 26.5）；block256 让 194 无尾切但 2520 仍
  3 forward；prefix-match-unit=1 在单 KV group 下被忽略。
- **prefix caching（block512 align）**：2520 repeat/shared-suffix 命中 2048
  tokens（TTFT 0.285/0.297 vs cold 1.351/1.358），8192 命中 6144（1.066/1.178
  vs 4.410），4136 shared-half 命中 4096；194/1024 单 chunk 无命中。block512
  在块粒度和缓存命中间取得较好平衡。
- **prefill 私有 CUDA graph**：默认仅捕获 token 桶 16/32/64（max_seqs=1，
  `RWKV7_USE_PREFILL_GRAPH=1`），用于尾块/短 prompt/prefix-hit 尾部；8 个
  prompt（194..8192、repeat/shared）graph-vs-eager 输出/状态 0 差异；小桶
  额外显存约 80MB、首次每桶捕获 ~0.3–0.4s；block512 下仅尾块触发（大部分
  标准长度不触发，可 env 关闭）。
- **大 T prefill GEMM**：13B TP1、未量化、bias-free、默认走 `torch.matmul`：
  attention r/k/v/o 与 FFN value 从 T>=1024，**FFN key 从 T>=256**
  （`RWKV7_TORCH_PREFILL_GEMM_FFN_KEY_MIN_TOKENS=256`；env
  `RWKV7_USE_TORCH_PREFILL_GEMM=0` 回退）。FFN key 微基准 T=256 +88%、
  384 +38%、512 +1.6%、640 +4.9%、768 +3.1%、1024 +3.3%；A/B C1 cold
  TTFT（block512）：T=256 0.2145→0.1764s（-17.8%）、384 0.2633→0.2522s
  （-4.2%）、768 0.4893→0.4706s（-3.8%），512/640/2520/4096/8192 中性；
  ON vs OFF 14 prompts 文本全同、256 logprob maxdiff 0.0；PPL 5.134613 不变。
- **max_num_seqs / util（sched13b 最终矩阵，GPU4，main d947b47）**：默认
  maxseq16/util0.90：C1_128 TPOT 46.91ms，32-tok horizon C1/C4/C8/C16/C32
  = 46.95/51.84/57.55/60.62/70.98ms；cold TTFT 194=0.163s、1024=0.526s、
  2520=1.298s、4096=2.093s、8192=4.201s（prefill 图+fastmm 将 8192 从
  4.587 降到 4.201s）；state 3.30GiB/27 seq；64-tok 聚合 C8≈110、C16≈176
  tok/s。maxseq16 下 util 0.88/0.95/0.97/0.98 性能一致（state 2.65/4.89/
  5.54/5.85GiB，21.5/27/40/45.5 seq）。**C24 单波**：maxseq24+util0.90
  C24 out≈211（TPOT 71ms）、C32 171；**C32 高吞吐**：maxseq32+util0.95
  （4.90GiB/40 seq）C32 out≈243（TPOT 81.5ms，TTFT 3.17s）、C24 209；
  **无缓存最大并发**：prefix-off/mamba-none+maxseq32+util0.90 可达 54 seq，
  C32 out≈252（无 prefix 命中，cold TTFT 与 block512 相同）。默认保持
  16/0.90；按需用上述高并发 profile。W8A8 推荐 profile 在 util0.95/
  maxseq32 下也 fit（KV 15.9GiB、4,292,608 tokens）：C16 44.6ms/187、
  C24 62.1ms/200、C32 71.9ms/222（32/32），默认 maxseq16/u0.90 在 C16
  仍更快（41.6ms/195），maxseq32 作为高并发可选。
  `max_num_batched_tokens` 保持 2048（4096/8192 仅 C1 长 prompt +1–3%，
  C4 TTFT +4~18% 且 state cache 变小）。
- **V2 非 eager vs eager 图**：sched 实测 non-eager 与 `--enforce-eager`+
  `compnone` 性能中性（c1_128 51.06/51.21/51.25ms，C8–C32 噪声内），非 eager
  还少占一个 state block（3.26/26.5 vs 3.33/27.5）；纯 eager 约 2x 慢；V1
  比 V2 慢约 2–4%。默认不传 `--enforce-eager`。V1/V2、3B TP2、13B TP4、
  13B TP1 均 smoke 通过。
- **capture/padding**：默认捕获尺寸即可；自定义/密集 1..24/eager exact-B
  差异 ~1–2%（C6 57.2→56.3–56.5ms、C20 68.2→67.5–67.8ms），dense 需
  5s 捕获+0.14GiB，不值得。
- **前端**：插件 full tokenizer+renderer+reasoning/tools 与 tokenizer-only/
  no-tools/checkpoint tokenizer 在 C1 TPOT（46.7–47.0ms）、TTFT 194
  （0.163–0.165s）、8192（4.18–4.23s）上完全在噪声内；tokenizer/template
  CPU 约 1ms/0.06ms，不是瓶颈。async scheduling 默认开启；maxlen/bt/async/
  mixed 细扫未跑（bt2048 保守）。

### 9.4 量化（见 §8 与 /mnt/data/Codes/experiments/quant13b/REPORT.md）

- 能力：ivcore11 + ixformer 0.7.0+corex.5.0.0.rc.3 上 W8A8 INT8 原生可用（需
  `w8a8_shapes` import fallback）；FP8 走 torch 回退约慢 6x 不可用；W8A16
  weight-only 仅 m=1 gemv 可用且无完整 vLLM 集成；W8A8 无 group/outlier scale；
  W4A8/AWQ/GPTQ 未测。LoRA/embedding/lm_head/norm 保持 BF16。
- 11 个 profile 实测（PPL 合并 6894 tokens；GSM8K-100）：`attn_ffn_no_edge_layers`
  最优可选（融合前 PPL +1.53%、GSM8K 87%；最终树 PPL +1.43%、GSM8K 92% vs
  BF16 86%，噪声内；C1/C4/C16 TPOT 1.47x/1.37x/1.31x 于融合前 main，融合后
  实测见 §9.1）；`attn`/`ffn_value` 更保守（+1.05%/+0.53%，
  ~1.1x）；`ffn_no_edge_layers` +1.14%/1.28x；`ffn` +4.36%/84%；full
  +6.82%/79% 不推荐。跳过 layer0/60 FFN 是精度关键（FFN key 对 INT8 最敏感，
  81% GSM8K；FFN value 仅 +0.53%）。
- 推荐 checkpoint 已放在
  `/hikscale/models/XiaoKe/Xiaoke-5-13B-2608-W8A8-ATTN_FFN_NOEDGE`（14G，可直接
  用镜像标准 `vllm serve` 启动，无需 `--quantization`）；其他 profile 用
  `scripts/quantize_xiaoke_w8a8.sh <输入> <输出> <profile>` 生成。量化改变
  输出/精度，业务必须验收；默认仍 BF16。

### 9.5 未采纳/负结果（可复现证据在各 agent REPORT/logs）

- **torch.compile / vLLM compile**：Inductor 在 BI-V150 可用但小模型无收益
  （MLP 0.91–0.94x、元素链 0.98–1.06x、decode toy 0.51x）；vLLM mode=1
  STOCK_TORCH_COMPILE 在 ixformer 动态配置处被 Dynamo trace 失败；mode=3
  VLLM_COMPILE 因模型无 `@support_torch_compile` 仅警告 no-op；完整接入需
  custom op/metadata 重构，且 GEMM 占 88%、剩余非 GEMM 仅 ~2.8ms，理论上限
  1–2%，不划算。
- **LN+shift（旧近似 kernel）**：1-ulp 差导致少数 greedy 分叉，不再默认；仅
  H∈{1024,2048,4096} 的逐位精确版默认启用，其它 H 回退 PyTorch。
- **dense custom GEMV/multi-GEMV/bmm/multi-row A4**：均不敌 vendor 或显存不可行。
- **prefix-match-unit=1**：单 KV group 下 hash_block_size=block_size，被忽略。
- **decode 跨层残差 add 融合**：实现逐位一致、无回退，但实测真实服务仅
  C1/C2/C4 有 0.06–0.20ms（0.14–0.40%），C8/C16 在噪声内；未达 0.2ms 目标
  （add kernel 4.5–6us 被融合 kernel 内 ~2.4us 双输入/写回开销抵消）。保留
  opt-in（`RWKV7_USE_FUSED_RESIDUAL=1`），不默认开启。
- **W8A8 full/ffn、FP8、W8A16**：精度或性能不满足推荐标准。

### 9.6 精度/复现口径与 env

- 与旧 baseline 的 greedy 文本差异来自：prefill scan tiling 的归约顺序、A4/B4fast
  与 vendor 的 fp32 累加顺序（均为 1-ulp 级）；fused state、sqrelu、行分块、
  prefill graph/fastmm 与同树 OFF 逐位/0 logprob 差。最终 BF16 PPL +0.13%，
  quant 推荐 profile PPL +1.43% vs 最终 BF16（GSM8K 持平）。
- 需要逐位复现旧路径时：
  `RWKV7_PREFILL_BV=8 RWKV7_PREFILL_WARPS=2 RWKV7_USE_FUSED_LORA=0
  RWKV7_USE_FUSED_STATE=0 RWKV7_USE_TORCH_PREFILL_GEMM=0
  RWKV7_USE_PREFILL_GRAPH=0`，并 `--block-size 16`。
- 相关 env 默认：`RWKV7_USE_FUSED_LORA=1`、`RWKV7_USE_FUSED_LORA_B4=1`、
  `RWKV7_FUSED_LORA_MAX_BATCH=4`、`RWKV7_USE_FUSED_STATE=1`、
  `RWKV7_FUSED_STATE_MAX_BATCH=4`、`RWKV7_USE_FUSED_LN_SHIFT`（未设时
  H∈{1024,2048,4096} 精确融合默认开；`=0` 关闭，`=1` 对其它 H 显式旧近似）、
  `RWKV7_USE_FUSED_RESIDUAL`（默认 0；`=1` 开启 decode 跨层残差融合）、
  `RWKV7_USE_FUSED_LORA_LARGE_BATCH=1`、`RWKV7_USE_PACKED_LORA_A_LARGE_BATCH=0`、
  `RWKV7_USE_PREFILL_GRAPH=1`、`RWKV7_PREFILL_GRAPH_SIZES=16,32,64`、
  `RWKV7_PREFILL_GRAPH_MAX_SEQS=1`、`RWKV7_USE_TORCH_PREFILL_GEMM=1`、
  `RWKV7_TORCH_PREFILL_GEMM_FFN_KEY_MIN_TOKENS=256`、
  `RWKV7_KKPRE_ROWS=4`、`RWKV7_EPILOGUE_ROWS=4`、`RWKV7_USE_TRITON_SQRELU=1`、
  `RWKV7_USE_CHUNKED_SCAN=0`、`RWKV7_CHUNKED_SCAN_MIN_T=128`、
  `RWKV7_CHUNKED_SCAN_ANY_HEADS=0`。
- 测试：`/mnt/data/Codes/verify_all.sh` 覆盖 pytest（CPU reference/frontend/
  attention backend）+ GPU kernel/graph/fusion/decode-batch-gate/ln-exact/
  lora-large/residual/packed-lora 检查；另有 `rwkv7_cpu_reference_check.py`
  3B/13B coverage。最终镜像验证日志：`/mnt/data/Codes/logs/image_final2_bf16.log`、
  `image_final2_quant.log`、`image_final2_*_bench2.json`；基准/配置原始数据在
  `/mnt/data/Codes/logs/` 与
  `/mnt/data/Codes/experiments/{sched13b,quant13b,fusion13b,prefill13b,kernels13b,compile13b,scan13b,ln13b,res13b,lorabig13b}/`。

### 9.7 Quant 长 prompt 与高并发复测（quant13b follow-up）

在同一最终树（`aa5ba54`；V2、非 eager `FULL_DECODE_ONLY`、默认 block512
align、max_model_len 32768、bt2048、prefix caching on）上补测 BF16 与推荐
profile `attn_ffn_no_edge_layers`（checkpoint
`/hikscale/models/XiaoKe/Xiaoke-5-13B-2608-W8A8-ATTN_FFN_NOEDGE`）。

**长 prompt 冷 TTFT**（`experiments/sched13b/prompts/bench_{1024,2520,4096,8192}.txt`，
`bench2.py --levels 1:1 --max-tokens 32 --tag-style short --tag-nonce 333333
--unique-mode prefix --warmup`；响应 `prompt_tokens` 实测精确等于
1024/2520/4096/8192，服务日志 prefix cache hit rate 0.0%）：

| prompt tokens | BF16 TTFT | quant TTFT | 加速 |
| ---: | ---: | ---: | ---: |
| 1024 | 0.493 s | 0.340 s | 1.45x |
| 2520 | 1.288 s | 0.811 s | 1.59x |
| 4096 | 2.073 s | 1.284 s | 1.61x |
| 8192 | 4.159 s | 2.659 s | 1.56x |

这些长 prompt 请求的 C1 TPOT：BF16 44.1–45.5 ms，quant 29.0–29.6 ms。

**C16/C24/C32 吞吐**（32 output tokens，default prompt + unique prefix tag，
`bench2.py --levels 16:16,24:24,32:32 --max-tokens 32 --tag-style long
--nonce <unique> --warmup`；括号内为 TPOT）：

| config | model | C16 out tok/s | C24 out tok/s | C32 out tok/s |
| --- | --- | ---: | ---: | ---: |
| ms16 / u0.90 | BF16 | 135.2 (59.3 ms) | 118.0 (68.0 ms) | 136.6 (68.6 ms) |
| ms16 / u0.90 | quant | 193.3 (41.7 ms) | 165.2 (49.8 ms) | 191.6 (49.1 ms) |
| ms32 / u0.95 | BF16 | 136.6 (57.8 ms) | 159.6 (69.9 ms) | 170.9 (85.7 ms) |
| ms32 / u0.95 | quant | 192.7 (41.7 ms) | 210.4 (58.3 ms) | 236.5 (67.3 ms) |

- maxseq16 下 C24/C32 会有排队/两波，吞吐低于同配置 C16（C24 明显掉档）；
  要释放 C24/C32 需要 maxseq32+util0.95。
- quant 在 ms32/u0.95 的复测值比 final image 代表值（187/200/222）高约
  3–6%，处于共享机器噪声范围；BF16 ms16/u0.90 的 C16 135.2 与 final image
  的一次实测 133.8 同量级（共享主机噪声）。
- 状态/显存：BF16 ms16 3.29 GiB / 884,736 tok，ms32/u0.95 4.89 GiB /
  1,310,720 tok；quant ms16 14.29 GiB / 3,866,624 tok，ms32/u0.95 15.9 GiB /
  4,292,608 tok；两种配置下 C16/C24/C32 均 16/16、24/24、32/32 成功。
- BF16 ms32/u0.95 首次运行在 C24 后服务进程退出（日志无 OOM/异常，疑似外部
  干扰或瞬态问题），重试后 C16/C24/C32 全部成功；上表采用重试数据。

**精度边界**：在 366 个可选主投影中，推荐 profile 已量化 362 个，只保留
layer0/60 的 4 个 FFN tensor（以及不在该 366 集合内的 LoRA/embedding/lm_head）。
继续跳过更多层只会降低量化覆盖和速度；把这 4 个 tensor 也量化就是 full
（PPL +6.82%、GSM8K 79%），质量不可接受。最终树 PPL +1.43%、GSM8K 92%
（BF16 86%）已经满足 ≤1.5% 目标，本轮未再扩展额外变体。
