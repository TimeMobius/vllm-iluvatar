# RWKV7 × vLLM 0.31.0 升级验证报告（2026-12-24）

本次升级把 RWKV7 / XiaoKe 插件移植到上游 `vllm-iluvatar` 的
`release/v0.31.0`（比原 `release/v0.27.1` 基线跨一个次版本），并用对应的
vLLM 0.31 / CoreX 5.1 镜像完成了 CPU、GPU 内核、CUDA Graph、前端、13B 服务、
量化 checkpoint 与 PPL 验证。

> **合并状态（2026-12-24）**：fork 默认分支 `rwkv7-xiaoke` 已合并
> `upd/main-v0.31.0`（merge commit `db8e2f79`），当前默认分支即本报告验证过的
> vLLM 0.31.0 + upstream main 版本；旧 `c19d6f1` 历史与 0.27.1 镜像保留。

## 1. 上游基线与依赖

| 项目 | 取值 |
| --- | --- |
| 上游仓库 | `Deep-Spark/vllm-iluvatar` |
| 基线分支/提交 | `origin/release/v0.31.0`，`e4cf1cf`（tag `v0.31.0` = `4abbacc`） |
| fork 分支 | 验证分支 `upd/v0.31.0` / `upd/main-v0.31.0`；默认分支 `rwkv7-xiaoke` 已合并 `upd/main-v0.31.0`（`db8e2f79`） |
| 上游 `version.json` | `vllm>=0.31.0,<0.32.0`；`torch>=2.10.0`；`triton>=3.6.0`；`ixformer>=0.7.0`；CoreX runtime/driver `>=5.0.0` |
| 测试镜像 | `registry.iluvatar.com.cn:10443/vllm_plugin/vllm:0.31.0_py3.12-corex.5.1.0-ubuntu24.04-x86_64_20261122-0` |
| 镜像 digest | `sha256:9cb56a26db11ce26e1d50e651ee3428e537bff3cb91d05cbd7bf7513b311ffd2` |
| vLLM | `0.31.0+corex.5.1.0.20261122` |
| torch / torch_iluvatar | `2.13.0+cpu.corex.1.0.0` / `2.13.0+corex.5.1.0.20261122` |
| triton | `3.6.0+corex.5.1.0.20261122` |
| ixformer | `0.7.0+corex.5.1.0.20261122` |
| transformers | `5.14.1` |
| compressed-tensors | `0.15.0.1` |
| 镜像 CoreX runtime | 5.1.0（Python 3.12 / Ubuntu 24.04） |
| 宿主机 | 6× BI-V150 32GB，内核驱动 / 用户态驱动 5.0.0（ivcore11） |

`release/v0.31.0` 的 `version.json` 与 `requirements.txt` 已经更新到上述
vLLM 0.31 对应的版本，本次不需要再改依赖 pin；我们的移植是在这套新依赖上
适配 RWKV7 与 vllm-iluvatar 0.31 的新内部 API。

上游 `origin/main`（`ebc10da`，2026-12-21）比 `release/v0.31.0` 多 209 个
commit，但仍声明版本 0.31.0。本文档的发布基线是 **`release/v0.31.0`**；
`origin/main` 已另行合并到 `upd/main-v0.31.0` 并完成同一套测试，结果见 §3.6。

### 镜像运行方式

该镜像不包含 CoreX 内核驱动用户态库 `libcuda.so.1` / `libixml.so`，需要把
宿主机 5.0.0 驱动用户态库挂进容器（本次验证使用
`/mnt/data/Codes/env/corex-driver-5.0.0-extracted/corex/lib64`）：

```bash
IMG=registry.iluvatar.com.cn:10443/vllm_plugin/vllm:0.31.0_py3.12-corex.5.1.0-ubuntu24.04-x86_64_20261122-0
docker run -d --name upd31-test --privileged -v /dev:/dev \
  --security-opt seccomp=unconfined --pids-limit -1 --shm-size=16g \
  -v /mnt/data/Codes/env/corex-driver-5.0.0-extracted/corex/lib64:/opt/driver_libs:ro \
  -v /mnt/data/Codes/worktrees/upd31:/workspace/upd31 \
  -v /hikscale:/hikscale:ro \
  -e LD_LIBRARY_PATH=/opt/driver_libs:/usr/local/corex/lib64:/usr/local/lib \
  -e CUDA_VISIBLE_DEVICES=0 --entrypoint /bin/bash "$IMG" -lc 'sleep infinity'
```

18.6GB 的 `corex_vllm_plugin:0.31.0-corex-5.0.0` 镜像里是另一套
`github.com/iluvatar/vllm_iluvatar` 插件，不是 Deep-Spark 的
`vllm-iluvatar`，不能直接当本插件测试镜像。`vllm_plugin/vllm:0.31.0...`
镜像内含的 `vllm_iluvatar 0.31.0` 才是本仓库代码，结构一致（其 `_git_id.py`
为内部 commit `88bdb53`，不在公开仓库历史中，因此本次直接构建并覆盖安装了
本工作树。）

## 2. 本次移植与兼容修改

构建命令（容器内）：

```bash
COREX_ARCH=ivcore11 VLLM_ILUVATAR_SKIP_BUILD_DEPS=1 bash build_vllm_iluvatar.sh
pip install --no-deps --force-reinstall build_pip/vllm_iluvatar-0.31.0-cp312-cp312-linux_x86_64.whl
```

除了把旧分支的 RWKV7 模型、前端、测试、量化脚本、文档复制到 0.31 基线外，
为适配 vLLM 0.31 / CoreX 5.1 / torch 2.13 做了以下兼容修改：

1. **前端协议路径**：vLLM 0.31 删除了
   `vllm.entrypoints.openai.engine.protocol`，`DeltaMessage` 等移到
   `vllm.entrypoints.generate.base.protocol`。已改
   `reasoning/rwkv_reasoning_parser.py` 和 `tool_parsers/rwkv_tool_parser.py`。
2. **Mamba state copy API**：vLLM 0.31 的 `MambaHybridModelState` 新增
   `get_mamba_state_copy_funcs(mamba_types)`，返回按 backend type 分组的字典；
   `RWKV7ForCausalLM` 新增对应 classmethod（原
   `get_mamba_state_copy_func()` 保留）。
3. **torch 2.13 / CoreX 运行时兼容**（`vllm_iluvatar/__init__.py`）：
   - `torch.cuda.memory` 没有 `get_allocator_backend`；vLLM 0.31 的
     `Worker._scoped_allocator_max_split` 会查询它。补了一个返回
     `"iluvatar"` 的后备，让 vLLM 跳过 native allocator-settings 分支。
   - vLLM 0.31 用 Python 侧缓存 `current_stream()`（patch
     `torch.cuda.set_stream`）来选 CUDA Graph capture stream；CoreX 的
     `torch.cuda.stream` 上下文不经过该 Python setter，导致 capture 看到
     default stream 并报 `CUDA graphs must be captured on a non-default stream`。
     包装 `torch.cuda.stream`，在进入/退出时同步 vLLM 的 stream 跟踪。
4. **默认精度策略**（`models/rwkv7/plugin_config.py`）：
   vLLM 0.31 + ivcore11 的 vllm-iluvatar 默认把原生 BF16 Linear **在线转成
   W8A8 INT8**（`ilu_compute.linear.native_backend=auto`）。这对 XiaoKe 会改变
   默认质量/内存占用（日志可见 W8A8 process_weights；BF16 权重 24.73 GiB 会变成
   12.91 GiB）。本移植在 `RWKV7ModelConfig.verify_and_update_config` 中为
   RWKV7 默认注入 `ilu_compute.linear.native_backend="original"`，保持之前
   BF16/FP16 的默认语义；显式传
   `--additional-config '{"ilu_compute":{"linear":{"native_backend":"w8a8_int8"}}}'`
   仍可启用上游的在线 W8A8（需自行验收质量）。
5. **旧 ixformer 缺模块的兜底**（镜像 ixformer 0.7.0+corex.5.1.0.20261122
   早于公开插件部分新增特性）：
   - `compressed_tensors` W8A8 scheme 已兼容新旧 ixformer `w8a8_shapes` 路径。
   - `v1/sample/ops/top_p_summary.py`：缺
     `ixformer.inference.functions.ops.sampling.float.top_p_summary` 时禁用到
     compact sampling，回退 vLLM 上游 sampler，不再在 profile/serve 时崩溃。
   - `models/glm5next/recoverssm.py`：缺 `kda_recoverssm` 时允许模块导入
     （仅影响 GLM RecoverSSM 可选特性，RWKV7 不启用）；此前这个 import 会让
     `initialize_kv_cache` 直接 ModuleNotFoundError。
6. **测试适配**：
   - `test_frontend.py`：mock 增加 0.31 的 `supports_multimodal_inputs`；
     fresh-process 测试先触发 `current_platform` 再 `load_general_plugins`。
   - `rwkv7_cpu_reference_check.py`：fake cache_config 增加
     `use_kda_recoverssm`。
   - torch 2.13 上 CUDA sigmoid 与 Triton `libdevice.exp` 在极少数 bf16
     半值点会差 1 ulp（torch 2.10 时是 bitwise）；`lora_large` 的 kernel 检查
     改为“允许 ≤0.1% 的 1-ulp 差”，61 层随机模型检查改为稳定性边界；真实
     模型质量用 PPL / golden 验证（见下）。`decode_batch_gate` 把大 batch
     LoRA 融合单独隔离（和 packed path 一样）。
7. **vLLM 0.31 的状态/KV cache API**：CPU reference、attention backend、
   `MambaSpec`/`bind_kv_cache` 检查通过后无需再改模型状态布局；`MambaHybrid`
   的 align state 拷贝由新增的 `get_mamba_state_copy_funcs` 接入。

## 3. 验证结果

### 3.1 自动化测试

在测试容器内、使用安装后的插件 wheel 运行：

```text
pytest:
  tests/models/rwkv7/test_frontend.py
  tests/models/rwkv7/test_attention_backend.py
  tests/models/rwkv7/test_rwkv7_cpu_reference.py   -> 23 passed

GPU/CPU 脚本（全部 RC=0）:
  rwkv7_cpu_reference_check.py
  rwkv7_gpu_kernel_check.py            ALL GPU KERNEL CHECKS PASSED
  rwkv7_gpu_graph_check.py             ALL GPU GRAPH/VARLEN CHECKS PASSED
  rwkv7_gpu_fusion_check.py            ALL GPU FUSION CHECKS PASSED
  rwkv7_decode_batch_gate_check.py     ALL DECODE BATCH GATE CHECKS PASSED
  rwkv7_gpu_ln_exact_check.py          ALL BITWISE LN+SHIFT CHECKS PASS
  rwkv7_gpu_lora_large_check.py        ALL LORA LARGE-BATCH CHECKS PASSED
  rwkv7_gpu_residual_fusion_check.py   ALL RESIDUAL FUSION KERNEL CHECKS PASS
  rwkv7_gpu_decode_residual_chain_check.py  RESIDUAL CHAIN BITWISE PASS
  rwkv7_gpu_lora_packed_check.py       ALL PACKED LORA-A CHECKS PASSED
```

GPU 脚本使用 GPU0；测试容器保留 `/hikscale`、驱动库和 worktree 挂载。

### 3.2 13B TP1 BF16 服务（默认）

服务命令（容器内，端口映射到宿主机 8231）：

```bash
vllm serve /hikscale/models/XiaoKe/Xiaoke-5-13B-2608 \
  --served-model-name xiaoke-5-13b --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32768 \
  --max-num-seqs 16 --gpu-memory-utilization 0.95 \
  --tokenizer-mode rwkv --reasoning-parser rwkv --tool-call-parser rwkv \
  --enable-auto-tool-choice --enable-prefix-caching --mamba-cache-mode align
```

- 默认加载 `24.73 GiB` BF16 权重（验证了第 4 条的 `original` 默认生效），
  KV cache 4.8 GiB；vLLM 成功捕获 FULL decode CUDA graphs（2 + 5 张），
  `/v1/models`、`/v1/chat/completions` 冒烟通过。
- 833-token 长 prompt 重复请求：首次 0.55s，第二次 0.37s（prefix caching +
  align 正常），返回一致。
- 无 `--trust-remote-code`；tokenizer/renderer/reasoning/tool parser 均由
  插件 general plugin 注册。

### 3.3 量化 checkpoint

`/hikscale/models/XiaoKe/Xiaoke-5-13B-2608-W8A8-ATTN_FFN_NOEDGE` 在 v0.31
上直接 `vllm serve`（无需指定 `--quantization`）验证通过：

- 模型加载 `13.57 GiB`，KV cache 15.8 GiB；`IluCompressedTensorsW8A8Int8`
  的 PERF/ivcore11 路径和 `process_weights_after_loading` 正常，CUDA graph
  捕获正常，chat 冒烟正常。
- 上游 0.31 的在线 W8A8 默认（不设 `native_backend=original`）也能在 13B
  BF16 checkpoint 上启动并输出正常（12.91 GiB），但该路径等价于对原生
  Linear 做在线 INT8 量化；按此前 full W8A8 的质量结果（PPL +6.8%，
  GSM8K 87%→79%）不建议作为 XiaoKe 默认，故本移植默认回到 `original`。

### 3.4 PPL / golden 质量

- PPL（8 个 prompt，共 1590 scored tokens，BF16 默认、v0.31 vs 旧 v0.27.1）：
  - v0.31：`3.69099`
  - 旧：`3.68950`
  - 差异 `+0.04%`；每个 prompt 的 prompt_tokens 完全一致，单 prompt PPL
    差异在 ±0.5% 内。
- 6-prompt golden（temperature=0，max_tokens=64）：与旧 `golden_13b_tp1.json`
  4/6 完全一致；`zh_intro` 和 `en_intro` 出现 greedy 近 tie 文本差异（PPL 中性；
  `en_intro` 变为 “I am a large language model trained by OpenAI...”，语义
  不理想，属于数值路径变化触发的 greedy 分支差异，业务若依赖 golden 需复核）。
- 说明：旧 v0.27.1 基线本身也因 kernel/fusion 1-ulp 差异有 golden 近 tie；
  v0.31 的变化不改变 PPL 分布，但未做 bitwise 承诺。

### 3.5 性能冒烟（单次，非 quiet A/B）

`experiments/sched13b/bench2.py`，`unique-mode=prefix`，prompt ~192 tokens，
max_tokens=32，13B TP1 BF16、v0.31、util=0.95：

| 并发 | TTFT mean | TPOT mean | out tok/s |
| --- | --- | --- | --- |
| C1 | 0.175 s | 46.26 ms | 19.9 |
| C2 | 0.603 s | 47.68 ms | 30.7 |
| C4 | 0.677 s | 51.59 ms | 56.0 |
| C8 | 1.013 s | 56.02 ms | 92.9 |
| C16 | 1.965 s | 61.16 ms | 132.1 |

旧 v0.27.1 最终 BF16 参考（quiet 笔记）：C1 ~0.158s / 43.44ms，C4 ~48.69ms，
C8 ~53.41ms，C16 ~56.13ms / 137.8 tok/s。本次单次结果高并发 TPOT 约慢
5–9%，TTFT 也略慢；没有发现功能性阻塞，但若要替换旧默认栈，建议再做
quiet 对照并在 v0.31 上重新评估 decode/fusion 调参空间。

### 3.6 上游 main 合并验证

`upd/main-v0.31.0` 在 6d2dbff 之上合并了 `origin/main`（`ebc10da`，209 个
commit，合并提交 b82acc1）。唯一冲突是上游文档
`docs/models/supported_models.md` 的末尾空行，已按 main 版本解决；插件代码
自动合并。合并后的测试结果：

- 构建：同一 v0.31.0 + CoreX 5.1.0 镜像中 `COREX_ARCH=ivcore11
  VLLM_ILUVATAR_SKIP_BUILD_DEPS=1 bash build_vllm_iluvatar.sh` 成功。
- 自动化测试：pytest 23 passed；10 个 GPU/CPU 脚本全部 RC=0（与 §3.1 相同）。
- 13B TP1 BF16 服务：默认加载 24.73 GiB 权重、KV 4.8 GiB，FULL decode graph
  捕获成功，chat 冒烟通过；没有额外缺失 ixformer 模块错误。
- PPL：`3.69099`（1590 scored tokens），与 release 基线**逐 prompt 完全一致**。
- 6-prompt golden：与 release 基线 **6/6 完全一致**。

`main` 还包含 pixtral/glm_loop 等新模型和其它 209 个提交；本次只验证了
RWKV7 的测试与 13B TP1 服务，未逐一验证这些新模型。

## 4. 已知问题与未覆盖范围

- **镜像与公开插件版本错位**：镜像 `vllm_plugin/vllm:0.31.0...20261122`
  内含的插件 commit `88bdb53` 和 ixformer 0.7.0+corex5.1.0.20261122 缺公开
  `release/v0.31.0` 新增的 `top_p_summary` / `kda_recoverssm` 模块；已加
  fallback（第 2.5 条）。如果改用更新的 ixformer/镜像，guard 仍兼容。
- **驱动**：镜像不带用户态驱动库；宿主机 5.0.0 驱动 lib 挂载后可运行
  CoreX 5.1 runtime。上生产应按镜像要求提供匹配的 CoreX driver/runtime
  组合，并做官方镜像验证。
- **非致命日志**：`Flash Attention 2 unavailable (_vllm_fa2_C)`、
  `cuteDSL not available`、`vllm._deepselect_C`、`FlyDSL not available` 等
  警告不影响 RWKV7；`kda_recoverssm` 仅在缺失 ixformer 时被 guard。
- **未覆盖**：TP2/TP4、3B 服务、V1 runner（v0.31 默认
  `VLLM_USE_V2_MODEL_RUNNER` 仍可用环境变量切换）、compile 模式、eager
  服务、更长上下文压力、量化模型在 v0.31 的 PPL 复测、正式镜像打包；
  上游 `main` 新增模型（pixtral/glm_loop 等）只完成了构建和 RWKV7 侧测试，
  未逐模型验收。
- **合并状态**：`rwkv7-xiaoke` 已合并 `upd/main-v0.31.0`（merge commit
  `db8e2f79`，tree 与 `upd/main-v0.31.0` 完全一致）；旧 `c19d6f1` 及 0.27.1
  镜像保留。后续仍建议做 quiet 性能对照、正式镜像/驱动组合确认，以及向
  Deep-Spark 提 PR 前的新模型验收。

## 5. 复现要点

```bash
# 1) 构建并安装 0.31 插件 wheel
cd /workspace/upd31
COREX_ARCH=ivcore11 VLLM_ILUVATAR_SKIP_BUILD_DEPS=1 bash build_vllm_iluvatar.sh
pip install --no-deps --force-reinstall build_pip/vllm_iluvatar-0.31.0-*.whl

# 2) 运行自动化测试（no root conftest; 见第 2、3 节）
python3 -m pytest tests/models/rwkv7/test_frontend.py \
  tests/models/rwkv7/test_attention_backend.py \
  tests/models/rwkv7/test_rwkv7_cpu_reference.py -q \
  -c /dev/null --confcutdir=tests/models/rwkv7

# 3) 服务（BF16 默认）
vllm serve /hikscale/models/XiaoKe/Xiaoke-5-13B-2608 \
  --served-model-name xiaoke-5-13b ...
```
