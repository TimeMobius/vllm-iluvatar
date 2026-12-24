#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
#
# Serve XiaoKe-5 RWKV7 with the vllm-iluvatar plugin (optimized defaults).
#
# Run inside the SDK 5.0.0 development container (see
# /mnt/data/Codes/env/start_ilu_dev.sh) or the vLLM 0.31.0 + CoreX 5.1.0
# image (vllm_plugin/vllm:0.31.0_py3.12-corex.5.1.0-ubuntu24.04-x86_64_20261122-0)
# for the vLLM 0.31 port; see docs/rwkv7_v0.31_upgrade.md.
#
#   docker exec -it ilu-dev bash -lc \
#       '/mnt/data/Codes/vllm-iluvatar/scripts/serve_xiaoke.sh 3b'
#
# vLLM 0.31 note: the plugin keeps the RWKV7 native Linear backend at
# "original" (BF16/FP16) by default.  To opt into vLLM-iluvatar 0.31's online
# W8A8 INT8 native Linear path (ivcore11 auto default; validate quality first)
# pass: RWKV7_EXTRA_ARGS='--additional-config {"ilu_compute":{"linear":{"native_backend":"w8a8_int8"}}}'
#
# Defaults (tuned on 6x BI-V150 32GB):
#   * Model Runner V2 (VLLM_USE_V2_MODEL_RUNNER=1)
#   * 3B: TP=2 (C1 TPOT ~9.8ms), 13B: TP=4 (C1 TPOT ~21.7ms)
#   * prefix caching with mamba_cache_mode=align
#   * 13B TP=1 defaults to --block-size 512 (removes the block-16 194-token
#     tail split while keeping prefix-cache state snapshots; measured TTFT
#     0.267 -> 0.172s at 194 tokens and 1.493 -> 1.387s at 2520 tokens)
#   * fused decode LoRA/T1-epilogue/sqrelu by default (batch-gated at <=4 so
#     C8/C16 keep the vendor path); LN+shift is opt-in (1-ulp greedy drift)
#   * plugin tokenizer/renderer (--tokenizer-mode rwkv), reasoning parser and
#     tool parser ("rwkv"); no --trust-remote-code needed
#   * vLLM full decode CUDA graphs (mode=NONE, cudagraph_mode=FULL_DECODE_ONLY)
#     by default; prefill/mixed batches stay eager.  --enforce-eager is still
#     available via RWKV7_ENFORCE_EAGER=1 (private decode/logits graphs remain).
#
# Optional long-context chunked parallel prefill scan (13B TP1, H=64, T>=128):
#   RWKV7_USE_CHUNKED_SCAN=1 scripts/serve_xiaoke.sh 13b
# It speeds the scan kernel ~2x (C1/C4 long-prompt TTFT -4~11%), keeps PPL
# neutral (5.1346->5.1342) but is not bitwise (tests and docs §9.3); default 0.
#
# Optional W8A8 INT8 profiles (see scripts/quantize_xiaoke_w8a8.sh and
# docs/rwkv7_xiaoke.md §8) are served by pointing the script at the quantized
# checkpoint; the checkpoint config selects compressed-tensors automatically:
#   RWKV7_MODEL_DIR=/hikscale/models/XiaoKe/Xiaoke-5-13B-2608-W8A8-ATTN_FFN_NOEDGE \
#     RWKV7_TP_SIZE=1 RWKV7_SERVED_MODEL_NAME=xiaoke-5-13b-quant \
#     scripts/serve_xiaoke.sh 13b
#
# Environment overrides:
#   RWKV7_PREFIX_CACHING=0|1        (default 1, mamba_cache_mode=align)
#   RWKV7_USE_V2=0|1                (default 1)
#   RWKV7_ENFORCE_EAGER=0|1         (default 0; 1 disables vLLM CUDA graphs)
#   RWKV7_TP_SIZE                   (default: 2 for 3b, 4 for 13b)
#   RWKV7_MODEL_DIR                 override model directory (e.g. W8A8 profile)
#   RWKV7_SERVED_MODEL_NAME         override --served-model-name
#   RWKV7_BLOCK_SIZE                vLLM cache block size; default 512 for
#                                   13B TP=1 with prefix caching, else vLLM default
#   RWKV7_MAX_MODEL_LEN             (default 32768)
#   RWKV7_MAX_NUM_SEQS              (default 16)
#   RWKV7_MAX_NUM_BATCHED_TOKENS    (default 2048)
#   RWKV7_GPU_MEMORY_UTILIZATION    (default 0.90)
#   RWKV7_PORT / RWKV7_HOST         (default 8000 / 0.0.0.0)
#   RWKV7_CHAT_TEMPLATE             explicit template path; see the 13B note
#   RWKV7_USE_PLUGIN_FRONTEND=0     fall back to checkpoint tokenizer with
#                                   --trust-remote-code (no rwkv parser flags)
#   RWKV7_ENABLE_TOOL_CHOICE=0      drop --enable-auto-tool-choice
#   RWKV7_EXTRA_ARGS                extra arguments appended to vllm serve
#
# 13B-2608 has two chat templates: tokenizer_config.json embeds the older
# 2026-08 template, while chat_template.jinja is a newer 2026-09-20 template
# with a different XML tool protocol and enable_thinking behaviour.  The
# plugin tokenizer/renderer keeps the embedded template by default; set
# RWKV7_CHAT_TEMPLATE to the .jinja path to select the newer template and
# verify the expected protocol before enabling prefix caching (the template
# changes the prompt prefix).

set -euo pipefail

MODEL_KIND="${1:-3b}"
case "${MODEL_KIND}" in
  3b|3B)
    MODEL_DIR="/hikscale/models/XiaoKe/Xiaoke-5-3B-2611"
    MODEL_NAME="xiaoke-5-3b"
    TP_DEFAULT=2
    ;;
  13b|13B)
    MODEL_DIR="/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
    MODEL_NAME="xiaoke-5-13b"
    TP_DEFAULT=4
    ;;
  *)
    echo "Usage: $0 [3b|13b]" >&2
    exit 2
    ;;
esac

if [[ -n "${RWKV7_MODEL_DIR:-}" ]]; then
  MODEL_DIR="${RWKV7_MODEL_DIR}"
fi
if [[ -n "${RWKV7_SERVED_MODEL_NAME:-}" ]]; then
  MODEL_NAME="${RWKV7_SERVED_MODEL_NAME}"
fi

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "ERROR: model directory not found: ${MODEL_DIR}" >&2
  exit 1
fi

PREFIX_CACHING="${RWKV7_PREFIX_CACHING:-1}"
USE_V2="${RWKV7_USE_V2:-1}"
MAX_MODEL_LEN="${RWKV7_MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${RWKV7_MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${RWKV7_MAX_NUM_BATCHED_TOKENS:-2048}"
TP_SIZE="${RWKV7_TP_SIZE:-${TP_DEFAULT}}"
GPU_MEM_UTIL="${RWKV7_GPU_MEMORY_UTILIZATION:-0.90}"
PORT="${RWKV7_PORT:-8000}"
HOST="${RWKV7_HOST:-0.0.0.0}"
USE_PLUGIN_FRONTEND="${RWKV7_USE_PLUGIN_FRONTEND:-1}"
BLOCK_SIZE="${RWKV7_BLOCK_SIZE:-}"
if [[ -z "${BLOCK_SIZE}" && "${MODEL_KIND,,}" == "13b" && "${TP_SIZE}" == "1" && "${PREFIX_CACHING}" == "1" ]]; then
  BLOCK_SIZE=512
fi

if [[ "${USE_V2}" == "1" ]]; then
  export VLLM_USE_V2_MODEL_RUNNER=1
else
  export VLLM_USE_V2_MODEL_RUNNER=0
fi

args=(
  serve "${MODEL_DIR}"
  --served-model-name "${MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --dtype bfloat16
  --tensor-parallel-size "${TP_SIZE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
)
if [[ -n "${BLOCK_SIZE}" ]]; then
  args+=(--block-size "${BLOCK_SIZE}")
fi

# Default: graph mode.  The plugin selects cudagraph_mode=FULL_DECODE_ONLY with
# compilation mode NONE (full decode CUDA graphs without torch.compile) when
# --enforce-eager is not passed.  Set RWKV7_ENFORCE_EAGER=1 for pure eager
# execution (the plugin's private decode/logits graphs remain available).
if [[ "${RWKV7_ENFORCE_EAGER:-0}" == "1" ]]; then
  args+=(--enforce-eager)
fi

if [[ "${USE_PLUGIN_FRONTEND}" == "1" ]]; then
  # Plugin tokenizer + renderer; no trust_remote_code required.
  args+=(--tokenizer-mode rwkv --reasoning-parser rwkv --tool-call-parser rwkv)
  if [[ "${RWKV7_ENABLE_TOOL_CHOICE:-1}" == "1" ]]; then
    args+=(--enable-auto-tool-choice)
  fi
else
  args+=(--trust-remote-code)
fi

if [[ "${PREFIX_CACHING}" == "1" ]]; then
  # The plugin's RWKV7ModelConfig hook also selects align automatically when
  # prefix caching is enabled; passing it explicitly makes the deployment
  # intent visible in logs.
  args+=(--enable-prefix-caching --mamba-cache-mode align)
else
  args+=(--no-enable-prefix-caching --mamba-cache-mode none)
fi

# For 3B-2611, chat_template.jinja is byte-identical to the template embedded
# in tokenizer_config.json; pin it explicitly.  For 13B-2608, leave the default
# (embedded template) unless the operator opts in via RWKV7_CHAT_TEMPLATE.
template_default=""
if [[ "${MODEL_KIND,,}" == "3b" ]]; then
  template_default="${MODEL_DIR}/chat_template.jinja"
fi
CHAT_TEMPLATE="${RWKV7_CHAT_TEMPLATE:-${template_default}}"
if [[ -n "${CHAT_TEMPLATE}" ]]; then
  args+=(--chat-template "${CHAT_TEMPLATE}")
fi

if [[ -n "${RWKV7_EXTRA_ARGS:-}" ]]; then
  # Intentionally word-split: callers pass e.g. RWKV7_EXTRA_ARGS="--seed 1".
  # shellcheck disable=SC2206
  args+=(${RWKV7_EXTRA_ARGS})
fi

echo "Launching vLLM for ${MODEL_NAME} (TP=${TP_SIZE}, V2=${USE_V2}, eager=${RWKV7_ENFORCE_EAGER:-0}, prefix_caching=${PREFIX_CACHING}, block_size=${BLOCK_SIZE:-default}, frontend=${USE_PLUGIN_FRONTEND})"
exec vllm "${args[@]}"
