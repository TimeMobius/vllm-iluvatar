#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
#
# Serve XiaoKe-5 RWKV7 with the vllm-iluvatar plugin.
#
# Run inside the SDK 5.0.0 development container (see
# /mnt/data/Codes/env/start_ilu_dev.sh):
#
#   docker exec -it ilu-dev bash -lc \
#       '/mnt/data/Codes/vllm-iluvatar/scripts/serve_xiaoke.sh 3b'
#
# Environment overrides:
#   RWKV7_PREFIX_CACHING=0|1   (default 1, mamba_cache_mode=align)
#   RWKV7_MAX_MODEL_LEN         (default 32768)
#   RWKV7_MAX_NUM_SEQS          (default 16)
#   RWKV7_MAX_NUM_BATCHED_TOKENS(default 2048)
#   RWKV7_TP_SIZE               (default: 1 for 3b, 2 for 13b)
#   RWKV7_GPU_MEMORY_UTILIZATION(default 0.90)
#   RWKV7_PORT / RWKV7_HOST     (default 8000 / 0.0.0.0)
#   RWKV7_CHAT_TEMPLATE         explicit template path; see the 13B note below
#   RWKV7_EXTRA_ARGS            extra arguments appended to vllm serve
#
# 13B-2608 has two chat templates: tokenizer_config.json embeds the older
# 2026-08 template, while chat_template.jinja is a newer 2026-09-20 template
# with a different XML tool protocol and enable_thinking behaviour.  This
# script leaves the template unspecified for 13B (vLLM/HF then uses the
# embedded one).  Set RWKV7_CHAT_TEMPLATE to the .jinja path to select the
# newer template; verify the expected protocol with your client before using
# prefix caching, because the template changes the prompt prefix.

set -euo pipefail

MODEL_KIND="${1:-3b}"
case "${MODEL_KIND}" in
  3b|3B)
    MODEL_DIR="/hikscale/models/XiaoKe/Xiaoke-5-3B-2611"
    MODEL_NAME="xiaoke-5-3b"
    TP_DEFAULT=1
    ;;
  13b|13B)
    MODEL_DIR="/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
    MODEL_NAME="xiaoke-5-13b"
    TP_DEFAULT=2
    ;;
  *)
    echo "Usage: $0 [3b|13b]" >&2
    exit 2
    ;;
esac

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "ERROR: model directory not found: ${MODEL_DIR}" >&2
  exit 1
fi

PREFIX_CACHING="${RWKV7_PREFIX_CACHING:-1}"
MAX_MODEL_LEN="${RWKV7_MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${RWKV7_MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${RWKV7_MAX_NUM_BATCHED_TOKENS:-2048}"
TP_SIZE="${RWKV7_TP_SIZE:-${TP_DEFAULT}}"
GPU_MEM_UTIL="${RWKV7_GPU_MEMORY_UTILIZATION:-0.90}"
PORT="${RWKV7_PORT:-8000}"
HOST="${RWKV7_HOST:-0.0.0.0}"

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
  --trust-remote-code
  --enforce-eager
)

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

echo "Launching vLLM for ${MODEL_NAME} (TP=${TP_SIZE}, eager, prefix_caching=${PREFIX_CACHING})"
exec vllm "${args[@]}"
