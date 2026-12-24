#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
#
# Offline W8A8 INT8 quantization for XiaoKe-5 / RWKV7 checkpoints.
#
# The input checkpoint is read-only; a new directory with compressed-tensors
# config.json and safetensors shards is written. Run inside the SDK container.
#
# Usage:
#   scripts/quantize_xiaoke_w8a8.sh <input-model-dir> <output-dir> \
#     [full|attn|ffn|ffn_value|ffn_no_edge_layers|attn_ffn_value|attn_ffn_no_edge_layers]
#
# Profiles (W8A8: per-channel symmetric INT8 weights + per-token dynamic INT8
# activations; LoRA / embedding / lm_head stay BF16):
#   full                     : attn r/k/v/o + ffn key/value, 366 tensors, ~14 GiB (max speed, quality cost)
#   attn                     : attn r/k/v/o only,            244 tensors, ~21 GiB (safe quality)
#   ffn                      : ffn key/value only,           122 tensors, ~18 GiB (PPL +4.4%)
#   ffn_value                : ffn value only,                61 tensors, ~21 GiB (safest quality)
#   ffn_no_edge_layers       : ffn key/value, skip layers 0/60, 118 tensors, ~18 GiB (PPL +1.1%)
#   attn_ffn_value           : attn + ffn value,             305 tensors, ~18 GiB (PPL +1.4%)
#   attn_ffn_no_edge_layers  : attn + ffn key/value, skip layers 0/60, 362 tensors, ~14 GiB
#                              (recommended balance: PPL +1.5%, ~1.3-1.5x)
#
# Example:
#   scripts/quantize_xiaoke_w8a8.sh \
#     /hikscale/models/XiaoKe/Xiaoke-5-13B-2608 \
#     /mnt/data/Codes/experiments/quant13b/models/Xiaoke-5-13B-2608-W8A8 \
#     full
#
# After conversion, point ``vllm serve`` at the output directory. No
# ``--quantization`` flag is needed; the checkpoint's config.json carries the
# compressed-tensors quantization_config and the plugin's IluQuantConfig
# selects the W8A8 scheme automatically.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 <input-model-dir> <output-dir> [full|attn|ffn|ffn_value|ffn_no_edge_layers|attn_ffn_value|attn_ffn_no_edge_layers]" >&2
  exit 2
fi

INPUT_DIR=$1
OUTPUT_DIR=$2
PROFILE=${3:-full}

case "${PROFILE}" in
  full) CONFIG_NAME=rwkv7_dense_w8a8 ;;
  attn) CONFIG_NAME=rwkv7_attn_w8a8 ;;
  ffn)  CONFIG_NAME=rwkv7_ffn_w8a8 ;;
  ffn_value) CONFIG_NAME=rwkv7_ffn_value_w8a8 ;;
  ffn_no_edge_layers) CONFIG_NAME=rwkv7_ffn_no_edge_layers_w8a8 ;;
  attn_ffn_value) CONFIG_NAME=rwkv7_attn_ffn_value_w8a8 ;;
  attn_ffn_no_edge_layers) CONFIG_NAME=rwkv7_attn_ffn_no_edge_layers_w8a8 ;;
  *)
    echo "Unknown profile '${PROFILE}'; expected full, attn, ffn, ffn_value, ffn_no_edge_layers, attn_ffn_value or attn_ffn_no_edge_layers" >&2
    exit 2
    ;;
esac

if [[ ! -d "${INPUT_DIR}" ]]; then
  echo "ERROR: input model directory not found: ${INPUT_DIR}" >&2
  exit 1
fi
if [[ "$(realpath -m "${INPUT_DIR}")" == "$(realpath -m "${OUTPUT_DIR}")" ]]; then
  echo "ERROR: input and output directories must differ" >&2
  exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
EXAMPLES_DIR="${REPO_ROOT}/examples/iluvatar-compressed-tensors"

exec python3 "${EXAMPLES_DIR}/quant.py" \
  --input "${INPUT_DIR}" \
  --output "${OUTPUT_DIR}" \
  --configs "${EXAMPLES_DIR}/configs/${CONFIG_NAME}.json" \
  --rules "${EXAMPLES_DIR}/rules/${CONFIG_NAME}.json" \
  --device cuda
