# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Attention metadata backend for RWKV7 linear (Mamba-style) state caches.

vLLM 0.27.1 captures full decode CUDA graphs with metadata created once at
capture time.  The stock ``LinearAttentionMetadataBuilder`` returns a fresh
tensor from ``mamba_get_block_table_tensor`` in align mode, so a captured
graph would keep pointing at the capture-time (dummy) state indices.  This
builder stages decode state indices into a persistent buffer and returns that
buffer, so the runtime ``build()`` refreshes the same memory the captured
graph reads.  In eager / non-full-graph modes the stock behavior is used.
"""

from __future__ import annotations

import torch

from vllm.v1.attention.backends.linear_attn import (
    LinearAttentionBackend,
    LinearAttentionMetadataBuilder,
)


class RWKV7LinearAttentionMetadataBuilder(LinearAttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        cg_mode = getattr(
            getattr(vllm_config, "compilation_config", None),
            "cudagraph_mode",
            None,
        )
        self._full_cudagraph = bool(
            cg_mode is not None and cg_mode.has_full_cudagraphs()
        )
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self._decode_state_indices = torch.zeros(
            max_num_seqs, dtype=torch.int32, device=device
        )

    def _stage_decode_state_indices(self, metadata):
        if not self._full_cudagraph or metadata.num_prefills != 0:
            return metadata
        n = metadata.state_indices_tensor.numel()
        if n <= 0 or n > self._decode_state_indices.numel():
            return metadata
        self._decode_state_indices[:n].copy_(
            metadata.state_indices_tensor[:n]
        )
        metadata.state_indices_tensor = self._decode_state_indices[:n]
        return metadata

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(
            common_prefix_len, common_attn_metadata, fast_build
        )
        return self._stage_decode_state_indices(metadata)


class RWKV7LinearAttentionBackend(LinearAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "RWKV7_LINEAR_ATTN"

    @staticmethod
    def get_builder_cls():
        return RWKV7LinearAttentionMetadataBuilder


__all__ = [
    "RWKV7LinearAttentionBackend",
    "RWKV7LinearAttentionMetadataBuilder",
]
