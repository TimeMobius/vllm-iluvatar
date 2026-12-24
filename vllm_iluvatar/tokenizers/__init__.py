# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from vllm-ascend ``vllm_ascend/tokenizers/__init__.py`` (Apache-2.0).
"""RWKV tokenizer package; importing it registers ``tokenizer_mode="rwkv"``."""

from __future__ import annotations

from vllm.tokenizers.registry import TokenizerRegistry

from vllm_iluvatar.tokenizers.rwkv import RWKVTokenizer

# Idempotent: repeated imports / plugin reloads must not warn or fail.
if "rwkv" not in TokenizerRegistry.tokenizers:
    TokenizerRegistry.register(
        "rwkv",
        "vllm_iluvatar.tokenizers.rwkv",
        "RWKVTokenizer",
    )

__all__ = ["RWKVTokenizer"]
