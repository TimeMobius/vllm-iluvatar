# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from vllm-ascend ``vllm_ascend/reasoning/__init__.py`` (Apache-2.0).
"""RWKV reasoning-parser package; registers the ``rwkv`` parser lazily."""

from __future__ import annotations

from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager

from vllm_iluvatar.reasoning.rwkv_reasoning_parser import RWKVReasoningParser

# Idempotent: repeated imports / plugin reloads must not raise.
if "rwkv" not in ReasoningParserManager.reasoning_parsers:
    ReasoningParserManager.register_module(
        name="rwkv",
        module=RWKVReasoningParser,
        force=False,
    )

__all__ = ["RWKVReasoningParser"]
