# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from vllm-ascend ``vllm_ascend/tool_parsers/__init__.py`` (Apache-2.0).
"""RWKV tool-parser package; registers the ``rwkv`` parser lazily."""

from __future__ import annotations

from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

from vllm_iluvatar.tool_parsers.rwkv_tool_parser import RWKVToolParser

# Idempotent: repeated imports / plugin reloads must not raise.
if "rwkv" not in ToolParserManager.tool_parsers:
    ToolParserManager.register_module(
        name="rwkv",
        module=RWKVToolParser,
        force=False,
    )

__all__ = ["RWKVToolParser"]
