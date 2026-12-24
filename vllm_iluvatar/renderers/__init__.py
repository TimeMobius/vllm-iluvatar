# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from vllm-ascend ``vllm_ascend/renderers/__init__.py`` (Apache-2.0).
"""RWKV renderer package; importing it registers ``renderer_mode="rwkv"``."""

from __future__ import annotations

from vllm.renderers.registry import RENDERER_REGISTRY

from vllm_iluvatar.renderers.rwkv import RWKVRenderer

# Idempotent: repeated imports / plugin reloads must not warn or fail.
if "rwkv" not in RENDERER_REGISTRY.renderers:
    RENDERER_REGISTRY.register(
        "rwkv",
        "vllm_iluvatar.renderers.rwkv",
        "RWKVRenderer",
    )

__all__ = ["RWKVRenderer"]
