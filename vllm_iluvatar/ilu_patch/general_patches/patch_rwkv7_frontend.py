# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Wiring for the RWKV7 tokenizer / renderer / reasoning / tool frontend.

Corresponds to the general-plugins registration of:
  * vllm/tokenizers/registry.py       (TokenizerRegistry)
  * vllm/renderers/registry.py        (RENDERER_REGISTRY)
  * vllm/reasoning/abs_reasoning_parsers.py (ReasoningParserManager)
  * vllm/tool_parsers/abstract_tool_parser.py (ToolParserManager)

ILU general-plugins patch, auto-discovered from
``ilu_patch.general_patches`` during ``register_general``.

Target   : ``--tokenizer-mode rwkv``, ``--reasoning-parser rwkv``,
           ``--tool-call-parser rwkv`` and the matching renderer mode.
Baseline : vLLM v0.27.1 (6e448d0)
Why      : community vLLM has no native RWKV tokenizer/renderer, and the plugin
           previously relied on ``--trust-remote-code`` plus the checkpoint's
           HuggingFace ``RwkvTokenizer`` with no reasoning/tool parsing.
How      : import the four plugin frontend packages (their ``__init__`` modules
           register with the vLLM registries idempotently) and install a narrow
           compatibility shim for the renderer's generation-config EOS hook.
Scope    : request preprocessing and output parsing only; no model/kernel code.
Remove   : when upstream vLLM ships native RWKV frontend modules.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    """Register the RWKV7 frontend components (idempotent)."""
    p.register_once(
        __name__,
        _apply,
        detail=(
            "RWKV7 tokenizer/renderer/reasoning/tool-parser registration "
            "and generation-config EOS shim"
        ),
    )


def _apply() -> None:
    from vllm_iluvatar.models.rwkv7.frontend import register_rwkv7_frontend

    results = register_rwkv7_frontend()
    failed = [name for name, ok in results.items() if not ok]
    if failed:
        # Keep the remaining plugins working; surface the partial failure.
        from vllm.logger import init_logger

        init_logger(__name__).warning(
            "RWKV7 frontend: some components failed to register: %s",
            ", ".join(failed),
        )
