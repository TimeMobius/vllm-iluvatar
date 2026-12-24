# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Central registration point for the RWKV7 chat frontend.

The plugin ships four loosely coupled frontend components that vLLM discovers
through process-global registries:

* ``vllm_iluvatar.tokenizers``  -> ``TokenizerRegistry["rwkv"]``
* ``vllm_iluvatar.renderers``   -> ``RENDERER_REGISTRY["rwkv"]``
* ``vllm_iluvatar.reasoning``   -> ``ReasoningParserManager["rwkv"]``
* ``vllm_iluvatar.tool_parsers``-> ``ToolParserManager["rwkv"]``

Importing each package performs an idempotent registration.  This module wraps
that in a single best-effort function so the general-plugins patch can call it
without letting a missing optional dependency (e.g. ``openai`` types or a
changed reasoning-parser API) break the rest of the plugin.
"""

from __future__ import annotations

import functools
import importlib

from vllm.logger import init_logger

logger = init_logger(__name__)

_FRONTEND_MODULES: tuple[tuple[str, str], ...] = (
    ("tokenizer", "vllm_iluvatar.tokenizers"),
    ("renderer", "vllm_iluvatar.renderers"),
    ("reasoning", "vllm_iluvatar.reasoning"),
    ("tool_parser", "vllm_iluvatar.tool_parsers"),
)

_shim_installed = False


def register_rwkv7_frontend() -> dict[str, bool]:
    """Import the RWKV frontend packages and register their vLLM hooks.

    Idempotent: package ``__init__`` modules check the registries before
    registering.  Each component is imported independently so one failing
    optional dependency does not prevent the other three from registering.

    Returns a mapping ``component -> imported_successfully`` for diagnostics.
    """
    results: dict[str, bool] = {}
    for component, module_name in _FRONTEND_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception:
            logger.exception(
                "RWKV7 frontend: failed to import/register %s (%s); "
                "other RWKV features remain available.",
                component,
                module_name,
            )
            results[component] = False
        else:
            results[component] = True
            logger.debug("RWKV7 frontend: registered %s (%s)", component, module_name)

    try:
        _install_generation_config_shim()
    except Exception:
        logger.exception(
            "RWKV7 frontend: failed to install the vLLM 0.27.1 generation-config shim."
        )

    return results


def _install_generation_config_shim() -> None:
    """Backport the newer ``BaseRenderer.get_generation_config_fields`` hook.

    vLLM 0.27.1's ``InputProcessor`` only calls ``renderer.get_eos_token_id()``
    and keeps the checkpoint's raw generation config, so the renderer's
    intended EOS list (``[<|im_end|>, <|endoftext|>]``) is not applied.
    Newer vLLM versions call ``get_generation_config_fields`` themselves; when
    that hook exists the shim is a harmless second call with the same result.
    """
    global _shim_installed
    if _shim_installed:
        return

    from vllm.v1.engine.input_processor import InputProcessor

    original_init = InputProcessor.__init__
    if getattr(original_init, "_rwkv7_frontend_wrapped", False):
        _shim_installed = True
        return

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        renderer = getattr(self, "renderer", None)
        hook = getattr(renderer, "get_generation_config_fields", None)
        if not callable(hook):
            return
        try:
            updated = hook(self.generation_config_fields)
        except Exception:
            logger.exception(
                "RWKV7 frontend: renderer.get_generation_config_fields failed; "
                "keeping the checkpoint generation config."
            )
            return
        if updated is not None:
            self.generation_config_fields = updated

    __init__._rwkv7_frontend_wrapped = True  # type: ignore[attr-defined]
    InputProcessor.__init__ = __init__  # type: ignore[method-assign]
    _shim_installed = True


__all__ = ["register_rwkv7_frontend"]
