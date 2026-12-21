# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Wiring for the out-of-tree RWKV7 model configuration.

Corresponds to: vllm/model_executor/models/config.py (MODELS_CONFIG_MAP)
                 vllm/transformers_utils/config.py (_CONFIG_REGISTRY)

ILU general-plugins patch, auto-discovered from
``ilu_patch.general_patches`` during ``register_general``.

Target   : out-of-tree ``RWKV7ForCausalLM`` configuration handling
Baseline : vLLM v0.27.1 (6e448d0)
Why      : community vLLM does not know the XiaoKe RWKV7 architecture, so it
           neither registers ``rwkv7`` with AutoConfig nor applies Mamba cache
           defaults (mamba_cache_mode/mamba_block_size) to it.
How      : add the config class to vLLM's config registry and map the
           architecture to the plugin's MambaModelConfig subclass.
Scope    : loading and configuring RWKV7 checkpoints; no inference kernels.
Remove   : when upstream vLLM ships native RWKV7 config/model support.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    """Register the out-of-tree RWKV7 config class and Mamba config handler."""
    p.register_once(
        __name__,
        _apply,
        detail="RWKV7 config registration and MambaModelConfig mapping",
    )


def _apply() -> None:
    from vllm.model_executor.models import config as vllm_models_config

    from vllm_iluvatar.models.rwkv7.plugin_config import (
        RWKV7ModelConfig,
        register_config,
    )

    register_config()
    vllm_models_config.MODELS_CONFIG_MAP["RWKV7ForCausalLM"] = RWKV7ModelConfig
