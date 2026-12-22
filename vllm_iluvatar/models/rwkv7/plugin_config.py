# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""vLLM configuration hooks for the out-of-tree RWKV7 model.

The community ``MODELS_CONFIG_MAP`` only knows in-tree Mamba architectures.
The plugin installs this handler from ``patch_rwkv7.py`` so that out-of-tree
``RWKV7ForCausalLM`` receives the same cache-mode/block-size defaults as the
in-tree Mamba models.

The handler keeps explicit compile settings when
``VLLM_ILUVATAR_RWKV7_ENABLE_COMPILE=1``.  Otherwise it selects:
  * ``--enforce-eager``: mode=NONE, cudagraph_mode=NONE (private decode/logits
    graphs still work);
  * default non-eager: mode=NONE, cudagraph_mode=FULL_DECODE_ONLY (full decode
    CUDA graphs captured by vLLM without torch.compile; prefill/mixed eager).
"""

from __future__ import annotations

import os

from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.models.config import MambaModelConfig

logger = init_logger(__name__)

ENV_ENABLE_COMPILE = "VLLM_ILUVATAR_RWKV7_ENABLE_COMPILE"


class RWKV7ModelConfig(MambaModelConfig):
    """Extend the in-tree Mamba config handler with RWKV7 defaults."""

    @classmethod
    def verify_and_update_config(cls, vllm_config) -> None:
        # Applies the standard Mamba rules:
        #   * prefix caching on + mode=none  -> align
        #   * mamba_block_size -> block_size / max_model_len
        #   * chunked prefill required for align
        super().verify_and_update_config(vllm_config)
        if os.environ.get(ENV_ENABLE_COMPILE, "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return
        comp = vllm_config.compilation_config
        enforce_eager = bool(
            getattr(getattr(vllm_config, "model_config", None), "enforce_eager", False)
        )
        if enforce_eager:
            if comp.mode is None:
                comp.mode = CompilationMode.NONE
            if comp.cudagraph_mode is None:
                comp.cudagraph_mode = CUDAGraphMode.NONE
            logger.info_once(
                "RWKV7: eager mode selected (--enforce-eager); private "
                "decode/logits graphs remain available."
            )
        else:
            # Full decode CUDA graphs work without torch.compile.  Piecewise
            # compilation is not supported by the plugin, so default to a
            # graph-only configuration unless the caller explicitly provided
            # compilation settings (or enabled the compile override env).
            if comp.mode is None:
                comp.mode = CompilationMode.NONE
            if comp.cudagraph_mode is None:
                comp.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
            logger.info_once(
                "RWKV7: non-eager mode selected (mode=%s, cudagraph_mode=%s); "
                "full decode CUDA graphs are captured by vLLM, prefill/mixed "
                "batches stay eager. Set --enforce-eager to disable graphs.",
                comp.mode,
                comp.cudagraph_mode,
            )


def register_config() -> None:
    """Register the checkpoint config class with vLLM and transformers."""
    from transformers import AutoConfig

    from vllm.transformers_utils import config as vllm_config_mod

    from vllm_iluvatar.models.rwkv7.configuration_rwkv7 import RWKV7Config

    vllm_config_mod._CONFIG_REGISTRY["rwkv7"] = RWKV7Config
    AutoConfig.register("rwkv7", RWKV7Config, exist_ok=True)


__all__ = ["ENV_ENABLE_COMPILE", "RWKV7ModelConfig", "register_config"]
