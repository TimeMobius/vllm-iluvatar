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
        # vLLM 0.31 / vllm-iluvatar defaults native Linear compute to online
        # W8A8 INT8 on ivcore11.  Preserve the BF16/FP16 checkpoint semantics
        # that the XiaoKe pipeline was validated with unless the operator
        # explicitly opts in via ilu_compute.linear.native_backend.
        additional = getattr(vllm_config, "additional_config", None)
        if additional is None:
            additional = {}
            vllm_config.additional_config = additional
        if isinstance(additional, dict):
            ilu_compute = additional.setdefault("ilu_compute", {})
            if isinstance(ilu_compute, dict):
                linear = ilu_compute.setdefault("linear", {})
                if isinstance(linear, dict):
                    linear.setdefault("native_backend", "original")
        # 13B TP=1: the default vLLM block size (16) forces an extra full-model
        # prefill forward for the last partial block (e.g. 194 tokens ->
        # 192+2).  A 512-token block removes that tail forward (TTFT
        # 0.267 -> 0.172s measured) while still caching long prefixes at
        # chunk ends.  Only apply when the operator did not choose a block or
        # mamba block size, and only for the single-GPU 13B shape; other
        # models/TP sizes keep their existing defaults.
        cache_config = vllm_config.cache_config
        model_config = getattr(vllm_config, "model_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        if (
            cache_config.enable_prefix_caching
            and not getattr(cache_config, "user_specified_block_size", False)
            and not getattr(cache_config, "user_specified_mamba_block_size", False)
            and getattr(hf_config, "hidden_size", 0) == 4096
            and getattr(hf_config, "num_hidden_layers", 0) == 61
            and getattr(parallel_config, "tensor_parallel_size", 1) == 1
        ):
            cache_config.block_size = 512
            cache_config.mamba_block_size = 512
            logger.info_once(
                "RWKV7: 13B TP=1 default cache block size set to 512 "
                "(override with --block-size; use 16 for finer short-prompt "
                "prefix-cache states)."
            )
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
