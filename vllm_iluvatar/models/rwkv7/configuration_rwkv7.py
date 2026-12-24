# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""HuggingFace configuration for RWKV7.

Adapted from the upstream vLLM RWKV7 configuration in
https://github.com/TimeMobius/vllm/tree/codex/rwkv7-sp-fast
(``vllm/transformers_utils/configs/rwkv7.py``, Apache-2.0).  The checkpoint
format consumed here is the XiaoKe-5 RWKV7 HuggingFace format
(``model_type="rwkv7"``, ``architectures=["RWKV7ForCausalLM"]``).

Changes for vllm-iluvatar:
  * Kept ``value_dim`` validation identical to the XiaoKe checkpoint config
    (per-layer ``value_dim`` divisible by ``num_heads``).
  * Kept the ``Rwkv7Config`` alias used by earlier exports.
"""

from __future__ import annotations

from transformers.configuration_utils import PretrainedConfig


class RWKV7Config(PretrainedConfig):
    model_type = "rwkv7"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        attn_mode: str = "chunk",
        hidden_size: int = 2048,
        hidden_ratio: int | None = 4,
        intermediate_size: int | None = None,
        num_hidden_layers: int = 24,
        head_dim: int | None = 64,
        num_heads: int | None = None,
        decay_low_rank_dim: int = 64,
        gate_low_rank_dim: int = 128,
        a_low_rank_dim: int = 64,
        v_low_rank_dim: int = 16,
        hidden_act: str = "sqrelu",
        max_position_embeddings: int = 2048,
        norm_first: bool = True,
        norm_bias: bool = True,
        norm_eps: float = 1e-5,
        attn: dict | None = None,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_norm: bool = False,
        fuse_cross_entropy: bool = False,
        fuse_linear_cross_entropy: bool = False,
        use_l2warp: bool = True,
        vocab_size: int = 32000,
        value_dim: int | list[int] | None = None,
        **kwargs,
    ) -> None:
        self.attn_mode = attn_mode
        self.hidden_size = hidden_size
        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.norm_first = norm_first
        self.num_hidden_layers = num_hidden_layers

        if head_dim is None and num_heads is not None:
            head_dim = hidden_size // num_heads
        elif head_dim is not None and num_heads is None:
            num_heads = hidden_size // head_dim
        elif head_dim is None and num_heads is None:
            raise ValueError("Either `head_dim` or `num_heads` must be specified.")

        if head_dim * num_heads != hidden_size:
            raise ValueError("`head_dim * num_heads` must equal `hidden_size`.")

        if value_dim is None:
            value_dim = [hidden_size] * num_hidden_layers
        elif isinstance(value_dim, int):
            value_dim = [value_dim] * num_hidden_layers
        elif len(value_dim) != num_hidden_layers:
            raise ValueError(
                "`value_dim` must have the same length as `num_hidden_layers`."
            )

        for dim in value_dim:
            if dim % num_heads != 0:
                raise ValueError(
                    "Every `value_dim` entry must be divisible by `num_heads`."
                )

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.value_dim = value_dim
        self.decay_low_rank_dim = decay_low_rank_dim
        self.gate_low_rank_dim = gate_low_rank_dim
        self.a_low_rank_dim = a_low_rank_dim
        self.v_low_rank_dim = v_low_rank_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.norm_bias = norm_bias
        self.norm_eps = norm_eps
        self.attn = attn
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        self.fuse_norm = fuse_norm
        self.fuse_cross_entropy = fuse_cross_entropy
        self.fuse_linear_cross_entropy = fuse_linear_cross_entropy
        self.use_l2warp = use_l2warp
        self.vocab_size = vocab_size

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


Rwkv7Config = RWKV7Config

__all__ = ["RWKV7Config", "Rwkv7Config"]
