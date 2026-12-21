# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Inference-only RWKV7 implementation for vLLM on Iluvatar CoreX.

This is an out-of-tree vLLM model.  It implements the XiaoKe-5 RWKV7
checkpoint format (``model_type="rwkv7"``) as a pure recurrent model:

* every transformer-like block owns three state tensors
  (attention token-shift state, recurrent matrix state, FFN token-shift state);
* there is no KV cache;
* prefills can be packed across requests and are processed sequence by
  sequence, while decode batches are processed in one vectorised step.

The algorithm follows the HuggingFace reference shipped with
``Xiaoke-5-3B-2611/modeling_rwkv7.py`` and the RWKV7 vLLM implementation in
``https://github.com/TimeMobius/vllm/tree/codex/rwkv7-sp-fast`` (Apache-2.0).
The vLLM-specific state/Mamba plumbing follows that upstream implementation
and was adapted to vLLM v0.27.1's MambaSpec/MambaBase API without requiring
the prefill-checkpoint extensions added after v0.27.1.

The first port deliberately uses correctness-first PyTorch maths.  The fused
Triton/CUDA kernels from the NVIDIA branch are not used; they are specific to
NVIDIA CUDA and are not available on Iluvatar CoreX.  Fused CoreX kernels can
be added behind explicit feature flags later without changing the state
layout or the model interface.

Changes vs the NVIDIA reference:
  * Removed NVIDIA CUDA/Triton kernel dependencies and CUDA-graph specific
    custom operators; decode uses batched PyTorch maths and prefill uses
    per-sequence recurrent loops.
  * Removed the ``mamba_cache_mode="all"`` internal checkpoint path (vLLM
    0.27.1 has no prefill checkpoint metadata in MambaSpec).
  * The recurrent state is stored in FP32 and both token-shift states in
    FP32; all state tensors are exposed through MambaBase.bind_kv_cache().
  * Prefill reads the previous state when ``seq_len > query_len`` and starts
    from zero otherwise.  This makes chunked prefill and block-aligned prefix
    caching work without an extra metadata field.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN as HF_ACT2FN

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    model_parallel_is_initialized,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import HasInnerState, IsAttentionFree
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    make_layers,
    maybe_prefix,
)
from vllm.v1.attention.backends.linear_attn import LinearAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_iluvatar.models.rwkv7.configuration_rwkv7 import RWKV7Config

LOG_DECAY_SCALE = -0.6065306597126334
RWKV7_STATE_DTYPE = torch.float32


def get_tp_world_size() -> int:
    if model_parallel_is_initialized():
        return get_tensor_model_parallel_world_size()
    return 1


def get_tp_rank() -> int:
    if model_parallel_is_initialized():
        return get_tensor_model_parallel_rank()
    return 0


def _get_intermediate_size(config) -> int:
    if config.intermediate_size is not None:
        return int(config.intermediate_size)
    hidden_ratio = 4 if config.hidden_ratio is None else config.hidden_ratio
    intermediate_size = int(config.hidden_size * hidden_ratio)
    return 32 * ((intermediate_size + 31) // 32)


def _validate_tensor_parallel_config(config) -> None:
    tp_size = get_tp_world_size()
    if tp_size == 1:
        return
    if config.hidden_size != config.num_heads * config.head_dim:
        raise ValueError(
            "RWKV7 requires hidden_size == num_heads * head_dim; got "
            f"{config.hidden_size} != {config.num_heads} * {config.head_dim}."
        )
    for name, value in (
        ("hidden_size", config.hidden_size),
        ("num_heads", config.num_heads),
        ("intermediate_size", _get_intermediate_size(config)),
    ):
        if value % tp_size != 0:
            raise ValueError(
                f"RWKV7 tensor parallelism requires {name}={value} to be "
                f"divisible by tensor_parallel_size={tp_size}."
            )
    invalid = [dim for dim in config.value_dim if dim % tp_size != 0]
    if invalid:
        raise ValueError(
            "RWKV7 tensor parallelism requires every value_dim to be "
            f"divisible by tensor_parallel_size={tp_size}; got {config.value_dim}."
        )


def sqrelu(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


def get_activation_fn(name: str):
    if name == "sqrelu":
        return sqrelu
    if name not in HF_ACT2FN:
        raise ValueError(f"Unsupported RWKV7 activation: {name}")
    return HF_ACT2FN[name]


def token_shift_with_cache(
    hidden_states: torch.Tensor, cached_state: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (delta, final_state) for a single sequence [T, hidden]."""
    seq_len = hidden_states.shape[0]
    delta = torch.empty_like(hidden_states)
    if seq_len == 0:
        final_state = (
            cached_state
            if cached_state is not None
            else hidden_states.new_empty(hidden_states.shape[-1])
        )
        return delta, final_state
    if cached_state is None:
        delta[0] = -hidden_states[0]
    else:
        delta[0] = cached_state.to(hidden_states.dtype) - hidden_states[0]
    if seq_len > 1:
        delta[1:] = hidden_states[:-1] - hidden_states[1:]
    return delta, hidden_states[-1]


class RWKV7LoRA(nn.Module):
    """LoRA branch used by W/A/V/G gates.

    The low-rank projection is replicated while the output projection is
    column-parallel over attention heads.  This preserves the checkpoint names
    ``lora.0.weight``, ``lora.2.weight`` and ``lora.2.bias``.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        low_rank_dim: int,
        bias: bool,
        activation: str | None,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if activation is None:
            act: nn.Module = nn.Identity()
        elif activation == "sigmoid":
            act = nn.Sigmoid()
        elif activation == "tanh":
            act = nn.Tanh()
        else:
            raise ValueError(f"Unsupported RWKV7 LoRA activation: {activation}")
        self.lora = nn.Sequential(
            ReplicatedLinear(
                input_dim,
                low_rank_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.lora.0",
            ),
            act,
            ColumnParallelLinear(
                low_rank_dim,
                output_dim,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.lora.2",
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.lora[0](x)
        x = self.lora[1](x)
        x, bias = self.lora[2](x)
        if bias is not None:
            x = x + bias
        return x


class RWKV7GroupNorm(nn.Module):
    """Per-head GroupNorm used at the end of the RWKV7 attention block.

    Parameters are kept at full width so checkpoint loading matches the
    HuggingFace names; each TP rank reads its local slice.
    """

    def __init__(
        self, num_heads: int, head_dim: int, value_dim: int, eps: float
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.value_dim = value_dim
        self.tp_rank = get_tp_rank()
        self.tp_size = get_tp_world_size()
        self.local_num_heads = self.num_heads // self.tp_size
        self.local_value_dim = self.value_dim // self.tp_size
        self.value_start = self.tp_rank * self.local_value_dim
        self.value_end = self.value_start + self.local_value_dim
        self.eps = self.head_dim * eps
        self.weight = nn.Parameter(torch.ones(self.value_dim))
        self.bias = nn.Parameter(torch.zeros(self.value_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight[self.value_start : self.value_end]
        bias = self.bias[self.value_start : self.value_end]
        x = x.to(torch.float32)
        x = F.group_norm(
            x.unsqueeze(-1),
            num_groups=self.local_num_heads,
            weight=weight.to(torch.float32),
            bias=bias.to(torch.float32),
            eps=self.eps,
        )
        return x.squeeze(-1)


class RWKV7FeedForward(nn.Module):
    def __init__(
        self,
        config,
        layer_idx: int,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        _validate_tensor_parallel_config(config)
        intermediate_size = _get_intermediate_size(config)
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.act_fn = get_activation_fn(config.hidden_act)
        self.x_k = nn.Parameter(torch.zeros(self.hidden_size))
        self.key = ColumnParallelLinear(
            self.hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key",
        )
        self.value = RowParallelLinear(
            intermediate_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value",
        )

    def _apply_ffn(self, mixed: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.key(mixed)
        hidden = self.act_fn(hidden)
        hidden, _ = self.value(hidden)
        return hidden

    def forward_prefill(
        self, hidden_states: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        mixed = hidden_states + delta * self.x_k
        return self._apply_ffn(mixed)

    def forward_decode(
        self, hidden_states: torch.Tensor, cached_state: torch.Tensor
    ) -> torch.Tensor:
        delta = cached_state.to(hidden_states.dtype) - hidden_states
        mixed = hidden_states + delta * self.x_k
        return self._apply_ffn(mixed)


class RWKV7Attention(nn.Module):
    def __init__(
        self,
        config,
        layer_idx: int,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        _validate_tensor_parallel_config(config)
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.value_dim = config.value_dim[layer_idx]
        self.head_v_dim = self.value_dim // self.num_heads
        self.tp_rank = get_tp_rank()
        self.tp_size = get_tp_world_size()
        self.local_num_heads = self.num_heads // self.tp_size
        self.local_key_dim = self.hidden_size // self.tp_size
        self.local_value_dim = self.value_dim // self.tp_size
        self.key_start = self.tp_rank * self.local_key_dim
        self.key_end = self.key_start + self.local_key_dim
        self.value_start = self.tp_rank * self.local_value_dim
        self.value_end = self.value_start + self.local_value_dim

        self.x_r = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_w = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_k = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_v = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_a = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_g = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.k_k = nn.Parameter(torch.zeros(self.hidden_size))
        self.k_a = nn.Parameter(torch.zeros(self.hidden_size))
        self.r_k = nn.Parameter(torch.zeros(self.num_heads, self.head_dim))

        self.r_proj = ColumnParallelLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.r_proj",
        )
        self.k_proj = ColumnParallelLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.k_proj",
        )
        self.v_proj = ColumnParallelLinear(
            self.hidden_size,
            self.value_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.v_proj",
        )
        self.o_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.w_lora = RWKV7LoRA(
            self.hidden_size,
            self.hidden_size,
            config.decay_low_rank_dim,
            bias=True,
            activation="tanh",
            quant_config=quant_config,
            prefix=f"{prefix}.w_lora",
        )
        self.a_lora = RWKV7LoRA(
            self.hidden_size,
            self.hidden_size,
            config.a_low_rank_dim,
            bias=True,
            activation=None,
            quant_config=quant_config,
            prefix=f"{prefix}.a_lora",
        )
        if layer_idx != 0:
            self.v_lora = RWKV7LoRA(
                self.hidden_size,
                self.value_dim,
                config.v_low_rank_dim,
                bias=True,
                activation=None,
                quant_config=quant_config,
                prefix=f"{prefix}.v_lora",
            )
        self.g_lora = RWKV7LoRA(
            self.hidden_size,
            self.value_dim,
            config.gate_low_rank_dim,
            bias=False,
            activation="sigmoid",
            quant_config=quant_config,
            prefix=f"{prefix}.g_lora",
        )
        self.g_norm = RWKV7GroupNorm(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            value_dim=self.value_dim,
            eps=config.norm_eps,
        )

    def _mix_inputs(
        self, hidden_states: torch.Tensor, delta: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        x_r = self.x_r.squeeze(0).squeeze(0)
        x_w = self.x_w.squeeze(0).squeeze(0)
        x_k = self.x_k.squeeze(0).squeeze(0)
        x_v = self.x_v.squeeze(0).squeeze(0)
        x_a = self.x_a.squeeze(0).squeeze(0)
        x_g = self.x_g.squeeze(0).squeeze(0)
        return (
            hidden_states + delta * x_r,
            hidden_states + delta * x_w,
            hidden_states + delta * x_k,
            hidden_states + delta * x_v,
            hidden_states + delta * x_a,
            hidden_states + delta * x_g,
        )

    def _project(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        v_first: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        xr, xw, xk, xv, xa, xg = self._mix_inputs(hidden_states, delta)
        r, _ = self.r_proj(xr)
        w = LOG_DECAY_SCALE * self.w_lora(xw).sigmoid()
        k, _ = self.k_proj(xk)
        v, _ = self.v_proj(xv)
        if self.layer_idx == 0:
            v_first_out = v
        else:
            if v_first is None:
                raise ValueError("RWKV7 layers after layer 0 require v_first.")
            v = torch.lerp(v, v_first, self.v_lora(xv).sigmoid())
            v_first_out = v_first
        a = self.a_lora(xa).sigmoid()
        g = self.g_lora(xg)

        r = r.view(-1, self.local_num_heads, self.head_dim).float()
        w = w.view(-1, self.local_num_heads, self.head_dim).float()
        k = k.view(-1, self.local_num_heads, self.head_dim).float()
        a = a.view(-1, self.local_num_heads, self.head_dim).float()
        v = v.view(-1, self.local_num_heads, self.head_v_dim).float()

        k_k = self.k_k[self.key_start : self.key_end].view(
            self.local_num_heads, self.head_dim
        ).float()
        k_a = self.k_a[self.key_start : self.key_end].view(
            self.local_num_heads, self.head_dim
        ).float()
        kk = F.normalize(k * k_k, dim=-1, p=2.0)
        k = k * (1 + (a - 1) * k_a)
        return r, w, k, v, kk, a, g, v_first_out

    def _recurrent_sequence(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kk: torch.Tensor,
        a: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = []
        for idx in range(r.shape[0]):
            sa = (state * (-kk[idx]).unsqueeze(-1)).sum(dim=-2)
            state = (
                torch.exp(w[idx]).unsqueeze(-1) * state
                + (kk[idx] * a[idx]).unsqueeze(-1) * sa.unsqueeze(-2)
                + k[idx].unsqueeze(-1) * v[idx].unsqueeze(-2)
            )
            outputs.append((state * r[idx].unsqueeze(-1)).sum(dim=-2))
        return torch.stack(outputs, dim=0), state

    def _recurrent_step(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kk: torch.Tensor,
        a: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sa = (state * (-kk).unsqueeze(-1)).sum(dim=-2)
        state = (
            torch.exp(w).unsqueeze(-1) * state
            + (kk * a).unsqueeze(-1) * sa.unsqueeze(-2)
            + k.unsqueeze(-1) * v.unsqueeze(-2)
        )
        out = (state * r.unsqueeze(-1)).sum(dim=-2)
        return out, state

    def _finalize(
        self,
        recurrent_output: torch.Tensor,
        r: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        hidden_dtype: torch.dtype,
    ) -> torch.Tensor:
        output = recurrent_output.reshape(-1, self.local_value_dim)
        output = self.g_norm(output)
        r_k = self.r_k[
            self.tp_rank * self.local_num_heads : (self.tp_rank + 1)
            * self.local_num_heads
        ].float()
        correction = (
            (r * k * r_k.unsqueeze(0)).sum(dim=-1, keepdim=True) * v
        ).reshape(-1, self.local_value_dim)
        output = (output + correction) * g.float()
        output = output.to(hidden_dtype)
        output, _ = self.o_proj(output)
        return output

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        recurrent_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r, w, k, v, kk, a, g, v_first_out = self._project(
            hidden_states, delta, v_first
        )
        if recurrent_state is None:
            recurrent_state = torch.zeros(
                self.local_num_heads,
                self.head_dim,
                self.head_v_dim,
                dtype=torch.float32,
                device=hidden_states.device,
            )
        else:
            recurrent_state = recurrent_state.to(torch.float32)
        recurrent_output, final_state = self._recurrent_sequence(
            r, w, k, v, kk, a, recurrent_state
        )
        output = self._finalize(
            recurrent_output, r, k, v, g, hidden_states.dtype
        )
        return output, final_state, v_first_out

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        cached_shift_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta = cached_shift_state.to(hidden_states.dtype) - hidden_states
        r, w, k, v, kk, a, g, v_first_out = self._project(
            hidden_states, delta, v_first
        )
        recurrent_output, final_state = self._recurrent_step(
            r, w, k, v, kk, a, recurrent_state.to(torch.float32)
        )
        output = self._finalize(
            recurrent_output, r, k, v, g, hidden_states.dtype
        )
        return output, final_state, v_first_out


class RWKV7Block(nn.Module, MambaBase):
    """One RWKV7 block; also the owner of its Mamba state cache page."""

    def __init__(
        self,
        config,
        layer_idx: int,
        model_config,
        cache_config,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.value_dim = config.value_dim[layer_idx]
        self.local_value_dim = self.value_dim // get_tp_world_size()

        self.pre_norm = None
        if config.norm_first and layer_idx == 0:
            self.pre_norm = nn.LayerNorm(
                config.hidden_size,
                eps=config.norm_eps,
                elementwise_affine=True,
                bias=config.norm_bias,
            )
        self.attn_norm = nn.LayerNorm(
            config.hidden_size,
            eps=config.norm_eps,
            elementwise_affine=True,
            bias=config.norm_bias,
        )
        self.attn = RWKV7Attention(
            config=config,
            layer_idx=layer_idx,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        self.ffn_norm = nn.LayerNorm(
            config.hidden_size,
            eps=config.norm_eps,
            elementwise_affine=True,
            bias=config.norm_bias,
        )
        self.ffn = RWKV7FeedForward(
            config=config,
            layer_idx=layer_idx,
            quant_config=quant_config,
            prefix=f"{prefix}.ffn",
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        # Replaced by MambaBase.bind_kv_cache() before the first forward.
        self.kv_cache = (
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
        )

    # -- MambaBase interface -------------------------------------------------

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.LINEAR

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        return (
            (self.hidden_size,),
            (
                self.num_heads // get_tp_world_size(),
                self.head_dim,
                self.value_dim // self.num_heads,
            ),
            (self.hidden_size,),
        )

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        # Token-shift states are small and storing them in FP32 keeps the
        # reference token_shift semantics exact.  The recurrent matrix state
        # must stay FP32 regardless of model dtype.
        return (
            RWKV7_STATE_DTYPE,
            RWKV7_STATE_DTYPE,
            RWKV7_STATE_DTYPE,
        )

    # -- block forward helpers ----------------------------------------------

    def _forward_prefill_sequence(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attn_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        ffn_shift_state: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        residual = hidden_states
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)
        attn_input = self.attn_norm(residual)
        attn_delta, final_attn_shift = token_shift_with_cache(
            attn_input, attn_shift_state
        )
        attn_out, final_recurrent, v_first_out = self.attn.forward_prefill(
            attn_input, attn_delta, recurrent_state, v_first
        )
        hidden_states = residual + attn_out

        ffn_input = self.ffn_norm(hidden_states)
        ffn_delta, final_ffn_shift = token_shift_with_cache(
            ffn_input, ffn_shift_state
        )
        ffn_out = self.ffn.forward_prefill(ffn_input, ffn_delta)
        hidden_states = hidden_states + ffn_out
        return (
            hidden_states,
            v_first_out,
            final_attn_shift,
            final_recurrent,
            final_ffn_shift,
        )

    def _forward_decode_batch(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attn_shift_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        ffn_shift_state: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        residual = hidden_states
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)
        attn_input = self.attn_norm(residual)
        attn_out, final_recurrent, v_first_out = self.attn.forward_decode(
            attn_input,
            attn_shift_state,
            recurrent_state,
            v_first,
        )
        hidden_states = residual + attn_out

        ffn_input = self.ffn_norm(hidden_states)
        ffn_out = self.ffn.forward_decode(ffn_input, ffn_shift_state)
        hidden_states = hidden_states + ffn_out
        return (
            hidden_states,
            v_first_out,
            attn_input,
            final_recurrent,
            ffn_input,
        )

    # -- metadata-driven batch forward --------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attn_metadata: LinearAttentionMetadata | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if attn_metadata is None:
            # Offline/no-forward-context path used by small unit tests.
            out, vf_out, _, _, _ = self._forward_prefill_sequence(
                hidden_states,
                v_first,
                None,
                None,
                None,
            )
            return out, vf_out

        if not self.kv_cache or self.kv_cache[0].numel() == 0:
            raise RuntimeError(
                "RWKV7 state cache has not been bound; "
                "MambaBase.bind_kv_cache() must run before forward."
            )

        num_decodes = int(attn_metadata.num_decodes)
        num_prefills = int(attn_metadata.num_prefills)
        num_decode_tokens = int(attn_metadata.num_decode_tokens)
        num_prefill_tokens = int(attn_metadata.num_prefill_tokens)
        total_tokens = hidden_states.shape[0]
        if num_decode_tokens != num_decodes:
            raise NotImplementedError(
                "RWKV7 currently supports one scheduled token per decode "
                f"request; got num_decode_tokens={num_decode_tokens}, "
                f"num_decodes={num_decodes}."
            )
        if total_tokens != num_decode_tokens + num_prefill_tokens:
            # Some runner paths pad the batch.  Only process real tokens.
            hidden_states = hidden_states[: num_decode_tokens + num_prefill_tokens]
            if v_first is not None:
                v_first = v_first[: num_decode_tokens + num_prefill_tokens]
            total_tokens = num_decode_tokens + num_prefill_tokens

        output = torch.empty_like(hidden_states)
        v_first_out: torch.Tensor | None
        if v_first is None:
            # Layer 0 creates v_first.
            v_first_out = None
            if num_decode_tokens > 0:
                v_first_out = torch.empty(
                    (num_decode_tokens, self.local_value_dim),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
            if num_prefill_tokens > 0:
                prefill_vf = torch.empty(
                    (num_prefill_tokens, self.local_value_dim),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                v_first_out = (
                    prefill_vf
                    if v_first_out is None
                    else torch.cat((v_first_out, prefill_vf), dim=0)
                )
        else:
            v_first_out = torch.empty_like(v_first)

        # Decode requests are one token each and come first in the reordered
        # batch; prefill tokens follow.
        if num_decode_tokens > 0:
            slot_ids = attn_metadata.state_indices_tensor[:num_decodes].to(
                dtype=torch.long
            )
            valid = slot_ids >= 0
            safe_ids = slot_ids.clamp_min(0)
            # Padded lanes (if any) read slot 0; their outputs are discarded
            # and their stores are masked below.
            attn_shift = self.kv_cache[0].index_select(0, safe_ids).to(
                hidden_states.dtype
            )
            recurrent = self.kv_cache[1].index_select(0, safe_ids)
            ffn_shift = self.kv_cache[2].index_select(0, safe_ids).to(
                hidden_states.dtype
            )
            # LinearAttentionMetadataBuilder classifies every query with
            # query_len <= 1 as "decode", including a brand-new one-token
            # prompt.  Such a request has no initial state (seq_len == 1);
            # its slot may contain a previous request's state, so it must be
            # zeroed instead of consumed.  This mirrors the
            # context_len = seq_len - query_len rule used for prefill.
            decode_seq_lens = attn_metadata.seq_lens[:num_decodes]
            has_initial_state = decode_seq_lens > 1
            if not bool(has_initial_state.all()):
                attn_shift = torch.where(
                    has_initial_state[:, None],
                    attn_shift,
                    torch.zeros_like(attn_shift),
                )
                ffn_shift = torch.where(
                    has_initial_state[:, None],
                    ffn_shift,
                    torch.zeros_like(ffn_shift),
                )
                recurrent = torch.where(
                    has_initial_state[:, None, None, None],
                    recurrent,
                    torch.zeros_like(recurrent),
                )
            dec_hidden = hidden_states[:num_decode_tokens]
            dec_vf = None if v_first is None else v_first[:num_decode_tokens]
            (
                dec_out,
                dec_vf_out,
                new_attn_shift,
                new_recurrent,
                new_ffn_shift,
            ) = self._forward_decode_batch(
                dec_hidden,
                dec_vf,
                attn_shift,
                recurrent,
                ffn_shift,
            )
            output[:num_decode_tokens] = dec_out
            if dec_vf_out is not None:
                v_first_out[:num_decode_tokens] = dec_vf_out
            if bool(valid.all()):
                store_ids = slot_ids
            else:
                store_ids = slot_ids[valid]
            if store_ids.numel() > 0:
                self.kv_cache[0].index_copy_(
                    0,
                    store_ids,
                    new_attn_shift[valid].to(self.kv_cache[0].dtype)
                    if not bool(valid.all())
                    else new_attn_shift.to(self.kv_cache[0].dtype),
                )
                self.kv_cache[1].index_copy_(
                    0,
                    store_ids,
                    new_recurrent[valid].to(self.kv_cache[1].dtype)
                    if not bool(valid.all())
                    else new_recurrent.to(self.kv_cache[1].dtype),
                )
                self.kv_cache[2].index_copy_(
                    0,
                    store_ids,
                    new_ffn_shift[valid].to(self.kv_cache[2].dtype)
                    if not bool(valid.all())
                    else new_ffn_shift.to(self.kv_cache[2].dtype),
                )

        # Prefill requests are processed one sequence at a time.  Recurrent
        # scanning is sequential by nature; packed batches are supported for
        # scheduling efficiency even though this implementation does not fuse
        # the scan across sequences yet.
        if num_prefills > 0:
            query_start_loc = attn_metadata.query_start_loc
            seq_lens = attn_metadata.seq_lens
            prefill_req_offset = num_decodes
            for prefill_idx in range(num_prefills):
                batch_idx = prefill_req_offset + prefill_idx
                start = int(query_start_loc[batch_idx].item())
                end = int(query_start_loc[batch_idx + 1].item())
                seq_len = int(seq_lens[batch_idx].item())
                query_len = end - start
                context_len = seq_len - query_len
                slot_id = int(attn_metadata.state_indices_tensor[batch_idx].item())

                if context_len > 0:
                    attn_shift = self.kv_cache[0][slot_id]
                    recurrent = self.kv_cache[1][slot_id]
                    ffn_shift = self.kv_cache[2][slot_id]
                else:
                    attn_shift = None
                    recurrent = None
                    ffn_shift = None

                seq_hidden = hidden_states[start:end]
                seq_vf = None if v_first is None else v_first[start:end]
                (
                    seq_out,
                    seq_vf_out,
                    final_attn_shift,
                    final_recurrent,
                    final_ffn_shift,
                ) = self._forward_prefill_sequence(
                    seq_hidden,
                    seq_vf,
                    attn_shift,
                    recurrent,
                    ffn_shift,
                )
                output[start:end] = seq_out
                if seq_vf_out is not None:
                    v_first_out[start:end] = seq_vf_out
                self.kv_cache[0][slot_id].copy_(
                    final_attn_shift.to(self.kv_cache[0].dtype)
                )
                self.kv_cache[1][slot_id].copy_(
                    final_recurrent.to(self.kv_cache[1].dtype)
                )
                self.kv_cache[2][slot_id].copy_(
                    final_ffn_shift.to(self.kv_cache[2].dtype)
                )

        return output, v_first_out


class RWKV7Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config

        if getattr(config, "attn", None) is not None:
            raise NotImplementedError(
                "Hybrid RWKV7 checkpoints with transformer attention are not "
                "supported by this plugin implementation."
            )
        if len(set(config.value_dim)) != 1:
            raise NotImplementedError(
                "RWKV7 with per-layer value_dim variation is not supported."
            )

        self.local_value_dim = config.value_dim[0] // get_tp_world_size()
        self.vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: RWKV7Block(
                config=config,
                layer_idx=int(prefix.split(".")[-1]),
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = nn.LayerNorm(
            config.hidden_size,
            eps=config.norm_eps,
            elementwise_affine=True,
            bias=config.norm_bias,
        )
        self.model_config = model_config

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        del positions, intermediate_tensors
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is not None:
            assert isinstance(attn_metadata, dict)

        hidden_states = (
            inputs_embeds
            if inputs_embeds is not None
            else self.embed_tokens(input_ids)
        )
        v_first = None
        for layer in self.layers:
            layer_metadata = (
                None if attn_metadata is None else attn_metadata.get(layer.prefix)
            )
            assert layer_metadata is None or isinstance(
                layer_metadata, LinearAttentionMetadata
            )
            hidden_states, v_first = layer(
                hidden_states,
                v_first,
                layer_metadata,
            )
        return self.norm(hidden_states)


class RWKV7ForCausalLM(nn.Module, HasInnerState, IsAttentionFree):
    """Inference-only RWKV7 conditional language model."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError("RWKV7 does not support pipeline parallelism.")
        if vllm_config.parallel_config.tensor_parallel_size > 1:
            _validate_tensor_parallel_config(config)
        if vllm_config.speculative_config is not None:
            raise NotImplementedError("RWKV7 does not support speculative decoding.")
        if vllm_config.lora_config is not None:
            raise NotImplementedError("RWKV7 does not support LoRA adapters.")
        cache_config = vllm_config.cache_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "RWKV7 does not support --mamba-cache-mode=all on vLLM "
                "0.27.1; use --mamba-cache-mode=align (prefix caching) or "
                "--mamba-cache-mode=none."
            )

        self.model = RWKV7Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        return (
            RWKV7_STATE_DTYPE,
            RWKV7_STATE_DTYPE,
            RWKV7_STATE_DTYPE,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...], ...]:
        config = vllm_config.model_config.hf_config
        if len(set(config.value_dim)) != 1:
            raise NotImplementedError(
                "RWKV7 with per-layer value_dim variation is not supported."
            )
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        return (
            (config.hidden_size,),
            (
                config.num_heads // tp_size,
                config.head_dim,
                config.value_dim[0] // config.num_heads,
            ),
            (config.hidden_size,),
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, ...]:
        (temporal,) = MambaStateCopyFuncCalculator.linear_attention_state_copy_func()
        return (temporal, temporal, temporal)

    @staticmethod
    def get_model_state_cls():
        # The V2 runner's MambaHybridModelState owns block-boundary state
        # migration for mamba_cache_mode="align".  It only needs Mamba groups,
        # so it works for this pure-Mamba model as well.
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
            MambaHybridModelState,
        )

        return MambaHybridModelState

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)


def register_model() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "RWKV7ForCausalLM",
        "vllm_iluvatar.models.rwkv7.model:RWKV7ForCausalLM",
    )


__all__ = [
    "RWKV7Attention",
    "RWKV7Block",
    "RWKV7Config",
    "RWKV7FeedForward",
    "RWKV7ForCausalLM",
    "RWKV7GroupNorm",
    "RWKV7LoRA",
    "RWKV7Model",
    "register_model",
]
