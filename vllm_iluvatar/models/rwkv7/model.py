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

import os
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
from vllm.logger import init_logger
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
from vllm_iluvatar.models.rwkv7.triton_ops import (
    HAS_TRITON,
    rwkv7_decode_add_ln_exact,
    rwkv7_decode_add_ln_shift_mix_k,
    rwkv7_decode_add_ln_shift_mix6,
    rwkv7_decode_fused_available,
    rwkv7_decode_ln_shift_mix6,
    rwkv7_decode_residual_fusion_ready,
    rwkv7_decode_shift_mix6,
    rwkv7_decode_t1_epilogue_cache,
    rwkv7_decode_shift_mix_k,
    rwkv7_epilogue,
    rwkv7_kk_pre,
    rwkv7_lora_a4,
    rwkv7_lora_a_packed_gather_act,
    rwkv7_lora_act_wg,
    rwkv7_lora_decode,
    rwkv7_lora_epilogue_wav,
    rwkv7_mix6,
    rwkv7_prefill_shift_mix6,
    rwkv7_prefill_shift_mix_k,
    rwkv7_prefill_shift_store,
    rwkv7_recurrent_prefill,
    rwkv7_recurrent_t1,
    rwkv7_recurrent_t1_cache,
    rwkv7_sqrelu,
    rwkv7_v_sigmoid_lerp,
)

LOG_DECAY_SCALE = -0.6065306597126334
RWKV7_STATE_DTYPE = torch.float32
logger = init_logger(__name__)


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _tensor_version(tensor: torch.Tensor):
    """Return ``tensor._version`` if it exists (inference tensors do not)."""
    try:
        return tensor._version
    except RuntimeError:
        return None


def _shift_state_dtype(model_dtype: torch.dtype | None) -> torch.dtype:
    """Shift states are previous activations: store them in model dtype."""
    if model_dtype in (torch.bfloat16, torch.float16):
        return model_dtype
    return RWKV7_STATE_DTYPE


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


def token_shift_with_cache_varlen(
    hidden_states: torch.Tensor,
    cached_states: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> torch.Tensor:
    """Token shift for packed sequences without host synchronization.

    ``cached_states`` has shape ``[num_seqs, hidden]`` (already zeroed for
    requests without an initial state).  ``query_start_loc`` holds global token
    offsets (length num_seqs + 1).  Every sequence's first token uses its cached
    state; all other tokens use the preceding token within the same slice.
    """
    delta = torch.empty_like(hidden_states)
    if hidden_states.shape[0] == 0:
        return delta
    if hidden_states.shape[0] > 1:
        delta[1:] = hidden_states[:-1] - hidden_states[1:]
    first = query_start_loc[:-1].to(dtype=torch.long)
    cached = cached_states.to(hidden_states.dtype)
    delta.index_copy_(
        0,
        first,
        cached - hidden_states.index_select(0, first),
    )
    return delta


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
        self._is_sqrelu = config.hidden_act == "sqrelu"
        self.x_k = nn.Parameter(torch.zeros(self.hidden_size))
        self._fast_mm = (
            get_tp_world_size() == 1
            and quant_config is None
            and _env_flag("RWKV7_USE_TORCH_PREFILL_GEMM", True)
        )
        try:
            self._fast_mm_min_rows = int(
                os.environ.get("RWKV7_TORCH_PREFILL_GEMM_MIN_TOKENS", "1024")
            )
        except ValueError:
            self._fast_mm_min_rows = 1024
        try:
            self._fast_mm_key_min_rows = int(
                os.environ.get(
                    "RWKV7_TORCH_PREFILL_GEMM_FFN_KEY_MIN_TOKENS", "256"
                )
            )
        except ValueError:
            self._fast_mm_key_min_rows = 256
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
        hidden = _dispatch_linear(
            self.key, mixed, self._fast_mm, self._fast_mm_key_min_rows
        )
        if self._is_sqrelu:
            fused = rwkv7_sqrelu(hidden)
            hidden = fused if fused is not None else self.act_fn(hidden)
        else:
            hidden = self.act_fn(hidden)
        hidden = _dispatch_linear(
            self.value, hidden, self._fast_mm, self._fast_mm_min_rows
        )
        return hidden

    def forward_prefill(
        self, hidden_states: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        mixed = hidden_states + delta * self.x_k
        return self._apply_ffn(mixed)

    def forward_prefill_mixed(self, mixed: torch.Tensor) -> torch.Tensor:
        return self._apply_ffn(mixed)

    def forward_decode(
        self, hidden_states: torch.Tensor, cached_state: torch.Tensor
    ) -> torch.Tensor:
        delta = cached_state.to(hidden_states.dtype) - hidden_states
        mixed = hidden_states + delta * self.x_k
        return self._apply_ffn(mixed)

    def forward_decode_cache_fused(
        self,
        hidden_states: torch.Tensor,
        shift_cache: torch.Tensor,
        slot_ids: torch.Tensor,
        has_initial: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Decode FFN with fused shift + addcmul + shift-cache update."""
        mixed = rwkv7_decode_shift_mix_k(
            shift_cache, slot_ids, hidden_states, self.x_k,
            has_initial=has_initial,
        )
        if mixed is None:
            return None
        return self._apply_ffn(mixed)



def _dispatch_linear(
    layer: nn.Module,
    x: torch.Tensor,
    use_fast_mm: bool,
    min_rows: int,
) -> torch.Tensor:
    """Use torch.matmul for large, bias-free bf16/fp16 prefill GEMMs.

    vLLM's unquantized linear wrapper dispatches to ixf_ops.linear, which is
    ~3-8% slower than torch.matmul for the large T shapes of 13B prefill
    (T>=1024; ixf is faster for small T and decode).  ``min_rows`` is per
    call site: the FFN key projection has a separate, much larger loss window
    at T=256..416 where ixf is 1.4-1.9x slower than torch.matmul, while the
    attention projections and FFN value stay on ixf below 1024.  The path is
    only enabled for TP=1 and unquantized weights; otherwise it falls back to
    the regular vLLM linear layer.
    """
    if (
        use_fast_mm
        and x.ndim == 2
        and x.shape[0] >= min_rows
        and x.is_contiguous()
    ):
        weight = getattr(layer, "weight", None)
        if (
            weight is not None
            and getattr(layer, "bias", None) is None
            and x.dtype in (torch.bfloat16, torch.float16)
            and weight.dtype == x.dtype
            and weight.is_contiguous()
        ):
            return torch.matmul(x, weight.t())
    out = layer(x)
    return out[0] if isinstance(out, tuple) else out


def _packed_lora_x_cat(
    xw: torch.Tensor,
    xa: torch.Tensor,
    xv: torch.Tensor,
    xg: torch.Tensor,
) -> torch.Tensor:
    """Return ``[xw; xa; xv; xg]`` as a ``[4*B, H]`` matrix.

    The fused decode mix kernels allocate the four LoRA inputs as contiguous
    views of one ``(w, a, v, g)`` buffer; in that case a zero-copy strided
    view is returned.  Other callers fall back to ``torch.cat``.
    """
    bsz, hidden = xw.shape
    if (
        xw.dtype == torch.bfloat16
        and xw.is_cuda
        and xw.is_contiguous()
        and xa.shape == xw.shape
        and xv.shape == xw.shape
        and xg.shape == xw.shape
        and xa.is_contiguous()
        and xv.is_contiguous()
        and xg.is_contiguous()
    ):
        stride = xw.numel() * xw.element_size()
        ptr = xw.data_ptr()
        asptr = xw.untyped_storage().data_ptr()
        if (
            xa.data_ptr() == ptr + stride
            and xv.data_ptr() == ptr + 2 * stride
            and xg.data_ptr() == ptr + 3 * stride
            and xa.untyped_storage().data_ptr() == asptr
            and xv.untyped_storage().data_ptr() == asptr
            and xg.untyped_storage().data_ptr() == asptr
        ):
            try:
                return torch.as_strided(
                    xw,
                    (4 * bsz, hidden),
                    (hidden, 1),
                    xw.storage_offset(),
                )
            except RuntimeError:
                pass
    return torch.cat((xw, xa, xv, xg), dim=0)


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
        self._fast_mm = (
            self.tp_size == 1
            and quant_config is None
            and _env_flag("RWKV7_USE_TORCH_PREFILL_GEMM", True)
        )
        try:
            self._fast_mm_min_rows = int(
                os.environ.get("RWKV7_TORCH_PREFILL_GEMM_MIN_TOKENS", "1024")
            )
        except ValueError:
            self._fast_mm_min_rows = 1024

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
        fused = rwkv7_mix6(
            hidden_states, delta, x_r, x_w, x_k, x_v, x_a, x_g
        )
        if fused is not None:
            return fused
        return (
            hidden_states + delta * x_r,
            hidden_states + delta * x_w,
            hidden_states + delta * x_k,
            hidden_states + delta * x_v,
            hidden_states + delta * x_a,
            hidden_states + delta * x_g,
        )

    def _fused_lora_a_weights(self):
        """Cached LoRA weights for the fused decode kernels.

        Returns ``(w_a, w_b, w_bias, a_a, a_b, a_bias, v_a, v_b, v_bias,
        g_a, g_b)`` or None when the fused path is unavailable.  Only
        decode-sized bf16 batches on TP=1 with the regular XiaoKe shapes take
        this path; everything else (prefill, other dtypes, TP>1, layer 0
        without v_lora) uses the vendor projections unchanged.
        """
        cached = getattr(self, "_fused_lora_a", None)
        if cached is None:
            cached = False
            if (
                _env_flag("RWKV7_USE_FUSED_LORA", True)
                and self.tp_size == 1
                and self.layer_idx != 0
                and hasattr(self, "v_lora")
                and self.hidden_size % 256 == 0
                and self.hidden_size <= 8192
            ):
                try:
                    a_weights = (
                        self.w_lora.lora[0].weight,
                        self.a_lora.lora[0].weight,
                        self.v_lora.lora[0].weight,
                        self.g_lora.lora[0].weight,
                    )
                    b_weights = (
                        self.w_lora.lora[2].weight,
                        self.a_lora.lora[2].weight,
                        self.v_lora.lora[2].weight,
                        self.g_lora.lora[2].weight,
                    )
                    biases = (
                        self.w_lora.lora[2].bias,
                        self.a_lora.lora[2].bias,
                        self.v_lora.lora[2].bias,
                    )
                    if (
                        all(
                            w.dtype == torch.bfloat16
                            and w.ndim == 2
                            and w.shape[1] == self.hidden_size
                            and w.is_contiguous()
                            for w in a_weights
                        )
                        and all(
                            w.dtype == torch.bfloat16
                            and w.ndim == 2
                            and w.shape[0] == self.value_dim
                            and w.is_contiguous()
                            for w in b_weights
                        )
                        and all(
                            b is not None
                            and b.dtype == torch.bfloat16
                            and b.shape == (self.value_dim,)
                            and b.is_contiguous()
                            for b in biases
                        )
                    ):
                        cached = (
                            a_weights[0], b_weights[0], biases[0],
                            a_weights[1], b_weights[1], biases[1],
                            a_weights[2], b_weights[2], biases[2],
                            a_weights[3], b_weights[3],
                        )
                except AttributeError:
                    cached = False
            self._fused_lora_a = cached
        return cached if cached else None

    def _packed_lora_a_weights(self):
        """Cached packed LoRA-A weight for the B > 4 single-GEMM path.

        Returns ``(W_cat, W_cat.t(), ranks)`` or None.  ``W_cat`` concatenates
        the four first-stage LoRA weights along the output dimension in
        ``(w, a, v, g)`` order; the matching inputs are stacked row-wise as
        ``[xw; xa; xv; xg]`` so one GEMM produces all four rank projections.
        Opt-in via ``RWKV7_USE_PACKED_LORA_A_LARGE_BATCH=1`` (default off:
        the packed GEMM changes the accumulation order vs four separate
        vendor GEMMs and can flip near-tie greedy tokens at B>4).  The weight
        copy is made once per layer (896x4096 bf16 = 7.3 MiB for the 13B
        shapes, ~440 MiB for layers 1..60) and is keyed on the weight
        pointers/versions.  It is never built during CUDA graph capture; the
        caller falls back for that step and the pre-capture warmup populates
        the cache.
        """
        if not _env_flag("RWKV7_USE_PACKED_LORA_A_LARGE_BATCH", False):
            return None
        if (
            self.tp_size != 1
            or self.layer_idx == 0
            or not hasattr(self, "v_lora")
            or self.hidden_size <= 0
        ):
            return None
        try:
            layers = (
                self.w_lora.lora[0],
                self.a_lora.lora[0],
                self.v_lora.lora[0],
                self.g_lora.lora[0],
            )
            if any(layer.bias is not None for layer in layers):
                return None
            weights = tuple(layer.weight for layer in layers)
            if not all(
                w.dtype == torch.bfloat16
                and w.ndim == 2
                and w.shape[0] > 0
                and w.shape[1] == self.hidden_size
                and w.is_contiguous()
                and w.is_cuda
                for w in weights
            ):
                return None
            key = tuple(
                (w.data_ptr(), _tensor_version(w)) for w in weights
            )
            cached = getattr(self, "_packed_lora_a", None)
            if cached is not None and cached[0] == key:
                return cached[1]
            capturing = False
            try:
                capturing = torch.cuda.is_current_stream_capturing()
            except (AttributeError, RuntimeError):
                capturing = False
            if capturing:
                return None
            packed = torch.cat(weights, dim=0).contiguous()
            ranks = tuple(int(w.shape[0]) for w in weights)
            entry = (packed, packed.t(), ranks)
            self._packed_lora_a = (key, entry)
            return entry
        except AttributeError:
            return None

    def _project_decode_lora_large_batch(
        self,
        xw: torch.Tensor,
        xa: torch.Tensor,
        xv: torch.Tensor,
        xg: torch.Tensor,
        v_proj: torch.Tensor,
        v_first: torch.Tensor,
    ):
        """LoRA chain with fused activation/epilogue for decode B > 4.

        When ``RWKV7_USE_PACKED_LORA_A_LARGE_BATCH=1`` (opt-in, default off),
        the four first-stage projections are batched into one
        ``X_cat @ W_cat.T`` GEMM over packed LoRA-A weights (``xw/xa/xv/xg``
        stacked on rows, discarding the off-diagonal blocks), then a single
        gather kernel extracts the four rank outputs and applies the w
        tanh / g sigmoid activations.  The fused decode mix kernels already
        lay the four inputs out contiguously as ``(w, a, v, g)``, so the stack
        is usually a zero-copy view.  The second-stage vendor GEMMs and the
        folded epilogue are unchanged.  With the default (env unset/0) the
        four per-branch vendor first-stage GEMMs plus ``rwkv7_lora_act_wg``
        run, preserving the previous bitwise path.  The fused epilogue remains
        bitwise identical to eager; the packed first-stage GEMM may differ
        from four separate vendor GEMMs by an occasional 1-ulp accumulation
        order difference and can flip near-tie greedy tokens at B>4.
        """
        wh = ah = vh = gh = None
        packed = self._packed_lora_a_weights()
        if (
            packed is not None
            and xw.dtype == torch.bfloat16
            and xw.ndim == 2
            and 0 < xw.shape[0] <= 16
            and xw.is_contiguous()
            and xw.is_cuda
            and all(
                t.dtype == torch.bfloat16
                and t.shape == xw.shape
                and t.is_contiguous()
                and t.is_cuda
                for t in (xa, xv, xg)
            )
        ):
            _, w_cat_t, ranks = packed
            x_cat = _packed_lora_x_cat(xw, xa, xv, xg)
            y = torch.matmul(x_cat, w_cat_t)
            gathered = rwkv7_lora_a_packed_gather_act(y, ranks)
            if gathered is not None:
                wh, ah, vh, gh = gathered
        if wh is None:
            wh, bias = self.w_lora.lora[0](xw)
            if bias is not None:
                wh = wh + bias
            ah, bias = self.a_lora.lora[0](xa)
            if bias is not None:
                ah = ah + bias
            vh, bias = self.v_lora.lora[0](xv)
            if bias is not None:
                vh = vh + bias
            gh, bias = self.g_lora.lora[0](xg)
            if bias is not None:
                gh = gh + bias
            act = rwkv7_lora_act_wg(wh, gh)
            if act is None:
                return None
            wh, gh = act
        w_out, bias = self.w_lora.lora[2](wh)
        if bias is not None:
            w_out = w_out + bias
        a_out, bias = self.a_lora.lora[2](ah)
        if bias is not None:
            a_out = a_out + bias
        v_out, bias = self.v_lora.lora[2](vh)
        if bias is not None:
            v_out = v_out + bias
        g, bias = self.g_lora.lora[2](gh)
        if bias is not None:
            g = g + bias
        epilogue = rwkv7_lora_epilogue_wav(w_out, a_out, v_out, v_proj, v_first)
        if epilogue is None:
            return None
        w, a, v = epilogue
        return w, a, v, g

    def _project_decode(
        self,
        xr: torch.Tensor,
        xw: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        xa: torch.Tensor,
        xg: torch.Tensor,
        v_first: torch.Tensor | None,
        *,
        with_kk: bool = True,
    ):
        """Decode projection with the fused LoRA A4 + folded-epilogue path."""
        r, _ = self.r_proj(xr)
        k, _ = self.k_proj(xk)
        v, _ = self.v_proj(xv)
        raw_w = False
        raw_a = False
        fused_done = False
        weights = self._fused_lora_a_weights()
        lora_max_batch = _env_int("RWKV7_FUSED_LORA_MAX_BATCH", 4)
        if (
            weights is not None
            and v_first is not None
            and xw.dtype == torch.bfloat16
            and xw.ndim == 2
            and 0 < xw.shape[0] <= lora_max_batch
        ):
            if xw.shape[0] == 1 and _env_flag("RWKV7_USE_FUSED_LORA_B4", True):
                full = rwkv7_lora_decode(
                    xw, xa, xv, xg,
                    weights[0], weights[1], weights[2],
                    weights[3], weights[4], weights[5],
                    weights[6], weights[7], weights[8],
                    weights[9], weights[10],
                    v, v_first,
                )
                if full is not None:
                    w, a, v, g = full
                    fused_done = True
            if not fused_done:
                phi = rwkv7_lora_a4(
                    xw, xa, xv, xg,
                    weights[0], weights[3], weights[6], weights[9],
                )
                if phi is not None:
                    wh, ah, vh, gh = phi
                    w_out, _ = self.w_lora.lora[2](wh)
                    a_out, _ = self.a_lora.lora[2](ah)
                    v_out, _ = self.v_lora.lora[2](vh)
                    g, _ = self.g_lora.lora[2](gh)
                    v_lerp = rwkv7_v_sigmoid_lerp(v_out, v, v_first)
                    if v_lerp is not None:
                        v = v_lerp
                        w = w_out
                        a = a_out
                        raw_w = True
                        raw_a = True
                    else:
                        v = torch.lerp(v, v_first, v_out.sigmoid())
                        w = LOG_DECAY_SCALE * w_out.sigmoid()
                        a = a_out.sigmoid()
                    fused_done = True
        elif (
            weights is not None
            and v_first is not None
            and xw.dtype == torch.bfloat16
            and xw.ndim == 2
            and xw.shape[0] > lora_max_batch
            and _env_flag("RWKV7_USE_FUSED_LORA_LARGE_BATCH", True)
        ):
            large = self._project_decode_lora_large_batch(
                xw, xa, xv, xg, v, v_first
            )
            if large is not None:
                w, a, v, g = large
                fused_done = True
        if fused_done:
            v_first_out = v_first
        else:
            w = LOG_DECAY_SCALE * self.w_lora(xw).sigmoid()
            if self.layer_idx == 0:
                v_first_out = v
            else:
                v = torch.lerp(v, v_first, self.v_lora(xv).sigmoid())
                v_first_out = v_first
            a = self.a_lora(xa).sigmoid()
            g = self.g_lora(xg)

        r = r.view(-1, self.local_num_heads, self.head_dim)
        w = w.view(-1, self.local_num_heads, self.head_dim)
        k = k.view(-1, self.local_num_heads, self.head_dim)
        a = a.view(-1, self.local_num_heads, self.head_dim)
        v = v.view(-1, self.local_num_heads, self.head_v_dim)

        k_k = self.k_k[self.key_start : self.key_end].view(
            self.local_num_heads, self.head_dim
        )
        k_a = self.k_a[self.key_start : self.key_end].view(
            self.local_num_heads, self.head_dim
        )
        if not with_kk:
            return (
                r, w, k, v, None, a, g, v_first_out, raw_w, raw_a,
            )
        fused = rwkv7_kk_pre(k, k_k, a, k_a, sigmoid_a=raw_a)
        if fused is not None:
            k, kk = fused
        else:
            if raw_a:
                a = a.sigmoid()
                raw_a = False
            k_f = k.float()
            kk = F.normalize(k_f * k_k.float(), dim=-1, p=2.0)
            k = k_f * (1 + (a.float() - 1) * k_a.float())
        return (
            r, w, k, v, kk, a, g, v_first_out, raw_w, raw_a,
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
        return self._project_mixed(xr, xw, xk, xv, xa, xg, v_first)

    def _project_mixed(
        self,
        xr: torch.Tensor,
        xw: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        xa: torch.Tensor,
        xg: torch.Tensor,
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
        r = _dispatch_linear(
            self.r_proj, xr, self._fast_mm, self._fast_mm_min_rows
        )
        w = LOG_DECAY_SCALE * self.w_lora(xw).sigmoid()
        k = _dispatch_linear(
            self.k_proj, xk, self._fast_mm, self._fast_mm_min_rows
        )
        v = _dispatch_linear(
            self.v_proj, xv, self._fast_mm, self._fast_mm_min_rows
        )
        if self.layer_idx == 0:
            v_first_out = v
        else:
            if v_first is None:
                raise ValueError("RWKV7 layers after layer 0 require v_first.")
            v = torch.lerp(v, v_first, self.v_lora(xv).sigmoid())
            v_first_out = v_first
        a = self.a_lora(xa).sigmoid()
        g = self.g_lora(xg)

        r = r.view(-1, self.local_num_heads, self.head_dim)
        w = w.view(-1, self.local_num_heads, self.head_dim)
        k = k.view(-1, self.local_num_heads, self.head_dim)
        a = a.view(-1, self.local_num_heads, self.head_dim)
        v = v.view(-1, self.local_num_heads, self.head_v_dim)

        k_k = self.k_k[self.key_start : self.key_end].view(
            self.local_num_heads, self.head_dim
        )
        k_a = self.k_a[self.key_start : self.key_end].view(
            self.local_num_heads, self.head_dim
        )
        fused = rwkv7_kk_pre(k, k_k, a, k_a)
        if fused is not None:
            # kk_pre produces FP32 k/kk and casts the bf16/fp16 inputs inside
            # the Triton kernel, avoiding separate cast kernels.
            k, kk = fused
        else:
            k_f = k.float()
            kk = F.normalize(k_f * k_k.float(), dim=-1, p=2.0)
            k = k_f * (1 + (a.float() - 1) * k_a.float())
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

    def _local_epilogue_params(self):
        """Cached FP32 (r_k, g_norm.weight, g_norm.bias) slices for this rank."""
        r_k_src = self.r_k[
            self.tp_rank * self.local_num_heads : (self.tp_rank + 1)
            * self.local_num_heads
        ]
        weight_src = self.g_norm.weight[self.value_start : self.value_end]
        bias_src = self.g_norm.bias[self.value_start : self.value_end]
        key = (
            r_k_src.data_ptr(),
            r_k_src._version,
            weight_src.data_ptr(),
            weight_src._version,
            bias_src.data_ptr(),
            bias_src._version,
        )
        cached = getattr(self, "_epilogue_consts", None)
        if cached is None or cached[0] != key:
            cached = (
                key,
                r_k_src.float().contiguous(),
                weight_src.float().contiguous(),
                bias_src.float().contiguous(),
            )
            self._epilogue_consts = cached
        return cached[1], cached[2], cached[3]

    def _finalize(
        self,
        recurrent_output: torch.Tensor,
        r: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        hidden_dtype: torch.dtype,
    ) -> torch.Tensor:
        r_k, norm_weight, norm_bias = self._local_epilogue_params()
        fused = rwkv7_epilogue(
            recurrent_output,
            r,
            k,
            v,
            r_k,
            norm_weight,
            norm_bias,
            g,
            self.g_norm.eps,
            hidden_dtype,
        )
        if fused is not None:
            output = fused
        else:
            r_f = r.float()
            k_f = k.float()
            v_f = v.float()
            output = recurrent_output.reshape(-1, self.local_value_dim)
            output = F.group_norm(
                output.unsqueeze(-1),
                num_groups=self.g_norm.local_num_heads,
                weight=norm_weight,
                bias=norm_bias,
                eps=self.g_norm.eps,
            ).squeeze(-1)
            correction = (
                (r_f * k_f * r_k.unsqueeze(0)).sum(dim=-1, keepdim=True) * v_f
            ).reshape(-1, self.local_value_dim)
            output = (output + correction) * g.float()
            output = output.to(hidden_dtype)
        output = _dispatch_linear(
            self.o_proj, output, self._fast_mm, self._fast_mm_min_rows
        )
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
        initial_state = None
        if recurrent_state is not None:
            initial_state = recurrent_state.to(torch.float32).unsqueeze(0)
        fused_recurrent = rwkv7_recurrent_prefill(
            r, w, k, v, kk, a, initial_state, None
        )
        if fused_recurrent is not None:
            recurrent_output, final_state_batched = fused_recurrent
            final_state = final_state_batched[0]
        else:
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
                r.float(), w.float(), k.float(), v.float(), kk.float(), a.float(),
                recurrent_state,
            )
        output = self._finalize(
            recurrent_output, r, k, v, g, hidden_states.dtype
        )
        return output, final_state, v_first_out

    def forward_prefill_varlen(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        recurrent_state: torch.Tensor,
        v_first: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Packed prefill: all prefill sequences in one projection + scan."""
        r, w, k, v, kk, a, g, v_first_out = self._project(
            hidden_states, delta, v_first
        )
        fused_recurrent = rwkv7_recurrent_prefill(
            r,
            w,
            k,
            v,
            kk,
            a,
            recurrent_state.to(torch.float32),
            cu_seqlens,
        )
        if fused_recurrent is None:
            raise RuntimeError(
                "RWKV7 packed prefill requested without a usable Triton scan"
            )
        recurrent_output, final_state = fused_recurrent
        output = self._finalize(
            recurrent_output, r, k, v, g, hidden_states.dtype
        )
        return output, final_state, v_first_out

    def forward_prefill_varlen_mixed(
        self,
        mixed,
        recurrent_state: torch.Tensor,
        v_first: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Packed prefill with token-shift/mix produced by a fused kernel."""
        r, w, k, v, kk, a, g, v_first_out = self._project_mixed(
            *mixed, v_first
        )
        fused_recurrent = rwkv7_recurrent_prefill(
            r,
            w,
            k,
            v,
            kk,
            a,
            recurrent_state.to(torch.float32),
            cu_seqlens,
        )
        if fused_recurrent is None:
            raise RuntimeError(
                "RWKV7 packed prefill requested without a usable Triton scan"
            )
        recurrent_output, final_state = fused_recurrent
        output = self._finalize(
            recurrent_output, r, k, v, g, output_dtype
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
        mixed = self._mix_inputs(hidden_states, delta)
        (
            r, w, k, v, kk, a, g, v_first_out, raw_w, raw_a,
        ) = self._project_decode(*mixed, v_first)
        state_fp32 = recurrent_state.to(torch.float32)
        fused_recurrent = rwkv7_recurrent_t1(
            state_fp32, w, kk, a, k, v, r,
            sigmoid_w=raw_w, sigmoid_a=raw_a,
        )
        if fused_recurrent is not None:
            final_state, recurrent_output = fused_recurrent
        else:
            if raw_w:
                w = LOG_DECAY_SCALE * w.sigmoid()
            if raw_a:
                a = a.sigmoid()
            recurrent_output, final_state = self._recurrent_step(
                r.float(), w.float(), k.float(), v.float(), kk.float(), a.float(),
                state_fp32,
            )
        output = self._finalize(
            recurrent_output, r, k, v, g, hidden_states.dtype
        )
        return output, final_state, v_first_out

    def forward_decode_cache_fused(
        self,
        hidden_states: torch.Tensor,
        shift_cache: torch.Tensor,
        slot_ids: torch.Tensor,
        recurrent_cache: torch.Tensor,
        v_first: torch.Tensor | None,
        has_initial: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Decode attention with fused shift+mix6+shift-cache update."""
        mixed = rwkv7_decode_shift_mix6(
            shift_cache,
            slot_ids,
            hidden_states,
            self.x_r.squeeze(0).squeeze(0),
            self.x_w.squeeze(0).squeeze(0),
            self.x_k.squeeze(0).squeeze(0),
            self.x_v.squeeze(0).squeeze(0),
            self.x_a.squeeze(0).squeeze(0),
            self.x_g.squeeze(0).squeeze(0),
            has_initial=has_initial,
        )
        if mixed is None:
            return None
        return self.forward_decode_cache_fused_mixed(
            mixed, slot_ids, recurrent_cache, v_first, has_initial=has_initial
        )

    def forward_decode_cache_fused_mixed(
        self,
        mixed,
        slot_ids: torch.Tensor,
        recurrent_cache: torch.Tensor,
        v_first: torch.Tensor | None,
        has_initial: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Decode attention with shift/mix already produced by a fused kernel."""
        if (
            _env_flag("RWKV7_USE_FUSED_STATE", True)
            and slot_ids.numel() <= _env_int("RWKV7_FUSED_STATE_MAX_BATCH", 4)
        ):
            (
                r, w, k_raw, v, _kk, a, g, v_first_out, raw_w, raw_a,
            ) = self._project_decode(*mixed, v_first, with_kk=False)
            k_k = self.k_k[self.key_start : self.key_end].view(
                self.local_num_heads, self.head_dim
            )
            k_a = self.k_a[self.key_start : self.key_end].view(
                self.local_num_heads, self.head_dim
            )
            r_k, norm_weight, norm_bias = self._local_epilogue_params()
            out = rwkv7_decode_t1_epilogue_cache(
                recurrent_cache,
                slot_ids,
                w,
                k_raw,
                a,
                k_k,
                k_a,
                v,
                r,
                g,
                r_k,
                norm_weight,
                norm_bias,
                self.g_norm.eps,
                has_initial=has_initial,
                sigmoid_w=raw_w,
                sigmoid_a=raw_a,
            )
            if out is not None:
                output, _ = self.o_proj(out)
                return output, v_first_out
            # Fallback: run kk_pre and the separate state/epilogue kernels
            # from the already computed raw projection outputs.
            fused = rwkv7_kk_pre(k_raw, k_k, a, k_a, sigmoid_a=raw_a)
            if fused is not None:
                k, kk = fused
            else:
                if raw_a:
                    a = a.sigmoid()
                    raw_a = False
                k_f = k_raw.float()
                kk = F.normalize(k_f * k_k.float(), dim=-1, p=2.0)
                k = k_f * (1 + (a.float() - 1) * k_a.float())
            recurrent_output = rwkv7_recurrent_t1_cache(
                recurrent_cache, slot_ids, w, kk, a, k, v, r,
                has_initial=has_initial,
                sigmoid_w=raw_w, sigmoid_a=raw_a,
            )
            if recurrent_output is None:
                return None
            output = self._finalize(
                recurrent_output, r, k, v, g, mixed[0].dtype
            )
            return output, v_first_out
        (
            r, w, k, v, kk, a, g, v_first_out, raw_w, raw_a,
        ) = self._project_decode(*mixed, v_first)
        recurrent_output = rwkv7_recurrent_t1_cache(
            recurrent_cache, slot_ids, w, kk, a, k, v, r,
            has_initial=has_initial,
            sigmoid_w=raw_w, sigmoid_a=raw_a,
        )
        if recurrent_output is None:
            return None
        output = self._finalize(
            recurrent_output, r, k, v, g, mixed[0].dtype
        )
        return output, v_first_out

    def forward_decode_cache(
        self,
        hidden_states: torch.Tensor,
        cached_shift_state: torch.Tensor,
        recurrent_cache: torch.Tensor,
        slot_ids: torch.Tensor,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode attention using direct in-place recurrent cache IO."""
        delta = cached_shift_state.to(hidden_states.dtype) - hidden_states
        mixed = self._mix_inputs(hidden_states, delta)
        (
            r, w, k, v, kk, a, g, v_first_out, raw_w, raw_a,
        ) = self._project_decode(*mixed, v_first)
        recurrent_output = rwkv7_recurrent_t1_cache(
            recurrent_cache, slot_ids, w, kk, a, k, v, r,
            sigmoid_w=raw_w, sigmoid_a=raw_a,
        )
        if recurrent_output is None:
            raise RuntimeError(
                "RWKV7 direct-cache T1 kernel unavailable for decode graph"
            )
        output = self._finalize(
            recurrent_output, r, k, v, g, hidden_states.dtype
        )
        return output, v_first_out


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
        # Token-shift states hold previous activations and are therefore
        # losslessly stored in model dtype (bf16/fp16).  The recurrent matrix
        # state must always stay FP32.
        model_dtype = (
            getattr(self.model_config, "dtype", None)
            if self.model_config is not None
            else None
        )
        shift_dtype = _shift_state_dtype(model_dtype)
        return (shift_dtype, RWKV7_STATE_DTYPE, shift_dtype)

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

    def _forward_prefill_varlen_batch(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attn_metadata: LinearAttentionMetadata,
        num_decode_tokens: int,
        num_decodes: int,
        num_prefills: int,
        output: torch.Tensor,
        v_first_out: torch.Tensor | None,
        fixed_meta: tuple | None = None,
    ) -> None:
        """Process all prefill requests in one batch per layer.

        Request boundaries, initial states, and final state rows are device
        tensors.  On the fused path the token-shift/mix kernels also read the
        initial shift rows and write the final shift rows in place.
        """
        if fixed_meta is not None:
            cu, has_initial, has_initial_i8, slots, seq_ids = fixed_meta
        else:
            query_start_loc = attn_metadata.query_start_loc
            seq_lens = attn_metadata.seq_lens
            state_indices = attn_metadata.state_indices_tensor
            req_end = num_decodes + num_prefills
            meta_key = (
                id(query_start_loc),
                _tensor_version(query_start_loc),
                id(seq_lens),
                _tensor_version(seq_lens),
                id(state_indices),
                _tensor_version(state_indices),
                num_decodes,
                num_prefills,
                num_decode_tokens,
            )
            cached_meta = getattr(attn_metadata, "_rwkv7_prefill_meta", None)
            if cached_meta is None or cached_meta[0] != meta_key:
                cu = (
                    query_start_loc[num_decodes : req_end + 1] - num_decode_tokens
                ).to(torch.int32)
                prefill_seq_lens = seq_lens[num_decodes:req_end]
                query_lens = cu[1:] - cu[:-1]
                has_initial = prefill_seq_lens > query_lens
                has_initial_i8 = has_initial.to(torch.int8)
                slots = state_indices[num_decodes:req_end].to(torch.long)
                total_prefill_tokens = int(attn_metadata.num_prefill_tokens)
                seq_ids = (
                    torch.searchsorted(
                        cu,
                        torch.arange(
                            total_prefill_tokens,
                            device=cu.device,
                            dtype=cu.dtype,
                        ),
                        right=True,
                    ).to(torch.int32)
                    - 1
                )
                entry = (
                    meta_key,
                    cu,
                    has_initial,
                    has_initial_i8,
                    slots,
                    seq_ids,
                )
                try:
                    attn_metadata._rwkv7_prefill_meta = entry
                except Exception:
                    pass
                cached_meta = entry
            _, cu, has_initial, has_initial_i8, slots, seq_ids = cached_meta

        recurrent = self.kv_cache[1].index_select(0, slots)
        recurrent = torch.where(
            has_initial[:, None, None, None],
            recurrent,
            torch.zeros_like(recurrent),
        )

        start = num_decode_tokens
        seq_hidden = hidden_states[start:]
        seq_vf = None if v_first is None else v_first[start:]

        residual = seq_hidden
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)
        attn_input = self.attn_norm(residual)
        attn_mixed = rwkv7_prefill_shift_mix6(
            self.kv_cache[0],
            slots,
            attn_input,
            cu,
            seq_ids,
            has_initial_i8,
            self.attn.x_r.squeeze(0).squeeze(0),
            self.attn.x_w.squeeze(0).squeeze(0),
            self.attn.x_k.squeeze(0).squeeze(0),
            self.attn.x_v.squeeze(0).squeeze(0),
            self.attn.x_a.squeeze(0).squeeze(0),
            self.attn.x_g.squeeze(0).squeeze(0),
        )
        if attn_mixed is not None:
            attn_out, final_rec, seq_vf_out = (
                self.attn.forward_prefill_varlen_mixed(
                    attn_mixed,
                    recurrent,
                    seq_vf,
                    cu,
                    attn_input.dtype,
                )
            )
        else:
            attn_shift = self.kv_cache[0].index_select(0, slots).to(
                hidden_states.dtype
            )
            attn_shift = torch.where(
                has_initial[:, None],
                attn_shift,
                torch.zeros_like(attn_shift),
            )
            attn_delta = token_shift_with_cache_varlen(
                attn_input, attn_shift, cu
            )
            attn_out, final_rec, seq_vf_out = self.attn.forward_prefill_varlen(
                attn_input, attn_delta, recurrent, seq_vf, cu
            )
        hidden_mid = residual + attn_out
        ffn_input = self.ffn_norm(hidden_mid)
        ffn_mixed = rwkv7_prefill_shift_mix_k(
            self.kv_cache[2],
            slots,
            ffn_input,
            cu,
            seq_ids,
            has_initial_i8,
            self.ffn.x_k,
        )
        if ffn_mixed is not None:
            ffn_out = self.ffn.forward_prefill_mixed(ffn_mixed)
        else:
            ffn_shift = self.kv_cache[2].index_select(0, slots).to(
                hidden_states.dtype
            )
            ffn_shift = torch.where(
                has_initial[:, None],
                ffn_shift,
                torch.zeros_like(ffn_shift),
            )
            ffn_delta = token_shift_with_cache_varlen(
                ffn_input, ffn_shift, cu
            )
            ffn_out = self.ffn.forward_prefill(ffn_input, ffn_delta)
        hidden_out = hidden_mid + ffn_out

        attn_stored = rwkv7_prefill_shift_store(
            self.kv_cache[0], slots, attn_input, cu
        )
        ffn_stored = rwkv7_prefill_shift_store(
            self.kv_cache[2], slots, ffn_input, cu
        )
        if not attn_stored or not ffn_stored:
            last = (cu[1:] - 1).to(torch.long)
        if not attn_stored:
            final_attn_shift = attn_input.index_select(0, last)
            self.kv_cache[0].index_copy_(
                0, slots, final_attn_shift.to(self.kv_cache[0].dtype)
            )
        self.kv_cache[1].index_copy_(
            0, slots, final_rec.to(self.kv_cache[1].dtype)
        )
        if not ffn_stored:
            final_ffn_shift = ffn_input.index_select(0, last)
            self.kv_cache[2].index_copy_(
                0, slots, final_ffn_shift.to(self.kv_cache[2].dtype)
            )
        output[start:] = hidden_out
        if seq_vf_out is not None:
            v_first_out[start:] = seq_vf_out

    # -- private prefill CUDA graph support ---------------------------------

    def forward_prefill_graph(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        fixed_meta: tuple,
        num_prefills: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One pure-prefill step for the private prefill CUDA graph.

        ``hidden_states`` holds embedded tokens padded to the graph bucket and
        ``fixed_meta`` are stable device tensors refreshed before each replay.
        """
        output = torch.empty_like(hidden_states)
        if v_first is None:
            v_first_out = torch.empty(
                (hidden_states.shape[0], self.local_value_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        else:
            v_first_out = torch.empty_like(v_first)
        self._forward_prefill_varlen_batch(
            hidden_states,
            v_first,
            None,
            0,
            0,
            num_prefills,
            output,
            v_first_out,
            fixed_meta=fixed_meta,
        )
        return output, v_first_out

    # -- CUDA-graph compatible pure-decode forward --------------------------

    def forward_decode_indices(
        self,
        hidden_states: torch.Tensor | None,
        v_first: torch.Tensor | None,
        slot_ids: torch.Tensor,
        has_initial: torch.Tensor | None = None,
        prev_residual: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_residual: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]
    ):
        """Pure decode step with state slots supplied as a device tensor.

        The recurrent matrix cache is read and updated in place by one Triton
        kernel; attention/FFN token-shift rows use vectorized index ops.  There
        is no Python branch on tensor contents, so the whole step is CUDA-graph
        capturable.

        When ``prev_residual`` is given, it holds the previous layer's
        ``(hidden_mid, ffn_out)`` and the residual add is fused into this
        layer's attention LayerNorm+shift kernel.  With ``return_residual`` the
        FFN residual add is deferred and ``((hidden_mid, ffn_out), v_first)``
        is returned for the next layer (or the model final norm) to consume.
        """
        probe = hidden_states if prev_residual is None else prev_residual[0]
        if (
            HAS_TRITON
            and self.kv_cache[1].shape[-2:] == (64, 64)
            and rwkv7_decode_fused_available(
                self.kv_cache[0], slot_ids, probe, self.kv_cache[1]
            )
            and rwkv7_decode_fused_available(
                self.kv_cache[2], slot_ids, probe, self.kv_cache[1]
            )
        ):
            residual = hidden_states
            attn_mixed = None
            use_ln_shift = _env_flag("RWKV7_USE_FUSED_LN_SHIFT", True)
            if prev_residual is not None:
                if use_ln_shift:
                    fused_attn = rwkv7_decode_add_ln_shift_mix6(
                        prev_residual[0],
                        prev_residual[1],
                        self.attn_norm.weight,
                        self.attn_norm.bias,
                        self.attn_norm.eps,
                        self.kv_cache[0],
                        slot_ids,
                        self.attn.x_r.squeeze(0).squeeze(0),
                        self.attn.x_w.squeeze(0).squeeze(0),
                        self.attn.x_k.squeeze(0).squeeze(0),
                        self.attn.x_v.squeeze(0).squeeze(0),
                        self.attn.x_a.squeeze(0).squeeze(0),
                        self.attn.x_g.squeeze(0).squeeze(0),
                        has_initial=has_initial,
                    )
                    if fused_attn is not None:
                        residual, attn_mixed = fused_attn
                if attn_mixed is None:
                    residual = prev_residual[0] + prev_residual[1]
            else:
                if self.pre_norm is not None:
                    residual = self.pre_norm(residual)
                if use_ln_shift:
                    attn_mixed = rwkv7_decode_ln_shift_mix6(
                        residual,
                        self.attn_norm.weight,
                        self.attn_norm.bias,
                        self.attn_norm.eps,
                        self.kv_cache[0],
                        slot_ids,
                        self.attn.x_r.squeeze(0).squeeze(0),
                        self.attn.x_w.squeeze(0).squeeze(0),
                        self.attn.x_k.squeeze(0).squeeze(0),
                        self.attn.x_v.squeeze(0).squeeze(0),
                        self.attn.x_a.squeeze(0).squeeze(0),
                        self.attn.x_g.squeeze(0).squeeze(0),
                        has_initial=has_initial,
                    )
            attn_out_vf = None
            if attn_mixed is not None:
                attn_out_vf = self.attn.forward_decode_cache_fused_mixed(
                    attn_mixed,
                    slot_ids,
                    self.kv_cache[1],
                    v_first,
                    has_initial=has_initial,
                )
            if attn_out_vf is None:
                attn_input = self.attn_norm(residual)
                attn_out_vf = self.attn.forward_decode_cache_fused(
                    attn_input,
                    self.kv_cache[0],
                    slot_ids,
                    self.kv_cache[1],
                    v_first,
                    has_initial=has_initial,
                )
            if attn_out_vf is not None:
                hidden_mid = None
                ffn_mixed = None
                if use_ln_shift:
                    fused_ffn = rwkv7_decode_add_ln_shift_mix_k(
                        residual,
                        attn_out_vf[0],
                        self.ffn_norm.weight,
                        self.ffn_norm.bias,
                        self.ffn_norm.eps,
                        self.kv_cache[2],
                        slot_ids,
                        self.ffn.x_k,
                        has_initial=has_initial,
                    )
                    if fused_ffn is not None:
                        hidden_mid, ffn_mixed = fused_ffn
                if ffn_mixed is not None:
                    ffn_out = self.ffn._apply_ffn(ffn_mixed)
                else:
                    if hidden_mid is None:
                        hidden_mid = residual + attn_out_vf[0]
                    ffn_input = self.ffn_norm(hidden_mid)
                    ffn_out = self.ffn.forward_decode_cache_fused(
                        ffn_input,
                        self.kv_cache[2],
                        slot_ids,
                        has_initial=has_initial,
                    )
                if ffn_out is not None:
                    if return_residual:
                        return (hidden_mid, ffn_out), attn_out_vf[1]
                    return hidden_mid + ffn_out, attn_out_vf[1]
                raise RuntimeError(
                    "RWKV7 fused FFN decode path became unavailable mid-step"
                )
            raise RuntimeError(
                "RWKV7 fused attention decode path became unavailable mid-step"
            )

        if (
            not HAS_TRITON
            or self.kv_cache[1].shape[-2:] != (64, 64)
            or not _env_flag("RWKV7_USE_TRITON_T1_CACHE", True)
        ):
            if return_residual or prev_residual is not None:
                raise RuntimeError(
                    "RWKV7 residual chain requested without fused decode kernels"
                )
            if has_initial is not None:
                raise RuntimeError(
                    "RWKV7 masked fused decode requested without fused kernels"
                )
            attn_shift = self.kv_cache[0].index_select(0, slot_ids).to(
                hidden_states.dtype
            )
            recurrent = self.kv_cache[1].index_select(0, slot_ids)
            ffn_shift = self.kv_cache[2].index_select(0, slot_ids).to(
                hidden_states.dtype
            )
            (
                dec_out,
                dec_vf_out,
                new_attn_shift,
                new_recurrent,
                new_ffn_shift,
            ) = self._forward_decode_batch(
                hidden_states,
                v_first,
                attn_shift,
                recurrent,
                ffn_shift,
            )
            self.kv_cache[0].index_copy_(
                0, slot_ids, new_attn_shift.to(self.kv_cache[0].dtype)
            )
            self.kv_cache[1].index_copy_(
                0, slot_ids, new_recurrent.to(self.kv_cache[1].dtype)
            )
            self.kv_cache[2].index_copy_(
                0, slot_ids, new_ffn_shift.to(self.kv_cache[2].dtype)
            )
            return dec_out, dec_vf_out

        attn_shift = self.kv_cache[0].index_select(0, slot_ids).to(
            hidden_states.dtype
        )
        ffn_shift = self.kv_cache[2].index_select(0, slot_ids).to(
            hidden_states.dtype
        )
        if prev_residual is not None:
            raise RuntimeError(
                "RWKV7 residual chain requested without fused decode kernels"
            )
        residual = hidden_states
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)
        attn_input = self.attn_norm(residual)
        attn_out, v_first_out = self.attn.forward_decode_cache(
            attn_input,
            attn_shift,
            self.kv_cache[1],
            slot_ids,
            v_first,
        )
        hidden_mid = residual + attn_out
        ffn_input = self.ffn_norm(hidden_mid)
        ffn_out = self.ffn.forward_decode(ffn_input, ffn_shift)
        self.kv_cache[0].index_copy_(
            0, slot_ids, attn_input.to(self.kv_cache[0].dtype)
        )
        self.kv_cache[2].index_copy_(
            0, slot_ids, ffn_input.to(self.kv_cache[2].dtype)
        )
        if return_residual:
            return (hidden_mid, ffn_out), v_first_out
        return hidden_mid + ffn_out, v_first_out

    # -- metadata-driven batch forward --------------------------------------

    def get_attn_backend(self):
        from vllm_iluvatar.models.rwkv7.attention_backend import (
            RWKV7LinearAttentionBackend,
        )

        return RWKV7LinearAttentionBackend

    def forward(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attn_metadata: LinearAttentionMetadata | None = None,
        decode_slot_ids: torch.Tensor | None = None,
        decode_has_initial: torch.Tensor | None = None,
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

        # Fast pure-decode path shared by eager decode, vLLM full-decode CUDA
        # graph capture, and the private decode graph.  It uses device-side
        # masks only (no .item() sync), so vLLM can capture it safely.
        if (
            num_decode_tokens > 0
            and num_prefills == 0
            and HAS_TRITON
            and hidden_states[:num_decode_tokens].is_cuda
            and self.kv_cache[1].shape[-2:] == (64, 64)
        ):
            dec_hidden = hidden_states[:num_decode_tokens]
            dec_vf = None if v_first is None else v_first[:num_decode_tokens]
            if (
                decode_slot_ids is not None
                and decode_slot_ids.dtype == torch.long
                and decode_slot_ids.numel() >= num_decodes
            ):
                slot_ids = decode_slot_ids[:num_decodes]
            else:
                slot_ids = attn_metadata.state_indices_tensor[:num_decodes].to(
                    dtype=torch.long
                )
            can_fuse = rwkv7_decode_fused_available(
                self.kv_cache[0], slot_ids, dec_hidden, self.kv_cache[1]
            ) and rwkv7_decode_fused_available(
                self.kv_cache[2], slot_ids, dec_hidden, self.kv_cache[1]
            )
            if can_fuse:
                if (
                    decode_has_initial is not None
                    and decode_has_initial.dtype == torch.int8
                    and decode_has_initial.numel() >= num_decodes
                ):
                    has_initial = decode_has_initial[:num_decodes]
                else:
                    has_initial = (
                        attn_metadata.seq_lens[:num_decodes] > 1
                    ).to(torch.int8)
                dec_out, dec_vf_out = self.forward_decode_indices(
                    dec_hidden, dec_vf, slot_ids, has_initial=has_initial
                )
                # Pure decode: return the computed tensors directly instead of
                # copying them into the preallocated output/v_first_out
                # buffers.  Saves two DtoD copies (and allocations) per layer
                # on the vLLM full-graph and eager decode paths.
                return dec_out, dec_vf_out

        # Decode requests are one token each and come first in the reordered
        # batch; prefill tokens follow.
        if num_decode_tokens > 0:
            slot_ids = attn_metadata.state_indices_tensor[:num_decodes].to(
                dtype=torch.long
            )
            # Eager invocation has no PAD_SLOT_ID lanes; cudagraph mode is
            # rejected in RWKV7ForCausalLM.__init__, so slot_ids are valid.
            attn_shift = self.kv_cache[0].index_select(0, slot_ids).to(
                hidden_states.dtype
            )
            recurrent = self.kv_cache[1].index_select(0, slot_ids)
            ffn_shift = self.kv_cache[2].index_select(0, slot_ids).to(
                hidden_states.dtype
            )
            # LinearAttentionMetadataBuilder classifies every query with
            # query_len <= 1 as "decode", including a brand-new one-token
            # prompt.  Such a request has no initial state (seq_len == 1);
            # its slot may contain a previous request's state, so it must be
            # zeroed instead of consumed.  Cache the all-initial check on the
            # shared metadata object: one small D2H sync per scheduler step
            # instead of one per layer.
            decode_seq_lens = attn_metadata.seq_lens[:num_decodes]
            if torch.cuda.is_current_stream_capturing():
                # A .item() sync is illegal inside CUDA graph capture. Always
                # emit the device-side mask; it evaluates real seq_lens at replay.
                all_initial = False
            else:
                cache_key = (
                    id(decode_seq_lens),
                    _tensor_version(decode_seq_lens),
                    num_decodes,
                )
                cached = getattr(attn_metadata, "_rwkv7_decode_all_initial", None)
                if cached is None or cached[0] != cache_key:
                    all_initial = bool((decode_seq_lens > 1).all().item())
                    try:
                        attn_metadata._rwkv7_decode_all_initial = (
                            cache_key,
                            all_initial,
                        )
                    except Exception:
                        pass
                else:
                    all_initial = cached[1]
            if not all_initial:
                has_initial_state = decode_seq_lens > 1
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
            self.kv_cache[0].index_copy_(
                0, slot_ids, new_attn_shift.to(self.kv_cache[0].dtype)
            )
            self.kv_cache[1].index_copy_(
                0, slot_ids, new_recurrent.to(self.kv_cache[1].dtype)
            )
            self.kv_cache[2].index_copy_(
                0, slot_ids, new_ffn_shift.to(self.kv_cache[2].dtype)
            )

        # Prefill requests are processed one sequence at a time.  Recurrent
        # scanning is sequential by nature; packed batches are supported for
        # scheduling efficiency even though this implementation does not fuse
        # the scan across sequences yet.
        if num_prefills > 0:
            if (
                _env_flag("RWKV7_USE_VARLEN_PREFILL", True)
                and _env_flag("RWKV7_USE_TRITON_PREFILL", True)
                and HAS_TRITON
                and hidden_states.is_cuda
            ):
                self._forward_prefill_varlen_batch(
                    hidden_states,
                    v_first,
                    attn_metadata,
                    num_decode_tokens,
                    num_decodes,
                    num_prefills,
                    output,
                    v_first_out,
                )
            else:
                if num_prefills > 0:
                    query_start_loc = attn_metadata.query_start_loc
                    seq_lens = attn_metadata.seq_lens
                    state_indices = attn_metadata.state_indices_tensor
                    prefill_req_offset = num_decodes
                    # Decode the request boundaries once per scheduler step and cache
                    # them on the shared metadata object; every layer reuses the same
                    # small Python list instead of issuing 4*num_prefills .item()
                    # host syncs per layer.
                    bounds_key = (
                        id(query_start_loc),
                        _tensor_version(query_start_loc),
                        id(seq_lens),
                        _tensor_version(seq_lens),
                        id(state_indices),
                        _tensor_version(state_indices),
                        num_decodes,
                        num_prefills,
                    )
                    cached_bounds = getattr(
                        attn_metadata, "_rwkv7_prefill_bounds", None
                    )
                    if cached_bounds is None or cached_bounds[0] != bounds_key:
                        bounds = []
                        for prefill_idx in range(num_prefills):
                            batch_idx = prefill_req_offset + prefill_idx
                            start = int(query_start_loc[batch_idx].item())
                            end = int(query_start_loc[batch_idx + 1].item())
                            seq_len = int(seq_lens[batch_idx].item())
                            query_len = end - start
                            context_len = seq_len - query_len
                            slot_id = int(state_indices[batch_idx].item())
                            bounds.append((start, end, context_len, slot_id))
                        try:
                            attn_metadata._rwkv7_prefill_bounds = (bounds_key, bounds)
                        except Exception:
                            cached_bounds = (bounds_key, bounds)
                        else:
                            cached_bounds = (bounds_key, bounds)
                    bounds = cached_bounds[1]
                    for start, end, context_len, slot_id in bounds:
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
        self._decode_graphs: dict[int, object] = {}
        self._decode_graph_disabled = not _env_flag("RWKV7_USE_DECODE_GRAPH", True)
        self._decode_graph_batch: int | None = None
        self._prefill_graphs: dict[tuple[int, int], object] = {}
        self._prefill_graph_failed: set[tuple[int, int]] = set()
        self._prefill_graph_disabled = not _env_flag("RWKV7_USE_PREFILL_GRAPH", True)
        sizes_raw = os.environ.get(
            "RWKV7_PREFILL_GRAPH_SIZES",
            "16,32,64",
        )
        self._prefill_graph_sizes: tuple[int, ...] = tuple(
            sorted(
                {
                    int(part)
                    for part in sizes_raw.replace(" ", "").split(",")
                    if part.strip().isdigit() and int(part) > 0
                }
            )
        )
        try:
            self._prefill_graph_max_seqs = int(
                os.environ.get("RWKV7_PREFILL_GRAPH_MAX_SEQS", "1")
            )
        except ValueError:
            self._prefill_graph_max_seqs = 1
        self._prefill_graph_pool = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    # -- private decode CUDA graph ------------------------------------------

    @staticmethod
    def _decode_graph_eligible(
        input_ids: torch.Tensor,
        attn_metadata: object,
        layers,
    ) -> LinearAttentionMetadata | None:
        if not torch.cuda.is_available() or not input_ids.is_cuda:
            return None
        if not isinstance(attn_metadata, dict) or not attn_metadata:
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        first = layers[0]
        meta = attn_metadata.get(getattr(first, "prefix", None))
        if meta is None:
            return None
        if not isinstance(meta, LinearAttentionMetadata):
            return None
        if meta.num_prefills or meta.num_decode_tokens != meta.num_decodes:
            return None
        num = int(meta.num_decode_tokens)
        if num <= 0 or input_ids.numel() != num:
            return None
        # Only use the graph when every decode row has an initial state.  The
        # rare fresh one-token prompt (seq_len == 1) stays on the eager path.
        seq_lens = meta.seq_lens[:num]
        cache_key = (id(seq_lens), _tensor_version(seq_lens), num)
        cached = getattr(meta, "_rwkv7_decode_all_initial", None)
        if cached is None or cached[0] != cache_key:
            all_initial = bool((seq_lens > 1).all().item())
            try:
                meta._rwkv7_decode_all_initial = (cache_key, all_initial)
            except Exception:
                pass
        else:
            all_initial = cached[1]
        return meta if all_initial else None

    def _decode_residual_chain_ready(
        self, hidden_states: torch.Tensor, slot_ids: torch.Tensor
    ) -> bool:
        """Whether the pure-decode cross-layer residual chain is usable."""
        if not _env_flag("RWKV7_USE_FUSED_RESIDUAL", False):
            return False
        if get_tp_world_size() != 1:
            return False
        if not rwkv7_decode_residual_fusion_ready(hidden_states):
            return False
        if (
            slot_ids.ndim != 1
            or slot_ids.numel() != hidden_states.shape[0]
            or slot_ids.device != hidden_states.device
            or slot_ids.dtype not in (torch.int32, torch.int64)
            or not slot_ids.is_contiguous()
        ):
            return False
        for layer in self.layers:
            kv = layer.kv_cache
            if kv[1].shape[-2:] != (64, 64):
                return False
            if not rwkv7_decode_fused_available(
                kv[0], slot_ids, hidden_states, kv[1]
            ) or not rwkv7_decode_fused_available(
                kv[2], slot_ids, hidden_states, kv[1]
            ):
                return False
        return True

    def _forward_decode_residual_chain(
        self,
        hidden_states: torch.Tensor,
        slot_ids: torch.Tensor,
        has_initial: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure decode where each layer's residual add is fused into the next
        layer's attention LayerNorm+shift (and the last one into the model
        LayerNorm).  Bitwise identical to the separate-add path."""
        state = None
        v_first = None
        for layer in self.layers:
            state, v_first = layer.forward_decode_indices(
                hidden_states if state is None else None,
                v_first,
                slot_ids,
                has_initial=has_initial,
                prev_residual=state,
                return_residual=True,
            )
        hidden_mid, ffn_out = state
        out = rwkv7_decode_add_ln_exact(
            hidden_mid,
            ffn_out,
            self.norm.weight,
            self.norm.bias,
            self.norm.eps,
        )
        if out is None:
            out = self.norm(hidden_mid + ffn_out)
        return out

    def _decode_graph_body(
        self, input_ids: torch.Tensor, slot_ids: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        if self._decode_residual_chain_ready(hidden_states, slot_ids):
            return self._forward_decode_residual_chain(hidden_states, slot_ids)
        v_first = None
        for layer in self.layers:
            hidden_states, v_first = layer.forward_decode_indices(
                hidden_states, v_first, slot_ids
            )
        return self.norm(hidden_states)

    def _capture_decode_graph(
        self, static_ids: torch.Tensor, static_slots: torch.Tensor
    ):
        # Snapshot the touched state rows so warmup/capture never changes the
        # result of the request that triggered graph creation.
        snapshots = []
        for layer in self.layers:
            kv = layer.kv_cache
            snapshots.append(
                (
                    kv[0].index_select(0, static_slots).clone(),
                    kv[1].index_select(0, static_slots).clone(),
                    kv[2].index_select(0, static_slots).clone(),
                )
            )
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._decode_graph_body(static_ids, static_slots)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = self._decode_graph_body(static_ids, static_slots)
            torch.cuda.synchronize()
            return graph, output
        finally:
            # Restore the rows touched by warmup/capture, even on failure.
            for layer, snap in zip(self.layers, snapshots):
                kv = layer.kv_cache
                kv[0].index_copy_(0, static_slots, snap[0])
                kv[1].index_copy_(0, static_slots, snap[1])
                kv[2].index_copy_(0, static_slots, snap[2])
            torch.cuda.synchronize()

    # -- private prefill CUDA graph -----------------------------------------

    @staticmethod
    def _prefill_graph_eligible(
        input_ids: torch.Tensor,
        attn_metadata: object,
        layers,
        max_seqs: int,
    ) -> LinearAttentionMetadata | None:
        if not (
            _env_flag("RWKV7_USE_VARLEN_PREFILL", True)
            and _env_flag("RWKV7_USE_TRITON_PREFILL", True)
            and HAS_TRITON
        ):
            return None
        if not torch.cuda.is_available() or not input_ids.is_cuda:
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        if not isinstance(attn_metadata, dict) or not attn_metadata:
            return None
        first = layers[0]
        meta = attn_metadata.get(getattr(first, "prefix", None))
        if not isinstance(meta, LinearAttentionMetadata):
            return None
        if meta.num_decodes or meta.num_decode_tokens:
            return None
        num = int(meta.num_prefills)
        if num <= 0 or num > max_seqs:
            return None
        total = int(meta.num_prefill_tokens)
        if total <= 0 or input_ids.numel() != total:
            return None
        return meta

    @staticmethod
    def _prefill_graph_meta(
        meta: LinearAttentionMetadata, bucket: int, num: int
    ) -> tuple[torch.Tensor, ...]:
        cu = meta.query_start_loc[: num + 1].to(torch.int32)
        seq_lens = meta.seq_lens[:num]
        query_lens = cu[1:] - cu[:-1]
        has_initial = seq_lens > query_lens
        has_initial_i8 = has_initial.to(torch.int8)
        slots = meta.state_indices_tensor[:num].to(torch.long)
        idx = torch.arange(bucket, device=cu.device, dtype=cu.dtype)
        # Padding rows (>= total tokens) are clamped to the last request; the
        # scan and state stores only use cu endpoints so padding never touches
        # the recurrent state.
        seq_ids = torch.clamp(
            torch.searchsorted(cu, idx, right=True).to(torch.int32) - 1,
            0,
            num - 1,
        )
        return cu, has_initial, has_initial_i8, slots, seq_ids

    def _prefill_graph_body(
        self, static_ids: torch.Tensor, fixed_meta: tuple, num_prefills: int
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(static_ids)
        v_first = None
        for layer in self.layers:
            hidden_states, v_first = layer.forward_prefill_graph(
                hidden_states, v_first, fixed_meta, num_prefills
            )
        return self.norm(hidden_states)

    def _capture_prefill_graph(
        self,
        static_ids: torch.Tensor,
        fixed_meta: tuple,
        static_slots: torch.Tensor,
        num_prefills: int,
    ):
        # Warmup and capture write state rows; snapshot them and restore in
        # finally so the request that triggers capture is not corrupted.
        snapshots = []
        for layer in self.layers:
            kv = layer.kv_cache
            snapshots.append(
                (
                    kv[0].index_select(0, static_slots).clone(),
                    kv[1].index_select(0, static_slots).clone(),
                    kv[2].index_select(0, static_slots).clone(),
                )
            )
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._prefill_graph_body(
                        static_ids, fixed_meta, num_prefills
                    )
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            if self._prefill_graph_pool is None:
                self._prefill_graph_pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._prefill_graph_pool):
                output = self._prefill_graph_body(
                    static_ids, fixed_meta, num_prefills
                )
            torch.cuda.synchronize()
            return graph, output
        finally:
            for layer, snap in zip(self.layers, snapshots):
                kv = layer.kv_cache
                kv[0].index_copy_(0, static_slots, snap[0])
                kv[1].index_copy_(0, static_slots, snap[1])
                kv[2].index_copy_(0, static_slots, snap[2])
            torch.cuda.synchronize()

    def _prefill_graph_step(
        self, input_ids: torch.Tensor, meta: LinearAttentionMetadata
    ) -> torch.Tensor | None:
        total = int(meta.num_prefill_tokens)
        num_prefills = int(meta.num_prefills)
        bucket = None
        for size in self._prefill_graph_sizes:
            if size >= total:
                bucket = size
                break
        if bucket is None:
            return None
        key = (num_prefills, bucket)
        if key in self._prefill_graph_failed:
            return None
        cu, has_init, has_init_i8, slots, seq_ids = self._prefill_graph_meta(
            meta, bucket, num_prefills
        )
        entry = self._prefill_graphs.get(key)
        if entry is None:
            static_ids = torch.zeros(
                bucket, dtype=torch.long, device=input_ids.device
            )
            fixed_meta = (
                torch.empty(
                    num_prefills + 1, dtype=torch.int32, device=input_ids.device
                ),
                torch.empty(
                    num_prefills, dtype=torch.bool, device=input_ids.device
                ),
                torch.empty(
                    num_prefills, dtype=torch.int8, device=input_ids.device
                ),
                torch.empty(
                    num_prefills, dtype=torch.long, device=input_ids.device
                ),
                torch.empty(
                    bucket, dtype=torch.int32, device=input_ids.device
                ),
            )
            static_ids[:total].copy_(input_ids.reshape(-1)[:total])
            fixed_meta[0].copy_(cu)
            fixed_meta[1].copy_(has_init)
            fixed_meta[2].copy_(has_init_i8)
            fixed_meta[3].copy_(slots)
            fixed_meta[4].copy_(seq_ids)
            graph, output = self._capture_prefill_graph(
                static_ids, fixed_meta, fixed_meta[3], num_prefills
            )
            entry = (graph, static_ids, fixed_meta, output)
            self._prefill_graphs[key] = entry
        else:
            graph, static_ids, fixed_meta, output = entry
            static_ids[:total].copy_(input_ids.reshape(-1)[:total])
            fixed_meta[0].copy_(cu)
            fixed_meta[1].copy_(has_init)
            fixed_meta[2].copy_(has_init_i8)
            fixed_meta[3].copy_(slots)
            fixed_meta[4].copy_(seq_ids)
        graph.replay()
        try:
            return output[:total].clone()
        except Exception:
            # A clone failure must not trigger the eager fallback: the replay
            # has already advanced the state cache.
            return output[:total]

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
        self._decode_graph_batch = None

        if (
            not self._decode_graph_disabled
            and input_ids is not None
            and inputs_embeds is None
        ):
            meta = self._decode_graph_eligible(input_ids, attn_metadata, self.layers)
            if meta is not None:
                num = int(meta.num_decode_tokens)
                try:
                    entry = self._decode_graphs.get(num)
                    if entry is None:
                        static_ids = input_ids.reshape(-1).to(torch.long).clone()
                        static_slots = (
                            meta.state_indices_tensor[:num].to(torch.long).clone()
                        )
                        graph, output = self._capture_decode_graph(
                            static_ids, static_slots
                        )
                        entry = (graph, static_ids, static_slots, output)
                        self._decode_graphs[num] = entry
                    graph, static_ids, static_slots, output = entry
                    static_ids.copy_(input_ids.reshape(-1))
                    static_slots.copy_(meta.state_indices_tensor[:num].to(torch.long))
                    graph.replay()
                    self._decode_graph_batch = num
                    return output
                except Exception:
                    self._decode_graph_disabled = True
                    logger.exception(
                        "RWKV7: decode CUDA graph failed for batch=%d; "
                        "falling back to eager for this model instance.",
                        num,
                    )

        if (
            not self._prefill_graph_disabled
            and input_ids is not None
            and inputs_embeds is None
        ):
            meta = self._prefill_graph_eligible(
                input_ids, attn_metadata, self.layers, self._prefill_graph_max_seqs
            )
            if meta is not None:
                out = None
                try:
                    out = self._prefill_graph_step(input_ids, meta)
                except Exception:
                    key = (
                        int(meta.num_prefills),
                        next(
                            (
                                size
                                for size in self._prefill_graph_sizes
                                if size >= int(meta.num_prefill_tokens)
                            ),
                            0,
                        ),
                    )
                    self._prefill_graph_failed.add(key)
                    logger.exception(
                        "RWKV7: prefill CUDA graph failed for tokens=%d seqs=%d; "
                        "falling back to eager for this shape.",
                        int(meta.num_prefill_tokens),
                        int(meta.num_prefills),
                    )
                if out is not None:
                    return out

        hidden_states = (
            inputs_embeds
            if inputs_embeds is not None
            else self.embed_tokens(input_ids)
        )
        # Hoist the per-step decode slot ids and initial-state mask out of the
        # 61-layer loop.  The mask is materialized as int8 once, so the three
        # masked Triton wrappers per layer no longer cast it on every call.
        # All of these ops are captured into the CUDA graph and read the
        # persistent runtime buffers at replay.
        decode_slot_ids = None
        decode_has_initial = None
        if attn_metadata:
            first_meta = attn_metadata.get(self.layers[0].prefix)
            if (
                isinstance(first_meta, LinearAttentionMetadata)
                and first_meta.num_prefills == 0
                and first_meta.num_decode_tokens == first_meta.num_decodes
                and first_meta.num_decodes > 0
            ):
                n_dec = first_meta.num_decodes
                decode_slot_ids = first_meta.state_indices_tensor[:n_dec].to(
                    dtype=torch.long
                )
                decode_has_initial = (
                    first_meta.seq_lens[:n_dec] > 1
                ).to(torch.int8)
        if decode_slot_ids is not None and self._decode_residual_chain_ready(
            hidden_states, decode_slot_ids
        ):
            return self._forward_decode_residual_chain(
                hidden_states, decode_slot_ids, decode_has_initial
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
                decode_slot_ids=decode_slot_ids,
                decode_has_initial=decode_has_initial,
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
        from vllm.config.compilation import CUDAGraphMode

        cg_mode = vllm_config.compilation_config.cudagraph_mode
        if cg_mode is not None and cg_mode not in (
            CUDAGraphMode.NONE,
            CUDAGraphMode.FULL_DECODE_ONLY,
        ):
            raise NotImplementedError(
                "RWKV7 supports cudagraph_mode=NONE (eager) or "
                "FULL_DECODE_ONLY (full decode CUDA graphs without torch.compile). "
                f"Got {cg_mode}. Use --enforce-eager or "
                "--compilation-config '{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'; "
                "piecewise/torch.compile graphs are not supported."
            )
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
        self._logits_graphs: dict[int, object] = {}
        self._logits_graph_disabled = (
            not _env_flag("RWKV7_USE_LOGITS_GRAPH", True)
            or vllm_config.parallel_config.tensor_parallel_size != 1
        )
        self._cudagraph_full = bool(
            cg_mode is not None and cg_mode.has_full_cudagraphs()
        )
        self._max_num_seqs = (
            vllm_config.scheduler_config.max_num_seqs
            if getattr(vllm_config, "scheduler_config", None) is not None
            else 0
        )

    def _capture_logits_graph(self, hidden_states: torch.Tensor):
        static_in = hidden_states.detach().clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.logits_processor(self.lm_head, static_in)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = self.logits_processor(self.lm_head, static_in)
        torch.cuda.synchronize()
        return graph, static_in, static_out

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
        batch = getattr(self.model, "_decode_graph_batch", None)
        if (
            batch is None
            and self._cudagraph_full
            and hidden_states.ndim == 2
            and hidden_states.is_cuda
            and 0 < hidden_states.shape[0] <= self._max_num_seqs
            and not torch.cuda.is_current_stream_capturing()
        ):
            # In non-eager vLLM full-decode-graph mode Python does not run the
            # model forward on replay, so ``_decode_graph_batch`` stays None.
            # Capture the lm_head/logits projection graph per row count as
            # well; the surrounding sampler remains vLLM-owned.
            batch = int(hidden_states.shape[0])
        if (
            not self._logits_graph_disabled
            and batch is not None
            and hidden_states.ndim == 2
            and hidden_states.shape[0] == batch
            and hidden_states.is_cuda
        ):
            try:
                entry = self._logits_graphs.get(batch)
                if entry is None:
                    entry = self._capture_logits_graph(hidden_states)
                    self._logits_graphs[batch] = entry
                graph, static_in, static_out = entry
                static_in.copy_(hidden_states)
                graph.replay()
                return static_out
            except Exception:
                self._logits_graph_disabled = True
                logger.exception(
                    "RWKV7: logits CUDA graph failed for batch=%d; falling back "
                    "to eager logits.",
                    batch,
                )
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        shift_dtype = _shift_state_dtype(vllm_config.model_config.dtype)
        return (shift_dtype, RWKV7_STATE_DTYPE, shift_dtype)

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

    @classmethod
    def get_mamba_state_copy_funcs(
        cls, mamba_types: set[MambaAttentionBackendEnum]
    ) -> dict[MambaAttentionBackendEnum, tuple[MambaStateCopyFunc, ...]]:
        # vLLM 0.31's MambaHybridModelState queries the per-backend mapping.
        copy_funcs = cls.get_mamba_state_copy_func()
        return {mamba_type: copy_funcs for mamba_type in mamba_types}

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
