# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Triton kernels for the RWKV7 model (Iluvatar CoreX port).

The kernels are adapted from the Apache-2.0 RWKV7 FLA kernels in
``https://github.com/TimeMobius/vllm/tree/codex/rwkv7-sp-fast``
(``vllm/third_party/flash_linear_attention/ops/rwkv7.py``).  Changes:

* stripped NVIDIA CUDA-graph / checkpoint arguments and CUDA custom op calls;
* restricted the fused paths to the shapes used by XiaoKe-5 (K=V=64) with
  explicit PyTorch fallbacks for every other shape/device;
* added runtime guards and an environment switch per feature so the pure
  PyTorch implementation remains the correctness reference;
* all kernels use standard Triton primitives only (no ``tl.dot`` / NVIDIA
  intrinsics) so they can be compiled by the CoreX Triton 3.6 backend.

The wrappers return ``None`` when the Triton path is not applicable; callers
must then use their PyTorch reference.  This keeps the Triton dependency
optional and makes A/B benchmarking trivial via ``RWKV7_USE_TRITON_*=0``.
"""

from __future__ import annotations

import os

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:
    from triton.language.extra.cuda import libdevice

LOG_DECAY_SCALE = -0.6065306597126334


def _flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _triton_ready(tensor: torch.Tensor) -> bool:
    return HAS_TRITON and tensor.is_cuda and tensor.numel() > 0


# Hidden sizes whose LayerNorm statistics are reproduced bit-for-bit by the
# fused LN+shift kernels below.  PyTorch's CUDA vectorized LayerNorm kernel
# uses 256 logical threads (4 warps of 64) with vec_size=4; the exact path
# emulates that Welford reduction for hidden sizes that divide evenly into
# 256 lanes (H = 1024, 2048, 4096 for the XiaoKe models).  Other sizes keep
# the approximate fused kernel opt-in only.
_EXACT_LN_HIDDEN_SIZES = (1024, 2048, 4096)
_LN_SHIFT_RECIPS = {
    size // 256: tuple(
        float(torch.tensor(1.0 / (j + 1), dtype=torch.float32).item())
        for j in range(size // 256)
    )
    for size in _EXACT_LN_HIDDEN_SIZES
}


def _ln_shift_mode(hidden_size: int) -> tuple[bool, bool]:
    """Return ``(enabled, exact)`` for the fused LN+shift path.

    With ``RWKV7_USE_FUSED_LN_SHIFT`` unset the fused path is enabled only
    when the exact Welford LayerNorm can be used, so the default path stays
    bitwise identical to PyTorch ``layer_norm`` + the shift kernels.
    Setting the variable to ``1`` opts into the approximate fused kernel for
    other hidden sizes; ``0`` disables the fused path.
    """
    exact = hidden_size in _EXACT_LN_HIDDEN_SIZES
    raw = os.getenv("RWKV7_USE_FUSED_LN_SHIFT")
    if raw is None:
        return exact, exact
    enabled = raw.strip().lower() in {"1", "true", "yes", "on"}
    return enabled, enabled and exact


def rwkv7_decode_residual_fusion_ready(
    hidden: torch.Tensor,
) -> bool:
    """Whether the decode cross-layer residual-fusion chain can run exactly.

    The chain fuses the FFN residual add into the next layer's attention
    LayerNorm+shift kernel (and the final FFN add into the model LayerNorm).
    It only supports the bit-exact LayerNorm emulation, so it is enabled for
    the same hidden sizes / modes as the exact fused LN+shift path.
    """
    if not HAS_TRITON:
        return False
    if (
        not isinstance(hidden, torch.Tensor)
        or hidden.ndim != 2
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or not hidden.is_cuda
        or hidden.shape[0] <= 0
    ):
        return False
    use_fused, exact = _ln_shift_mode(hidden.shape[1])
    return bool(use_fused and exact)


# ---------------------------------------------------------------------------
# Decode (T=1) recurrent update and output reduction
# ---------------------------------------------------------------------------


def _recurrent_t1_reference(
    state: torch.Tensor,
    w: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
):
    sa = (state * (-kk).unsqueeze(-1)).sum(dim=-2)
    new_state = (
        torch.exp(w).unsqueeze(-1) * state
        + (kk * a).unsqueeze(-1) * sa.unsqueeze(-2)
        + k.unsqueeze(-1) * v.unsqueeze(-2)
    )
    out = (new_state * r.unsqueeze(-1)).sum(dim=-2)
    return new_state, out


if HAS_TRITON:

    @triton.jit
    def _rwkv7_recurrent_t1_kernel(
        state_ptr,
        w_ptr,
        kk_ptr,
        a_ptr,
        k_ptr,
        v_ptr,
        r_ptr,
        out_state_ptr,
        out_reduce_ptr,
        H: tl.constexpr,
        D: tl.constexpr,
        V: tl.constexpr,
        USE_SIGMOID_W: tl.constexpr,
        USE_SIGMOID_A: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        state_idx = batch_idx * H + head_idx
        d_1d = tl.arange(0, D)
        d_rows = d_1d[:, None]
        v_offsets = tl.arange(0, V)
        state_base = state_ptr + state_idx * D * V
        scalar_base = state_idx * D
        value_base = state_idx * V

        state = tl.load(
            state_base + d_rows * V + v_offsets[None, :]
        ).to(tl.float32)
        kk_val = tl.load(kk_ptr + scalar_base + d_1d).to(tl.float32)
        sa = tl.sum(state * (-kk_val[:, None]), axis=0)
        w_raw = tl.load(w_ptr + scalar_base + d_1d).to(tl.float32)
        if USE_SIGMOID_W:
            w_sig = (1.0 / (1.0 + tl.exp(-w_raw))).to(tl.bfloat16).to(tl.float32)
            w_raw = (-0.6065306597126334 * w_sig).to(tl.bfloat16).to(tl.float32)
        w_val = tl.exp(w_raw)
        a_val = tl.load(a_ptr + scalar_base + d_1d).to(tl.float32)
        if USE_SIGMOID_A:
            a_val = (1.0 / (1.0 + tl.exp(-a_val))).to(tl.bfloat16).to(tl.float32)
        k_val = tl.load(k_ptr + scalar_base + d_1d).to(tl.float32)
        r_val = tl.load(r_ptr + scalar_base + d_1d).to(tl.float32)
        value = tl.load(v_ptr + value_base + v_offsets).to(tl.float32)
        new_state = (
            w_val[:, None] * state
            + (kk_val * a_val)[:, None] * sa[None, :]
            + k_val[:, None] * value[None, :]
        )
        tl.store(
            out_state_ptr + state_idx * D * V + d_rows * V + v_offsets[None, :],
            new_state,
        )
        tl.store(
            out_reduce_ptr + value_base + v_offsets,
            tl.sum(new_state * r_val[:, None], axis=0),
        )


def rwkv7_recurrent_t1(
    state: torch.Tensor,
    w: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    *,
    sigmoid_w: bool = False,
    sigmoid_a: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """One decode step for a batch: returns (new_state, output) or None."""
    if not _flag("RWKV7_USE_TRITON_RECURRENT_T1", default=True):
        return None
    other = (w, kk, a, k, v, r)
    if (
        not _triton_ready(state)
        or state.ndim != 4
        or state.dtype != torch.float32
        or not state.is_contiguous()
        or any(
            t.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or not t.is_contiguous()
            for t in other
        )
    ):
        return None
    b, h, d, vdim = state.shape
    if d != 64 or vdim != 64:
        return None
    if (
        w.shape != (b, h, d)
        or kk.shape != (b, h, d)
        or a.shape != (b, h, d)
        or k.shape != (b, h, d)
        or r.shape != (b, h, d)
        or v.shape != (b, h, vdim)
    ):
        return None
    new_state = torch.empty_like(state)
    out = torch.empty((b, h, vdim), device=state.device, dtype=torch.float32)
    _rwkv7_recurrent_t1_kernel[(b, h)](
        state,
        w,
        kk,
        a,
        k,
        v,
        r,
        new_state,
        out,
        H=h,
        D=d,
        V=vdim,
        USE_SIGMOID_W=sigmoid_w,
        USE_SIGMOID_A=sigmoid_a,
        num_warps=4,
    )
    return new_state, out


# ---------------------------------------------------------------------------
# Packed / sequential recurrent scan (prefill and arbitrary T)
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit(do_not_specialize=["T"])
    def _rwkv7_recurrent_prefill_kernel(
        r_ptr,
        w_ptr,
        k_ptr,
        v_ptr,
        kk_ptr,
        a_ptr,
        o_ptr,
        h0_ptr,
        ht_ptr,
        cu_seqlens_ptr,
        T,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_INITIAL: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_v = tl.program_id(0).to(tl.int64)
        i_nh = tl.program_id(1).to(tl.int64)
        i_n = i_nh // H
        i_h = i_nh % H
        if IS_VARLEN:
            bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
            seq_len = eos - bos
        else:
            bos = i_n * T
            seq_len = T

        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]
        b_h = tl.zeros([BK, BV], dtype=tl.float32)
        if USE_INITIAL:
            p_h0 = h0_ptr + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
            b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)
        for t in range(0, seq_len):
            token_base = (bos + t) * H
            p_r = r_ptr + (token_base + i_h) * K + o_k
            p_w = w_ptr + (token_base + i_h) * K + o_k
            p_k = k_ptr + (token_base + i_h) * K + o_k
            p_v = v_ptr + (token_base + i_h) * V + o_v
            p_a = a_ptr + (token_base + i_h) * K + o_k
            p_kk = kk_ptr + (token_base + i_h) * K + o_k
            p_o = o_ptr + (token_base + i_h) * V + o_v
            b_r = tl.load(p_r, mask=mask_k, other=0).to(tl.float32)
            b_w = tl.load(p_w, mask=mask_k, other=0).to(tl.float32)
            b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
            b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
            b_a = tl.load(p_a, mask=mask_k, other=0).to(tl.float32)
            b_kk = tl.load(p_kk, mask=mask_k, other=0).to(tl.float32)
            b_b = b_kk * b_a
            b_h = (
                tl.exp(b_w)[:, None] * b_h
                + b_b[:, None] * tl.sum((-b_kk)[:, None] * b_h, axis=0)[None, :]
            )
            b_h += b_k[:, None] * b_v[None, :]
            b_o = tl.sum(b_h * b_r[:, None], axis=0)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        p_ht = ht_ptr + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


def rwkv7_recurrent_prefill(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
):
    """Run one or more recurrent scans.

    Returns ``(output, final_state)`` where final_state has shape
    ``[num_sequences, H, K, V]`` (FP32), or ``None`` if Triton is not used.
    For a single sequence pass a 2-D cu_seqlens or None; with cu_seqlens the
    inputs are packed along T and initial_state must have one row per sequence.
    """
    if not _flag("RWKV7_USE_TRITON_PREFILL", default=True):
        return None
    tensors = (r, w, k, v, kk, a)
    if (
        not _triton_ready(r)
        or r.ndim != 3
        or any(
            t.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or not t.is_contiguous()
            for t in tensors
        )
    ):
        return None
    T, H, K = r.shape
    V = v.shape[-1]
    if K != 64 or V != 64:
        return None
    if (
        w.shape != (T, H, K)
        or k.shape != (T, H, K)
        or a.shape != (T, H, K)
        or kk.shape != (T, H, K)
        or v.shape != (T, H, V)
    ):
        return None
    if (
        _flag("RWKV7_USE_CHUNKED_SCAN", default=False)
        and (H == 64 or _flag("RWKV7_CHUNKED_SCAN_ANY_HEADS", default=False))
        and not torch.cuda.is_current_stream_capturing()
    ):
        try:
            min_t = int(os.environ.get("RWKV7_CHUNKED_SCAN_MIN_T", "128"))
        except ValueError:
            min_t = 128
        if T >= min_t:
            chunked = _rwkv7_chunked_prefill(
                r, w, k, v, kk, a, initial_state, cu_seqlens
            )
            if chunked is not None:
                return chunked
    if cu_seqlens is not None:
        cu = cu_seqlens.to(dtype=torch.int32, device=r.device).contiguous()
        num_seqs = cu.numel() - 1
        is_varlen = True
        init = initial_state
        if init is not None and init.dtype != torch.float32:
            init = init.float()
        if init is not None and not init.is_contiguous():
            init = init.contiguous()
    else:
        cu = None
        num_seqs = 1
        is_varlen = False
        init = initial_state
        if init is not None and init.dtype != torch.float32:
            init = init.float()
        if init is not None and not init.is_contiguous():
            init = init.contiguous()
    if init is not None and init.shape != (num_seqs, H, K, V):
        return None
    final_state = torch.empty(
        (num_seqs, H, K, V), device=r.device, dtype=torch.float32
    )
    out = torch.empty((T, H, V), device=r.device, dtype=torch.float32)
    env_bv = os.environ.get("RWKV7_PREFILL_BV")
    env_warps = os.environ.get("RWKV7_PREFILL_WARPS")
    # Number of programs at the baseline V tile (16).  Measured on BI-V150:
    # - single-sequence scans with 128..255 programs benefit from BV=8 (more
    #   parallelism), e.g. 3B TP1 / 13B TP2 long prompts;
    # - grids with >=256 programs are fastest with BV=16 and 1 warp: 13B TP1
    #   uses 256 programs for C1 and 1024 for C4 (T=1024: 2.09 ms vs 2.24 ms
    #   with BV=8/2 warps; T=4096: 8.21 vs 9.03 ms; 4x256 packed: 1.25 vs
    #   2.04 ms).  BV=8 with 1 warp is pathological (9.5 ms at T=1024), so the
    #   two choices must not be combined;
    # - smaller/TP-sharded grids stay at the baseline BV=16 / 2 warps.
    programs16 = triton.cdiv(V, 16) * num_seqs * H
    if env_bv:
        try:
            block_v = int(env_bv)
        except ValueError:
            block_v = 16
    else:
        block_v = (
            8 if (num_seqs == 1 and 128 <= programs16 < 256) else 16
        )
    if block_v not in (8, 16, 32, 64):
        block_v = 16
    if env_warps:
        try:
            prefill_warps = int(env_warps)
        except ValueError:
            prefill_warps = 2
    else:
        prefill_warps = 1 if programs16 >= 256 else 2
    if block_v == 8 and prefill_warps == 1:
        prefill_warps = 2
    grid = (triton.cdiv(V, block_v), num_seqs * H)
    _rwkv7_recurrent_prefill_kernel[grid](
        r,
        w,
        k,
        v,
        kk,
        a,
        out,
        init if init is not None else final_state,
        final_state,
        cu if cu is not None else final_state,
        T,
        H=H,
        K=K,
        V=V,
        BK=64,
        BV=block_v,
        USE_INITIAL=init is not None,
        IS_VARLEN=is_varlen,
        num_warps=prefill_warps,
    )
    return out, final_state


# ---------------------------------------------------------------------------
# Chunked (parallel-in-T) prefill scan (K=V=64, single or packed sequences)
# ---------------------------------------------------------------------------
#
# The per-token recurrence
#
#   sa_t = -(kk_t . h_{t-1})
#   h_t  = exp(w_t) * h_{t-1} + (kk_t * a_t) sa_t + k_t v_t^T
#
# is linear in the state.  Splitting each sequence into chunks of C=16 tokens
# lets every chunk be converted (in parallel over chunks and heads) into an
# affine map
#
#   h_out = (diag(exp(G_last)) - B_end W_b) h_in + (K_end - B_end M_k) V
#   o     = (R - Q_b W_b) h_in + (Q_k - Q_b M_k) V
#
# where G is the in-chunk cumulative log decay, A = I + L_b is a unit lower
# triangular intra-chunk matrix and the per-key decays are factored as
# exp(G_i - G_j) = exp(G_i) exp(-G_j) (safe for C=16 because |G| <= 9.7).
# A^{-1} is evaluated with the nilpotent product
# (I-L_b)(I+L_b^2)(I+L_b^4)(I+L_b^8) = I - L_b^16 = A^{-1} using tl.dot with
# FP32 accumulation, followed by one Newton refinement step X <- X(2I - A X)
# that keeps the inverse accurate when keys are strongly correlated and a is
# close to 1.  The only sequential part is the chunk-to-chunk state
# recurrence, and it uses the low-rank factors (W_b, B_end) instead of
# materializing a KxK transition matrix.  Packed (varlen) batches are split
# along sequence boundaries by a small metadata kernel.
#
# Numerical error versus the sequential kernel is ~5e-5 (absolute) on random
# activations (outputs are O(100) in magnitude, states O(10)).  The chunked
# path is opt-in (RWKV7_USE_CHUNKED_SCAN=1), requires K=V=64, and is bypassed
# while a CUDA graph is being captured.  Packed batches are supported.

_CHUNK_SCAN_C = 16
_CHUNKED_SCAN_WS: dict = {}
_CHUNK_META_CACHE: dict = {}


if HAS_TRITON:

    @triton.jit(do_not_specialize=["max_chunks", "N"])
    def _rwkv7_chunk_meta_kernel(
        cu_ptr,
        chunk_off_ptr,
        t0_ptr,
        clen_ptr,
        max_chunks,
        N,
        C: tl.constexpr,
    ):
        gc = tl.program_id(0)
        total = tl.load(chunk_off_ptr + N)
        if gc >= total:
            return
        seq = 0
        for i in range(0, N):
            off_i = tl.load(chunk_off_ptr + i)
            off_next = tl.load(chunk_off_ptr + i + 1)
            seq = tl.where((gc >= off_i) & (gc < off_next), i, seq)
        bos = tl.load(cu_ptr + seq)
        eos = tl.load(cu_ptr + seq + 1)
        local = gc - tl.load(chunk_off_ptr + seq)
        t0 = bos + local * C
        clen = tl.minimum(eos - t0, C)
        tl.store(t0_ptr + gc, t0)
        tl.store(clen_ptr + gc, clen)

    @triton.jit(do_not_specialize=["T", "N"])
    def _rwkv7_chunk_prep_kernel(
        r_ptr,
        w_ptr,
        k_ptr,
        v_ptr,
        kk_ptr,
        a_ptr,
        wb_ptr,
        bend_ptr,
        glast_ptr,
        uc_ptr,
        os_ptr,
        oc_ptr,
        chunk_off_ptr,
        chunk_t0_ptr,
        chunk_len_ptr,
        T,
        N,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        C: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_c = tl.program_id(0)
        i_h = tl.program_id(1)
        if IS_VARLEN:
            total = tl.load(chunk_off_ptr + N)
            if i_c >= total:
                return
            t0 = tl.load(chunk_t0_ptr + i_c).to(tl.int64)
            clen = tl.load(chunk_len_ptr + i_c)
        else:
            t0 = i_c.to(tl.int64) * C
            if t0 >= T:
                return
            clen = tl.minimum(C, T - t0)
        oc = tl.arange(0, C)
        ok = tl.arange(0, K)
        ov = tl.arange(0, V)
        rows = t0 + oc
        row_valid = oc < clen
        m2 = row_valid[:, None] & (ok[None, :] < K)
        mv = row_valid[:, None] & (ov[None, :] < V)
        row_base = rows[:, None] * (H * K) + i_h * K + ok[None, :]
        v_base = rows[:, None] * (H * V) + i_h * V + ov[None, :]
        b_w = tl.load(w_ptr + row_base, mask=m2, other=0).to(tl.float32)
        b_kk = tl.load(kk_ptr + row_base, mask=m2, other=0)
        b_a = tl.load(a_ptr + row_base, mask=m2, other=0).to(tl.float32)
        b_k = tl.load(k_ptr + row_base, mask=m2, other=0)
        b_r = tl.load(r_ptr + row_base, mask=m2, other=0).to(tl.float32)
        b_v = tl.load(v_ptr + v_base, mask=mv, other=0).to(tl.float32)
        G = tl.cumsum(b_w, axis=0)
        G_last = tl.sum(b_w, axis=0)
        expG = tl.exp(G)
        expGp = tl.exp(G - b_w)
        expNegG = tl.exp(-G)
        b_b = b_kk * b_a
        A1 = b_kk * expGp
        B1 = b_b * expNegG
        K1v = b_k * expNegG
        R = b_r * expG
        Lb = tl.dot(A1, tl.trans(B1), input_precision="ieee")
        Lk = tl.dot(A1, tl.trans(K1v), input_precision="ieee")
        Qb = tl.dot(R, tl.trans(B1), input_precision="ieee")
        Qk = tl.dot(R, tl.trans(K1v), input_precision="ieee")
        strict = oc[:, None] > oc[None, :]
        lower = oc[:, None] >= oc[None, :]
        Lb = tl.where(strict, Lb, 0.0)
        Lk = tl.where(strict, Lk, 0.0)
        Qb = tl.where(lower, Qb, 0.0)
        Qk = tl.where(lower, Qk, 0.0)
        eye = tl.where(oc[:, None] == oc[None, :], 1.0, 0.0)
        Nmat = Lb
        Ainv = eye - Nmat
        N2 = tl.dot(Nmat, Nmat, input_precision="ieee")
        Ainv = tl.dot(Ainv, eye + N2, input_precision="ieee")
        N4 = tl.dot(N2, N2, input_precision="ieee")
        Ainv = tl.dot(Ainv, eye + N4, input_precision="ieee")
        N8 = tl.dot(N4, N4, input_precision="ieee")
        Ainv = tl.dot(Ainv, eye + N8, input_precision="ieee")
        # The nilpotent product can suffer cancellation when keys are strongly
        # correlated and a is close to 1 (L_b entries approach 1).  One Newton
        # refinement step X <- X (2I - A X) restores full FP32 accuracy.
        Ainv = tl.dot(
            Ainv,
            2.0 * eye - tl.dot(eye + Lb, Ainv, input_precision="ieee"),
            input_precision="ieee",
        )
        Wb = tl.dot(Ainv, A1, input_precision="ieee")
        Mk = tl.dot(Ainv, Lk, input_precision="ieee")
        expGl = tl.exp(G_last)
        B1s = B1 * expGl[None, :]
        K1s = K1v * expGl[None, :]
        base = i_c.to(tl.int64) * H + i_h
        tl.store(wb_ptr + base * C * K + oc[:, None] * K + ok[None, :], Wb)
        tl.store(
            bend_ptr + base * K * C + ok[:, None] * C + oc[None, :],
            tl.trans(B1s),
        )
        tl.store(glast_ptr + base * K + ok, expGl)
        MV = tl.dot(Mk, b_v, input_precision="ieee")
        Uc = tl.dot(tl.trans(K1s), b_v, input_precision="ieee") - tl.dot(
            tl.trans(B1s), MV, input_precision="ieee"
        )
        tl.store(uc_ptr + base * K * V + ok[:, None] * V + ov[None, :], Uc)
        Os = R - tl.dot(Qb, Wb, input_precision="ieee")
        tl.store(os_ptr + base * C * K + oc[:, None] * K + ok[None, :], Os)
        Oc = Qk - tl.dot(Qb, Mk, input_precision="ieee")
        tl.store(
            oc_ptr + base * C * C + oc[:, None] * C + oc[None, :], Oc
        )

    @triton.jit(do_not_specialize=["T", "NC", "N"])
    def _rwkv7_chunk_apply_kernel(
        wb_ptr,
        bend_ptr,
        glast_ptr,
        uc_ptr,
        os_ptr,
        oc_ptr,
        v_ptr,
        o_ptr,
        h0_ptr,
        ht_ptr,
        cu_ptr,
        chunk_off_ptr,
        T,
        NC,
        N,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        C: tl.constexpr,
        BV: tl.constexpr,
        USE_INITIAL: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_h = tl.program_id(0)
        i_n = tl.program_id(1)
        i_v = tl.program_id(2)
        ok = tl.arange(0, K)
        ov = i_v * BV + tl.arange(0, BV)
        oc = tl.arange(0, C)
        if IS_VARLEN:
            seq_start = tl.load(chunk_off_ptr + i_n).to(tl.int64)
            seq_end = tl.load(chunk_off_ptr + i_n + 1).to(tl.int64)
            nch = seq_end - seq_start
            tok_base = tl.load(cu_ptr + i_n).to(tl.int64)
            eos = tl.load(cu_ptr + i_n + 1).to(tl.int64)
        else:
            seq_start = 0
            nch = NC
            tok_base = 0
            eos = T
        Hs = tl.zeros([K, BV], dtype=tl.float32)
        if USE_INITIAL:
            Hs += tl.load(
                h0_ptr
                + (i_n * H + i_h) * K * V
                + ok[:, None] * V
                + ov[None, :]
            )
        for c in range(0, nch):
            gc = seq_start + c
            base = gc * H + i_h
            Wb = tl.load(
                wb_ptr + base * C * K + oc[:, None] * K + ok[None, :]
            )
            Bend = tl.load(
                bend_ptr + base * K * C + ok[:, None] * C + oc[None, :]
            )
            Gl = tl.load(glast_ptr + base * K + ok)
            Uc = tl.load(
                uc_ptr + base * K * V + ok[:, None] * V + ov[None, :]
            )
            Os = tl.load(
                os_ptr + base * C * K + oc[:, None] * K + ok[None, :]
            )
            Oc = tl.load(
                oc_ptr + base * C * C + oc[:, None] * C + oc[None, :]
            )
            rows = tok_base + c * C + oc
            row_valid = rows < eos
            maskv = row_valid[:, None] & (ov[None, :] < V)
            v_off = rows[:, None] * (H * V) + i_h * V + ov[None, :]
            vc = tl.load(v_ptr + v_off, mask=maskv, other=0).to(tl.float32)
            P = tl.dot(Wb, Hs, input_precision="ieee")
            O = tl.dot(Os, Hs, input_precision="ieee") + tl.dot(
                Oc, vc, input_precision="ieee"
            )
            Z = Gl[:, None] * Hs + Uc - tl.dot(
                Bend, P, input_precision="ieee"
            )
            tl.store(o_ptr + v_off, O, mask=maskv)
            Hs = Z
        tl.store(
            ht_ptr
            + (i_n * H + i_h) * K * V
            + ok[:, None] * V
            + ov[None, :],
            Hs,
        )


def _rwkv7_chunked_workspace(NC: int, H: int, device: torch.device):
    C = _CHUNK_SCAN_C
    key = (device.index if device.index is not None else 0, H)
    entry = _CHUNKED_SCAN_WS.get(key)
    if entry is None or entry[0] < NC:
        entry = (
            NC,
            torch.empty(NC, H, C, 64, device=device, dtype=torch.float32),
            torch.empty(NC, H, 64, C, device=device, dtype=torch.float32),
            torch.empty(NC, H, 64, device=device, dtype=torch.float32),
            torch.empty(NC, H, 64, 64, device=device, dtype=torch.float32),
            torch.empty(NC, H, C, 64, device=device, dtype=torch.float32),
            torch.empty(NC, H, C, C, device=device, dtype=torch.float32),
        )
        _CHUNKED_SCAN_WS[key] = entry
    return (
        entry[1][:NC],
        entry[2][:NC],
        entry[3][:NC],
        entry[4][:NC],
        entry[5][:NC],
        entry[6][:NC],
    )


def _rwkv7_chunk_meta(cu: torch.Tensor, T: int, C: int, device: torch.device):
    N = cu.numel() - 1
    key = (
        device.index if device.index is not None else 0,
        cu.data_ptr(),
        T,
    )
    entry = _CHUNK_META_CACHE.get(key)
    if entry is not None and entry[0] is cu:
        return entry
    lens = cu[1:] - cu[:-1]
    nchunks = (lens + (C - 1)) // C
    chunk_off = torch.empty(N + 1, dtype=torch.int32, device=device)
    chunk_off[0] = 0
    if N > 0:
        chunk_off[1:] = torch.cumsum(nchunks, 0)
    max_chunks = (T + C - 1) // C + N
    t0 = torch.zeros(max_chunks, dtype=torch.int32, device=device)
    clen = torch.zeros(max_chunks, dtype=torch.int32, device=device)
    _rwkv7_chunk_meta_kernel[(max_chunks,)](
        cu,
        chunk_off,
        t0,
        clen,
        max_chunks,
        N,
        C=C,
        num_warps=1,
        num_stages=1,
    )
    entry = (cu, chunk_off, t0, clen, max_chunks, N)
    _CHUNK_META_CACHE.clear()
    _CHUNK_META_CACHE[key] = entry
    return entry


def _rwkv7_chunked_prefill(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None = None,
):
    if not HAS_TRITON or r.shape[-1] != 64 or v.shape[-1] != 64:
        return None
    T, H, K = r.shape
    V = v.shape[-1]
    C = _CHUNK_SCAN_C
    if cu_seqlens is not None:
        cu = cu_seqlens.to(dtype=torch.int32, device=r.device).contiguous()
        N = cu.numel() - 1
        if N <= 0:
            return None
        cu, chunk_off, t0, clen, max_chunks, N = _rwkv7_chunk_meta(
            cu, T, C, r.device
        )
        is_varlen = True
        nc_cap = max_chunks
        nc_arg = 0
    else:
        cu = chunk_off = t0 = clen = None
        N = 1
        is_varlen = False
        nc_cap = (T + C - 1) // C
        nc_arg = nc_cap
    init = initial_state
    if init is not None:
        if init.dtype != torch.float32:
            init = init.float()
        if not init.is_contiguous():
            init = init.contiguous()
        if init.shape != (N, H, K, V):
            return None
    wb, bend, glast, uc, os_, oc = _rwkv7_chunked_workspace(
        nc_cap, H, r.device
    )
    out = torch.empty((T, H, V), device=r.device, dtype=torch.float32)
    final_state = torch.empty(
        (N, H, K, V), device=r.device, dtype=torch.float32
    )
    dummy = final_state
    _rwkv7_chunk_prep_kernel[(nc_cap, H)](
        r,
        w,
        k,
        v,
        kk,
        a,
        wb,
        bend,
        glast,
        uc,
        os_,
        oc,
        chunk_off if is_varlen else dummy,
        t0 if is_varlen else dummy,
        clen if is_varlen else dummy,
        T,
        N,
        H=H,
        K=K,
        V=V,
        C=C,
        IS_VARLEN=is_varlen,
        num_warps=1,
        num_stages=1,
    )
    _rwkv7_chunk_apply_kernel[(H, N, 1)](
        wb,
        bend,
        glast,
        uc,
        os_,
        oc,
        v,
        out,
        init if init is not None else final_state,
        final_state,
        cu if is_varlen else dummy,
        chunk_off if is_varlen else dummy,
        T,
        nc_arg,
        N,
        H=H,
        K=K,
        V=V,
        C=C,
        BV=64,
        USE_INITIAL=init is not None,
        IS_VARLEN=is_varlen,
        num_warps=8,
        num_stages=1,
    )
    return out, final_state


# ---------------------------------------------------------------------------
# kk normalisation + k adjustment
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit(do_not_specialize=["num_rows", "num_heads", "head_dim"])
    def _rwkv7_kk_pre_kernel(
        k_ptr,
        a_ptr,
        kk_ptr,
        ka_ptr,
        k_out_ptr,
        kk_out_ptr,
        num_rows,
        num_heads,
        head_dim,
        eps,
        BLOCK: tl.constexpr,
        BLOCK_R: tl.constexpr,
        SIGMOID_A: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        row_mask = rows < num_rows
        offsets = tl.arange(0, BLOCK)
        mask = (offsets[None, :] < head_dim) & row_mask[:, None]
        head_idx = rows % num_heads
        row_offset = rows[:, None] * head_dim + offsets[None, :]
        head_offset = head_idx[:, None] * head_dim + offsets[None, :]
        k_val = tl.load(k_ptr + row_offset, mask=mask, other=0).to(tl.float32)
        a_val = tl.load(a_ptr + row_offset, mask=mask, other=0).to(tl.float32)
        if SIGMOID_A:
            a_val = (1.0 / (1.0 + tl.exp(-a_val))).to(tl.bfloat16).to(tl.float32)
        kk_val = tl.load(kk_ptr + head_offset, mask=mask, other=0).to(tl.float32)
        ka_val = tl.load(ka_ptr + head_offset, mask=mask, other=0).to(tl.float32)
        kk_raw = k_val * kk_val
        rstd = tl.rsqrt(tl.sum(kk_raw * kk_raw, axis=1) + eps)
        tl.store(
            k_out_ptr + row_offset,
            k_val * (1 + (a_val - 1) * ka_val),
            mask=mask,
        )
        tl.store(kk_out_ptr + row_offset, kk_raw * rstd[:, None], mask=mask)


def rwkv7_kk_pre(
    k: torch.Tensor,
    k_k: torch.Tensor,
    a: torch.Tensor,
    k_a: torch.Tensor,
    *,
    sigmoid_a: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _flag("RWKV7_USE_TRITON_KK_PRE", default=True):
        return None
    if (
        not _triton_ready(k)
        or k.ndim != 3
        or k.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or a.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not k.is_contiguous()
        or not a.is_contiguous()
        or k_k.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or k_a.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or k_k.shape != k_a.shape
        or k_k.ndim != 2
        or k.shape[1:] != k_k.shape
    ):
        return None
    head_dim = k.shape[2]
    block = triton.next_power_of_2(head_dim)
    if block > 1024:
        return None
    k_out = torch.empty(k.shape, device=k.device, dtype=torch.float32)
    kk_out = torch.empty(k.shape, device=k.device, dtype=torch.float32)
    num_rows = k.shape[0] * k.shape[1]
    try:
        block_r = int(os.environ.get("RWKV7_KKPRE_ROWS", "4"))
    except ValueError:
        block_r = 4
    if block_r not in (1, 2, 4, 8, 16, 32):
        block_r = 4
    _rwkv7_kk_pre_kernel[(triton.cdiv(num_rows, block_r),)](
        k,
        a,
        k_k.contiguous(),
        k_a.contiguous(),
        k_out,
        kk_out,
        num_rows,
        k.shape[1],
        head_dim,
        1e-12,
        BLOCK=block,
        BLOCK_R=block_r,
        SIGMOID_A=sigmoid_a,
        num_warps=4,
    )
    return k_out, kk_out


# ---------------------------------------------------------------------------
# Fused v = lerp(v_proj, v_first, sigmoid(v_raw))
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit(do_not_specialize=["numel"])
    def _rwkv7_v_sigmoid_lerp_kernel(
        v_raw_ptr,
        v_proj_ptr,
        v_first_ptr,
        out_ptr,
        numel,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        raw = tl.load(v_raw_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        sig = (1.0 / (1.0 + tl.exp(-raw))).to(tl.bfloat16).to(tl.float32)
        vp = tl.load(v_proj_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        vf = tl.load(v_first_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        out = vp + (vf - vp) * sig
        tl.store(out_ptr + offsets, out.to(tl.bfloat16), mask=mask)


def rwkv7_v_sigmoid_lerp(
    v_raw: torch.Tensor,
    v_proj: torch.Tensor,
    v_first: torch.Tensor,
) -> torch.Tensor | None:
    """Fused ``lerp(v_proj, v_first, sigmoid(v_raw))`` with bf16 rounding."""
    if not _flag("RWKV7_USE_FUSED_LORA", default=True) or not HAS_TRITON:
        return None
    if (
        v_raw.dtype != torch.bfloat16
        or v_proj.dtype != torch.bfloat16
        or v_first.dtype != torch.bfloat16
        or v_raw.shape != v_proj.shape
        or v_first.shape != v_proj.shape
        or not v_raw.is_contiguous()
        or not v_proj.is_contiguous()
        or not v_first.is_contiguous()
        or not v_raw.is_cuda
        or v_raw.numel() == 0
    ):
        return None
    out = torch.empty_like(v_proj)
    numel = v_proj.numel()
    block = 512
    _rwkv7_v_sigmoid_lerp_kernel[(triton.cdiv(numel, block),)](
        v_raw,
        v_proj,
        v_first,
        out,
        numel,
        BLOCK_SIZE=block,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Fused GroupNorm + r_k correction + gating epilogue
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=["num_rows", "num_heads", "head_dim", "head_v_dim"]
    )
    def _rwkv7_lnx_rkvres_xg_kernel(
        recurrent_output,
        r,
        k,
        v,
        r_k,
        weight,
        bias,
        g,
        out,
        num_rows,
        num_heads,
        head_dim,
        head_v_dim,
        eps,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        row_head = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        row_mask = row_head < num_rows
        head_idx = row_head % num_heads
        token_idx = row_head // num_heads
        k_offsets = tl.arange(0, BLOCK_K)
        v_offsets = tl.arange(0, BLOCK_V)
        mask_k = (k_offsets[None, :] < head_dim) & row_mask[:, None]
        mask_v = (v_offsets[None, :] < head_v_dim) & row_mask[:, None]
        key_base = row_head[:, None] * head_dim + k_offsets[None, :]
        value_base = row_head[:, None] * head_v_dim + v_offsets[None, :]
        gate_base = (
            (token_idx[:, None] * num_heads + head_idx[:, None]) * head_v_dim
            + v_offsets[None, :]
        )
        r_k_base = head_idx[:, None] * head_dim + k_offsets[None, :]
        affine_base = head_idx[:, None] * head_v_dim + v_offsets[None, :]
        x_vals = tl.load(
            recurrent_output + value_base, mask=mask_v, other=0
        ).to(tl.float32)
        mean = tl.sum(x_vals, axis=1) / head_v_dim
        centered = tl.where(mask_v, x_vals - mean[:, None], 0.0)
        var = tl.sum(centered * centered, axis=1) / head_v_dim
        rstd = tl.rsqrt(var + eps)
        r_vals = tl.load(r + key_base, mask=mask_k, other=0).to(tl.float32)
        k_vals = tl.load(k + key_base, mask=mask_k, other=0).to(tl.float32)
        r_k_vals = tl.load(r_k + r_k_base, mask=mask_k, other=0).to(tl.float32)
        correction_scale = tl.sum(r_vals * k_vals * r_k_vals, axis=1)
        v_vals = tl.load(v + value_base, mask=mask_v, other=0).to(tl.float32)
        weight_vals = tl.load(weight + affine_base, mask=mask_v, other=0).to(
            tl.float32
        )
        bias_vals = tl.load(bias + affine_base, mask=mask_v, other=0).to(
            tl.float32
        )
        g_vals = tl.load(g + gate_base, mask=mask_v, other=0).to(tl.float32)
        y = (
            centered * rstd[:, None] * weight_vals
            + bias_vals
            + correction_scale[:, None] * v_vals
        )
        tl.store(out + gate_base, y * g_vals, mask=mask_v)


def rwkv7_epilogue(
    recurrent_output: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor,
    eps: float,
    output_dtype: torch.dtype,
) -> torch.Tensor | None:
    if not _flag("RWKV7_USE_TRITON_EPILOGUE", default=True):
        return None
    if (
        not _triton_ready(recurrent_output)
        or recurrent_output.ndim != 3
        or recurrent_output.dtype != torch.float32
        or r.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or k.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or v.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not recurrent_output.is_contiguous()
        or not r.is_contiguous()
        or not k.is_contiguous()
        or not v.is_contiguous()
    ):
        return None
    num_tokens, num_heads, head_v_dim = recurrent_output.shape
    head_dim = r.shape[-1]
    if head_dim != 64 or head_v_dim != 64:
        return None
    if r.shape != (num_tokens, num_heads, head_dim) or k.shape != r.shape:
        return None
    if v.shape != recurrent_output.shape or r_k.shape != (num_heads, head_dim):
        return None
    local_value_dim = num_heads * head_v_dim
    if weight.shape != (local_value_dim,) or bias.shape != (local_value_dim,):
        return None
    if g.shape != (num_tokens, local_value_dim):
        return None
    r_k = r_k.float().contiguous()
    weight = weight.float().contiguous()
    bias = bias.float().contiguous()
    g = g.contiguous()
    out = torch.empty(
        (num_tokens, local_value_dim), device=g.device, dtype=output_dtype
    )
    num_rows = num_tokens * num_heads
    try:
        block_r = int(os.environ.get("RWKV7_EPILOGUE_ROWS", "4"))
    except ValueError:
        block_r = 4
    if block_r not in (1, 2, 4, 8, 16, 32):
        block_r = 4
    try:
        ep_warps = int(os.environ.get("RWKV7_EPILOGUE_WARPS", "4"))
    except ValueError:
        ep_warps = 4
    _rwkv7_lnx_rkvres_xg_kernel[(triton.cdiv(num_rows, block_r),)](
        recurrent_output,
        r,
        k,
        v,
        r_k,
        weight,
        bias,
        g,
        out,
        num_rows,
        num_heads,
        head_dim,
        head_v_dim,
        eps,
        BLOCK_K=64,
        BLOCK_V=64,
        BLOCK_R=block_r,
        num_warps=ep_warps,
    )
    return out


# ---------------------------------------------------------------------------
# Fused sqrelu activation (relu(x)^2)
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit(do_not_specialize=["numel"])
    def _rwkv7_sqrelu_kernel(
        x_ptr,
        out_ptr,
        numel,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        x_vals = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
        y_vals = tl.maximum(x_vals, 0.0)
        tl.store(out_ptr + offsets, y_vals * y_vals, mask=mask)


def rwkv7_sqrelu(x: torch.Tensor) -> torch.Tensor | None:
    """Fused ``relu(x).square()`` for contiguous bf16/fp16/fp32 tensors."""
    if not _flag("RWKV7_USE_TRITON_SQRELU", default=True):
        return None
    if (
        not _triton_ready(x)
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not x.is_contiguous()
    ):
        return None
    numel = x.numel()
    try:
        block = int(os.environ.get("RWKV7_SQRELU_BLOCK", "2048"))
    except ValueError:
        block = 2048
    if block not in (512, 1024, 2048, 4096, 8192):
        block = 2048
    try:
        warps = int(os.environ.get("RWKV7_SQRELU_WARPS", "4"))
    except ValueError:
        warps = 4
    out = torch.empty_like(x)
    _rwkv7_sqrelu_kernel[(triton.cdiv(numel, block),)](
        x,
        out,
        numel,
        BLOCK_SIZE=block,
        num_warps=warps,
    )
    return out


# ---------------------------------------------------------------------------
# Six-way token-shift mix
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit(do_not_specialize=["numel", "hidden_size"])
    def _rwkv7_mix6_kernel(
        x,
        delta,
        x_r,
        x_w,
        x_k,
        x_v,
        x_a,
        x_g,
        xr,
        xw,
        xk,
        xv,
        xa,
        xg,
        numel,
        hidden_size,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        cols = offsets % hidden_size
        x_vals = tl.load(x + offsets, mask=mask, other=0).to(tl.float32)
        delta_vals = tl.load(delta + offsets, mask=mask, other=0).to(tl.float32)
        x_r_vals = tl.load(x_r + cols, mask=mask, other=0).to(tl.float32)
        x_w_vals = tl.load(x_w + cols, mask=mask, other=0).to(tl.float32)
        x_k_vals = tl.load(x_k + cols, mask=mask, other=0).to(tl.float32)
        x_v_vals = tl.load(x_v + cols, mask=mask, other=0).to(tl.float32)
        x_a_vals = tl.load(x_a + cols, mask=mask, other=0).to(tl.float32)
        x_g_vals = tl.load(x_g + cols, mask=mask, other=0).to(tl.float32)
        tl.store(xr + offsets, x_vals + delta_vals * x_r_vals, mask=mask)
        tl.store(xw + offsets, x_vals + delta_vals * x_w_vals, mask=mask)
        tl.store(xk + offsets, x_vals + delta_vals * x_k_vals, mask=mask)
        tl.store(xv + offsets, x_vals + delta_vals * x_v_vals, mask=mask)
        tl.store(xa + offsets, x_vals + delta_vals * x_a_vals, mask=mask)
        tl.store(xg + offsets, x_vals + delta_vals * x_g_vals, mask=mask)


def _mix6_outputs(hidden: torch.Tensor):
    """Allocate the six mix outputs with the four LoRA inputs packed.

    The returned tuple keeps the historical order ``(xr, xw, xk, xv, xa,
    xg)``.  ``xw/xa/xv/xg`` are contiguous views into one ``[4, *hidden]``
    buffer laid out as ``(w, a, v, g)`` so the B>4 packed LoRA-A path can
    feed the GEMM without an extra ``torch.cat`` copy.  Callers that only read
    the projections are unaffected by the shared storage.
    """
    xr = torch.empty_like(hidden)
    xk = torch.empty_like(hidden)
    lora = torch.empty(
        (4, *hidden.shape), dtype=hidden.dtype, device=hidden.device
    )
    return [xr, lora[0], xk, lora[2], lora[1], lora[3]]


def rwkv7_mix6(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
):
    if not _flag("RWKV7_USE_TRITON_MIX6", default=True):
        return None
    if (
        not _triton_ready(hidden_states)
        or hidden_states.ndim != 2
        or hidden_states.shape != delta.shape
        or hidden_states.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or hidden_states.dtype != delta.dtype
        or not hidden_states.is_contiguous()
        or not delta.is_contiguous()
    ):
        return None
    numel = hidden_states.numel()
    hidden_size = hidden_states.shape[-1]
    out = _mix6_outputs(hidden_states)
    block_size = min(2048, triton.next_power_of_2(hidden_size))
    num_warps = 4 if block_size <= 1024 else 8
    _rwkv7_mix6_kernel[(triton.cdiv(numel, block_size),)](
        hidden_states,
        delta,
        x_r.contiguous(),
        x_w.contiguous(),
        x_k.contiguous(),
        x_v.contiguous(),
        x_a.contiguous(),
        x_g.contiguous(),
        *out,
        numel,
        hidden_size,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return tuple(out)


__all__ = [
    "HAS_TRITON",
    "rwkv7_decode_fused_available",
    "rwkv7_decode_shift_mix6",
    "rwkv7_decode_shift_mix_k",
    "rwkv7_epilogue",
    "rwkv7_kk_pre",
    "rwkv7_mix6",
    "rwkv7_recurrent_prefill",
    "rwkv7_recurrent_t1",
    "rwkv7_prefill_shift_store",
    "rwkv7_prefill_shift_mix6",
    "rwkv7_prefill_shift_mix_k",
    "rwkv7_recurrent_t1_cache",
    "rwkv7_sqrelu",
]


# ---------------------------------------------------------------------------
# Direct-cache T1 recurrent update (decode, no state gather/scatter)
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit
    def _rwkv7_recurrent_t1_cache_kernel(
        state_cache_ptr,
        slot_ids_ptr,
        has_initial_ptr,
        w_ptr,
        kk_ptr,
        a_ptr,
        k_ptr,
        v_ptr,
        r_ptr,
        out_reduce_ptr,
        block_stride,
        H: tl.constexpr,
        D: tl.constexpr,
        V: tl.constexpr,
        USE_INITIAL_MASK: tl.constexpr,
        USE_SIGMOID_W: tl.constexpr,
        USE_SIGMOID_A: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        slot = tl.load(slot_ids_ptr + batch_idx).to(tl.int64)
        state_base = (
            state_cache_ptr + slot * block_stride + head_idx * D * V
        )
        d_1d = tl.arange(0, D)
        d_rows = d_1d[:, None]
        v_offsets = tl.arange(0, V)
        state = tl.load(
            state_base + d_rows * V + v_offsets[None, :]
        ).to(tl.float32)
        if USE_INITIAL_MASK:
            has_init = (
                tl.load(has_initial_ptr + batch_idx).to(tl.int32) != 0
            )
            state = tl.where(has_init, state, 0.0)
        scalar_base = (batch_idx * H + head_idx) * D
        value_base = (batch_idx * H + head_idx) * V
        kk_val = tl.load(kk_ptr + scalar_base + d_1d).to(tl.float32)
        sa = tl.sum(state * (-kk_val[:, None]), axis=0)
        w_raw = tl.load(w_ptr + scalar_base + d_1d).to(tl.float32)
        if USE_SIGMOID_W:
            w_sig = (1.0 / (1.0 + tl.exp(-w_raw))).to(tl.bfloat16).to(tl.float32)
            w_raw = (-0.6065306597126334 * w_sig).to(tl.bfloat16).to(tl.float32)
        w_val = tl.exp(w_raw)
        a_val = tl.load(a_ptr + scalar_base + d_1d).to(tl.float32)
        if USE_SIGMOID_A:
            a_val = (1.0 / (1.0 + tl.exp(-a_val))).to(tl.bfloat16).to(tl.float32)
        k_val = tl.load(k_ptr + scalar_base + d_1d).to(tl.float32)
        r_val = tl.load(r_ptr + scalar_base + d_1d).to(tl.float32)
        value = tl.load(v_ptr + value_base + v_offsets).to(tl.float32)
        new_state = (
            w_val[:, None] * state
            + (kk_val * a_val)[:, None] * sa[None, :]
            + k_val[:, None] * value[None, :]
        )
        tl.store(
            state_base + d_rows * V + v_offsets[None, :],
            new_state,
        )
        tl.store(
            out_reduce_ptr + value_base + v_offsets,
            tl.sum(new_state * r_val[:, None], axis=0),
        )


def rwkv7_recurrent_t1_cache(
    state_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    w: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    has_initial: torch.Tensor | None = None,
    *,
    sigmoid_w: bool = False,
    sigmoid_a: bool = False,
) -> torch.Tensor | None:
    """T=1 update directly on persistent FP32 state cache rows.

    Returns the recurrent output ``[B, H, V]`` or None when unsupported.
    ``slot_ids`` must be non-negative (eager / private graph path).
    """
    if not _flag("RWKV7_USE_TRITON_T1_CACHE", default=True):
        return None
    if (
        not _triton_ready(state_cache)
        or state_cache.dtype != torch.float32
        or state_cache.ndim != 4
        or state_cache.shape[-2:] != (64, 64)
        or state_cache.stride(-1) != 1
        or state_cache.stride(-2) != 64
        or state_cache.stride(-3) != 64 * 64
        or slot_ids.ndim != 1
        or slot_ids.numel() == 0
        or slot_ids.device != state_cache.device
        or slot_ids.dtype not in (torch.int32, torch.int64)
        or not slot_ids.is_contiguous()
    ):
        return None
    other = (w, kk, a, k, v, r)
    if any(
        t.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not t.is_contiguous()
        or t.device != state_cache.device
        for t in other
    ):
        return None
    b = slot_ids.numel()
    h = state_cache.shape[1]
    vdim = state_cache.shape[3]
    if (
        w.shape != (b, h, 64)
        or kk.shape != (b, h, 64)
        or a.shape != (b, h, 64)
        or k.shape != (b, h, 64)
        or r.shape != (b, h, 64)
        or v.shape != (b, h, vdim)
    ):
        return None
    initial_mask = None
    if has_initial is not None:
        if (
            has_initial.ndim != 1
            or has_initial.numel() != b
            or has_initial.device != state_cache.device
            or not has_initial.is_contiguous()
            or has_initial.dtype
            not in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.int64)
        ):
            return None
        initial_mask = (
            has_initial
            if has_initial.dtype == torch.int8
            else has_initial.to(torch.int8).contiguous()
        )
    out = torch.empty((b, h, vdim), device=state_cache.device, dtype=torch.float32)
    _rwkv7_recurrent_t1_cache_kernel[(b, h)](
        state_cache,
        slot_ids,
        initial_mask if initial_mask is not None else slot_ids,
        w,
        kk,
        a,
        k,
        v,
        r,
        out,
        state_cache.stride(0),
        H=h,
        D=64,
        V=vdim,
        USE_INITIAL_MASK=initial_mask is not None,
        USE_SIGMOID_W=sigmoid_w,
        USE_SIGMOID_A=sigmoid_a,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Fused decode token-shift + mix (+ shift-state cache update)
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit(do_not_specialize=["numel", "hidden_size"])
    def _rwkv7_decode_shift_mix6_kernel(
        cache_ptr,
        slot_ids_ptr,
        has_initial_ptr,
        x_ptr,
        x_r_ptr,
        x_w_ptr,
        x_k_ptr,
        x_v_ptr,
        x_a_ptr,
        x_g_ptr,
        xr_ptr,
        xw_ptr,
        xk_ptr,
        xv_ptr,
        xa_ptr,
        xg_ptr,
        numel,
        hidden_size,
        cache_block_stride,
        BLOCK_SIZE: tl.constexpr,
        USE_INITIAL_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        rows = offsets // hidden_size
        cols = offsets % hidden_size
        slot = tl.load(slot_ids_ptr + rows, mask=mask, other=0).to(tl.int64)
        elem_ty = x_ptr.dtype.element_ty
        x_val = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
        cached = tl.load(
            cache_ptr + slot * cache_block_stride + cols, mask=mask, other=0
        ).to(tl.float32)
        if USE_INITIAL_MASK:
            has_init = (
                tl.load(has_initial_ptr + rows, mask=mask, other=1).to(tl.int32) != 0
            )
            cached = tl.where(has_init, cached, 0.0)
        delta = (cached - x_val).to(elem_ty).to(tl.float32)
        x_r = tl.load(x_r_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_w = tl.load(x_w_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_k = tl.load(x_k_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_v = tl.load(x_v_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_a = tl.load(x_a_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_g = tl.load(x_g_ptr + cols, mask=mask, other=0).to(tl.float32)
        tl.store(xr_ptr + offsets, x_val + delta * x_r, mask=mask)
        tl.store(xw_ptr + offsets, x_val + delta * x_w, mask=mask)
        tl.store(xk_ptr + offsets, x_val + delta * x_k, mask=mask)
        tl.store(xv_ptr + offsets, x_val + delta * x_v, mask=mask)
        tl.store(xa_ptr + offsets, x_val + delta * x_a, mask=mask)
        tl.store(xg_ptr + offsets, x_val + delta * x_g, mask=mask)
        tl.store(
            cache_ptr + slot * cache_block_stride + cols,
            x_val.to(elem_ty),
            mask=mask,
        )

    @triton.jit(do_not_specialize=["numel", "hidden_size"])
    def _rwkv7_decode_shift_mix_k_kernel(
        cache_ptr,
        slot_ids_ptr,
        has_initial_ptr,
        x_ptr,
        x_k_ptr,
        out_ptr,
        numel,
        hidden_size,
        cache_block_stride,
        BLOCK_SIZE: tl.constexpr,
        USE_INITIAL_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        rows = offsets // hidden_size
        cols = offsets % hidden_size
        slot = tl.load(slot_ids_ptr + rows, mask=mask, other=0).to(tl.int64)
        elem_ty = x_ptr.dtype.element_ty
        x_val = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
        cached = tl.load(
            cache_ptr + slot * cache_block_stride + cols, mask=mask, other=0
        ).to(tl.float32)
        if USE_INITIAL_MASK:
            has_init = (
                tl.load(has_initial_ptr + rows, mask=mask, other=1).to(tl.int32) != 0
            )
            cached = tl.where(has_init, cached, 0.0)
        delta = (cached - x_val).to(elem_ty).to(tl.float32)
        x_k = tl.load(x_k_ptr + cols, mask=mask, other=0).to(tl.float32)
        # Match eager PyTorch's two bf16 rounding steps: (delta * x_k), then + x.
        prod = (delta * x_k).to(elem_ty).to(tl.float32)
        tl.store(out_ptr + offsets, x_val + prod, mask=mask)
        tl.store(
            cache_ptr + slot * cache_block_stride + cols,
            x_val.to(elem_ty),
            mask=mask,
        )


def _shift_cache_ready(cache, slot_ids, hidden) -> bool:
    return bool(
        _triton_ready(hidden)
        and HAS_TRITON
        and cache.ndim == 2
        and cache.is_cuda
        and cache.dtype == hidden.dtype
        and hidden.ndim == 2
        and hidden.is_contiguous()
        and cache.stride(-1) == 1
        and cache.shape[1] == hidden.shape[1]
        and slot_ids.ndim == 1
        and slot_ids.numel() == hidden.shape[0]
        and slot_ids.device == hidden.device
        and slot_ids.dtype in (torch.int32, torch.int64)
        and slot_ids.is_contiguous()
        and hidden.shape[1] == cache.shape[1]
    )


def _decode_shift_block(hidden: torch.Tensor) -> tuple[int, int]:
    """Pick a decode-shift tile that keeps all 16 SMs busy.

    A 4096-wide hidden state at B=1 used to launch only two 2048-element
    programs, leaving most SMs idle.  512-element tiles (8 warps) are
    fastest on BI-V150 for the 13B TP1 decode shapes and still scale to
    batched decode; smaller hidden sizes/TP slices shrink the tile further
    to keep at least eight programs.
    """
    hidden_size = hidden.shape[-1]
    numel = hidden.numel()
    block = min(512, triton.next_power_of_2(hidden_size))
    while block > 64 and numel // block < 8:
        block //= 2
    return block, (8 if block >= 512 else 4)


def rwkv7_decode_shift_mix6(
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    hidden: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    has_initial: torch.Tensor | None = None,
):
    if not _flag("RWKV7_USE_TRITON_SHIFT_FUSION", default=True):
        return None
    if not _shift_cache_ready(cache, slot_ids, hidden):
        return None
    initial_mask = None
    if has_initial is not None:
        if (
            has_initial.ndim != 1
            or has_initial.numel() != hidden.shape[0]
            or has_initial.device != hidden.device
            or not has_initial.is_contiguous()
            or has_initial.dtype
            not in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.int64)
        ):
            return None
        initial_mask = (
            has_initial
            if has_initial.dtype == torch.int8
            else has_initial.to(torch.int8).contiguous()
        )
    numel = hidden.numel()
    hidden_size = hidden.shape[-1]
    outs = _mix6_outputs(hidden)
    block, num_warps = _decode_shift_block(hidden)
    _rwkv7_decode_shift_mix6_kernel[(triton.cdiv(numel, block),)](
        cache,
        slot_ids,
        initial_mask if initial_mask is not None else slot_ids,
        hidden,
        x_r.contiguous(),
        x_w.contiguous(),
        x_k.contiguous(),
        x_v.contiguous(),
        x_a.contiguous(),
        x_g.contiguous(),
        *outs,
        numel,
        hidden_size,
        cache.stride(0),
        BLOCK_SIZE=block,
        USE_INITIAL_MASK=initial_mask is not None,
        num_warps=num_warps,
    )
    return tuple(outs)


def rwkv7_decode_shift_mix_k(
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    hidden: torch.Tensor,
    x_k: torch.Tensor,
    has_initial: torch.Tensor | None = None,
):
    if not _flag("RWKV7_USE_TRITON_SHIFT_FUSION", default=True):
        return None
    if not _shift_cache_ready(cache, slot_ids, hidden):
        return None
    initial_mask = None
    if has_initial is not None:
        if (
            has_initial.ndim != 1
            or has_initial.numel() != hidden.shape[0]
            or has_initial.device != hidden.device
            or not has_initial.is_contiguous()
            or has_initial.dtype
            not in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.int64)
        ):
            return None
        initial_mask = (
            has_initial
            if has_initial.dtype == torch.int8
            else has_initial.to(torch.int8).contiguous()
        )
    numel = hidden.numel()
    hidden_size = hidden.shape[-1]
    out = torch.empty_like(hidden)
    block, num_warps = _decode_shift_block(hidden)
    _rwkv7_decode_shift_mix_k_kernel[(triton.cdiv(numel, block),)](
        cache,
        slot_ids,
        initial_mask if initial_mask is not None else slot_ids,
        hidden,
        x_k.contiguous(),
        out,
        numel,
        hidden_size,
        cache.stride(0),
        BLOCK_SIZE=block,
        USE_INITIAL_MASK=initial_mask is not None,
        num_warps=num_warps,
    )
    return out


def rwkv7_decode_fused_available(
    shift_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    hidden: torch.Tensor,
    recurrent_cache: torch.Tensor,
) -> bool:
    """Preflight for the fully fused decode path (shift/mix + direct T1)."""
    if not (
        _flag("RWKV7_USE_TRITON_SHIFT_FUSION", True)
        and _flag("RWKV7_USE_TRITON_T1_CACHE", True)
    ):
        return False
    if not _shift_cache_ready(shift_cache, slot_ids, hidden):
        return False
    return bool(
        HAS_TRITON
        and recurrent_cache.is_cuda
        and recurrent_cache.dtype == torch.float32
        and recurrent_cache.ndim == 4
        and recurrent_cache.shape[-2:] == (64, 64)
        and recurrent_cache.stride(-1) == 1
        and recurrent_cache.stride(-2) == 64
        and recurrent_cache.stride(-3) == 64 * 64
    )


# ---------------------------------------------------------------------------
# Fused varlen prefill token-shift + mix (+ shift-state cache read/write)
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit(do_not_specialize=["hidden_size"])
    def _rwkv7_prefill_shift_mix6_kernel(
        cache_ptr,
        slot_ids_ptr,
        x_ptr,
        cu_ptr,
        seq_ids_ptr,
        has_initial_ptr,
        x_r_ptr,
        x_w_ptr,
        x_k_ptr,
        x_v_ptr,
        x_a_ptr,
        x_g_ptr,
        xr_ptr,
        xw_ptr,
        xk_ptr,
        xv_ptr,
        xa_ptr,
        xg_ptr,
        hidden_size,
        cache_block_stride,
        BLOCK_SIZE: tl.constexpr,
    ):
        token_idx = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < hidden_size
        seq = tl.load(seq_ids_ptr + token_idx).to(tl.int64)
        first = tl.load(cu_ptr + seq).to(tl.int64)
        is_first = token_idx == first
        has_init = tl.load(has_initial_ptr + seq).to(tl.int32) != 0
        slot = tl.load(slot_ids_ptr + seq).to(tl.int64)
        elem_ty = x_ptr.dtype.element_ty
        x_val = tl.load(
            x_ptr + token_idx * hidden_size + cols, mask=mask, other=0
        ).to(tl.float32)
        cached = tl.load(
            cache_ptr + slot * cache_block_stride + cols, mask=mask, other=0
        ).to(tl.float32)
        prev = tl.load(
            x_ptr + (token_idx - 1) * hidden_size + cols,
            mask=mask & (token_idx > 0),
            other=0,
        ).to(tl.float32)
        init_val = tl.where(has_init, cached, 0.0)
        delta = tl.where(is_first, init_val - x_val, prev - x_val)
        delta = delta.to(elem_ty).to(tl.float32)
        x_r = tl.load(x_r_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_w = tl.load(x_w_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_k = tl.load(x_k_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_v = tl.load(x_v_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_a = tl.load(x_a_ptr + cols, mask=mask, other=0).to(tl.float32)
        x_g = tl.load(x_g_ptr + cols, mask=mask, other=0).to(tl.float32)
        base = token_idx * hidden_size + cols
        tl.store(xr_ptr + base, x_val + delta * x_r, mask=mask)
        tl.store(xw_ptr + base, x_val + delta * x_w, mask=mask)
        tl.store(xk_ptr + base, x_val + delta * x_k, mask=mask)
        tl.store(xv_ptr + base, x_val + delta * x_v, mask=mask)
        tl.store(xa_ptr + base, x_val + delta * x_a, mask=mask)
        tl.store(xg_ptr + base, x_val + delta * x_g, mask=mask)

    @triton.jit(do_not_specialize=["hidden_size"])
    def _rwkv7_prefill_shift_mix_k_kernel(
        cache_ptr,
        slot_ids_ptr,
        x_ptr,
        cu_ptr,
        seq_ids_ptr,
        has_initial_ptr,
        x_k_ptr,
        out_ptr,
        hidden_size,
        cache_block_stride,
        BLOCK_SIZE: tl.constexpr,
    ):
        token_idx = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < hidden_size
        seq = tl.load(seq_ids_ptr + token_idx).to(tl.int64)
        first = tl.load(cu_ptr + seq).to(tl.int64)
        is_first = token_idx == first
        has_init = tl.load(has_initial_ptr + seq).to(tl.int32) != 0
        slot = tl.load(slot_ids_ptr + seq).to(tl.int64)
        elem_ty = x_ptr.dtype.element_ty
        x_val = tl.load(
            x_ptr + token_idx * hidden_size + cols, mask=mask, other=0
        ).to(tl.float32)
        cached = tl.load(
            cache_ptr + slot * cache_block_stride + cols, mask=mask, other=0
        ).to(tl.float32)
        prev = tl.load(
            x_ptr + (token_idx - 1) * hidden_size + cols,
            mask=mask & (token_idx > 0),
            other=0,
        ).to(tl.float32)
        init_val = tl.where(has_init, cached, 0.0)
        delta = tl.where(is_first, init_val - x_val, prev - x_val)
        delta = delta.to(elem_ty).to(tl.float32)
        x_k = tl.load(x_k_ptr + cols, mask=mask, other=0).to(tl.float32)
        prod = (delta * x_k).to(elem_ty).to(tl.float32)
        base = token_idx * hidden_size + cols
        tl.store(out_ptr + base, x_val + prod, mask=mask)


def _prefill_shift_ready(cache, slot_ids, hidden, cu, seq_ids, has_initial) -> bool:
    return bool(
        _triton_ready(hidden)
        and HAS_TRITON
        and hidden.ndim == 2
        and hidden.is_contiguous()
        and hidden.shape[0] > 0
        and cache.ndim == 2
        and cache.is_cuda
        and cache.dtype == hidden.dtype
        and cache.stride(-1) == 1
        and cache.shape[1] == hidden.shape[1]
        and slot_ids.ndim == 1
        and slot_ids.device == hidden.device
        and slot_ids.dtype in (torch.int32, torch.int64)
        and slot_ids.is_contiguous()
        and cu.ndim == 1
        and cu.dtype == torch.int32
        and cu.device == hidden.device
        and cu.is_contiguous()
        and cu.numel() == slot_ids.numel() + 1
        and seq_ids.ndim == 1
        and seq_ids.dtype == torch.int32
        and seq_ids.device == hidden.device
        and seq_ids.is_contiguous()
        and seq_ids.numel() == hidden.shape[0]
        and has_initial.ndim == 1
        and has_initial.dtype == torch.int8
        and has_initial.device == hidden.device
        and has_initial.numel() == slot_ids.numel()
        and has_initial.is_contiguous()
    )


def rwkv7_prefill_shift_mix6(
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    hidden: torch.Tensor,
    cu: torch.Tensor,
    seq_ids: torch.Tensor,
    has_initial: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
):
    if not _flag("RWKV7_USE_TRITON_PREFILL_SHIFT", default=True):
        return None
    if not _prefill_shift_ready(
        cache, slot_ids, hidden, cu, seq_ids, has_initial
    ):
        return None
    hidden_size = hidden.shape[1]
    outs = [torch.empty_like(hidden) for _ in range(6)]
    block = triton.next_power_of_2(hidden_size)
    _rwkv7_prefill_shift_mix6_kernel[(hidden.shape[0],)](
        cache,
        slot_ids,
        hidden,
        cu,
        seq_ids,
        has_initial,
        x_r.contiguous(),
        x_w.contiguous(),
        x_k.contiguous(),
        x_v.contiguous(),
        x_a.contiguous(),
        x_g.contiguous(),
        *outs,
        hidden_size,
        cache.stride(0),
        BLOCK_SIZE=block,
        num_warps=8,
    )
    return tuple(outs)


def rwkv7_prefill_shift_mix_k(
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    hidden: torch.Tensor,
    cu: torch.Tensor,
    seq_ids: torch.Tensor,
    has_initial: torch.Tensor,
    x_k: torch.Tensor,
):
    if not _flag("RWKV7_USE_TRITON_PREFILL_SHIFT", default=True):
        return None
    if not _prefill_shift_ready(
        cache, slot_ids, hidden, cu, seq_ids, has_initial
    ):
        return None
    hidden_size = hidden.shape[1]
    out = torch.empty_like(hidden)
    block = triton.next_power_of_2(hidden_size)
    _rwkv7_prefill_shift_mix_k_kernel[(hidden.shape[0],)](
        cache,
        slot_ids,
        hidden,
        cu,
        seq_ids,
        has_initial,
        x_k.contiguous(),
        out,
        hidden_size,
        cache.stride(0),
        BLOCK_SIZE=block,
        num_warps=8,
    )
    return out


if HAS_TRITON:

    @triton.jit(do_not_specialize=["hidden_size"])
    def _rwkv7_prefill_shift_store_kernel(
        cache_ptr,
        slot_ids_ptr,
        x_ptr,
        cu_ptr,
        hidden_size,
        cache_block_stride,
        BLOCK_SIZE: tl.constexpr,
    ):
        seq = tl.program_id(0).to(tl.int64)
        token = tl.load(cu_ptr + seq + 1).to(tl.int64) - 1
        slot = tl.load(slot_ids_ptr + seq).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < hidden_size
        values = tl.load(
            x_ptr + token * hidden_size + cols, mask=mask, other=0
        )
        tl.store(
            cache_ptr + slot * cache_block_stride + cols,
            values,
            mask=mask,
        )


def rwkv7_prefill_shift_store(
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    hidden: torch.Tensor,
    cu: torch.Tensor,
) -> bool:
    """Write the last token of each packed prefill sequence into shift cache."""
    if not _flag("RWKV7_USE_TRITON_PREFILL_SHIFT", default=True):
        return False
    if not (
        _triton_ready(hidden)
        and HAS_TRITON
        and hidden.ndim == 2
        and hidden.is_contiguous()
        and hidden.shape[0] > 0
        and cache.ndim == 2
        and cache.is_cuda
        and cache.dtype == hidden.dtype
        and cache.stride(-1) == 1
        and cache.shape[1] == hidden.shape[1]
        and slot_ids.ndim == 1
        and slot_ids.device == hidden.device
        and slot_ids.dtype in (torch.int32, torch.int64)
        and slot_ids.is_contiguous()
        and cu.ndim == 1
        and cu.dtype == torch.int32
        and cu.device == hidden.device
        and cu.is_contiguous()
        and cu.numel() == slot_ids.numel() + 1
    ):
        return False
    hidden_size = hidden.shape[1]
    block = triton.next_power_of_2(hidden_size)
    _rwkv7_prefill_shift_store_kernel[(slot_ids.numel(),)](
        cache,
        slot_ids,
        hidden,
        cu,
        hidden_size,
        cache.stride(0),
        BLOCK_SIZE=block,
        num_warps=8,
    )
    return True

# ---------------------------------------------------------------------------
# Fully fused decode state step: kk_pre + T1 recurrent + epilogue
# ---------------------------------------------------------------------------
#
# For the 13B TP1 decode shapes (head_dim = head_v_dim = 64) one Triton program
# per (batch, head) already owns the whole state block, the raw k/a/w rows,
# the r/v vectors and the gating row.  Fusing kk normalization, the recurrent
# update and the GroupNorm+correction+gate epilogue removes two kernels and a
# 16 KB fp32 round trip per layer per step.  The arithmetic mirrors the three
# separate kernels operation by operation, so results stay bit-identical.

if HAS_TRITON:

    @triton.jit
    def _rwkv7_decode_t1_epilogue_cache_kernel(
        state_cache_ptr,
        slot_ids_ptr,
        has_initial_ptr,
        w_ptr,
        a_ptr,
        k_ptr,
        kk_ptr,
        ka_ptr,
        v_ptr,
        r_ptr,
        g_ptr,
        r_k_ptr,
        norm_w_ptr,
        norm_b_ptr,
        out_ptr,
        block_stride,
        eps_norm,
        H: tl.constexpr,
        D: tl.constexpr,
        V: tl.constexpr,
        USE_INITIAL_MASK: tl.constexpr,
        USE_SIGMOID_W: tl.constexpr,
        USE_SIGMOID_A: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        slot = tl.load(slot_ids_ptr + batch_idx).to(tl.int64)
        state_base = (
            state_cache_ptr + slot * block_stride + head_idx * D * V
        )
        d_1d = tl.arange(0, D)
        d_rows = d_1d[:, None]
        v_offsets = tl.arange(0, V)
        state = tl.load(
            state_base + d_rows * V + v_offsets[None, :]
        ).to(tl.float32)
        if USE_INITIAL_MASK:
            has_init = (
                tl.load(has_initial_ptr + batch_idx).to(tl.int32) != 0
            )
            state = tl.where(has_init, state, 0.0)
        scalar_base = (batch_idx * H + head_idx) * D
        value_base = (batch_idx * H + head_idx) * V
        head_base = head_idx * D

        k_raw = tl.load(k_ptr + scalar_base + d_1d).to(tl.float32)
        kk_k = tl.load(kk_ptr + head_base + d_1d).to(tl.float32)
        ka = tl.load(ka_ptr + head_base + d_1d).to(tl.float32)
        kk_raw = k_raw * kk_k
        rstd_kk = tl.rsqrt(tl.sum(kk_raw * kk_raw, axis=0) + 1e-12)
        kk_val = kk_raw * rstd_kk

        a_val = tl.load(a_ptr + scalar_base + d_1d).to(tl.float32)
        if USE_SIGMOID_A:
            a_val = (1.0 / (1.0 + tl.exp(-a_val))).to(tl.bfloat16).to(tl.float32)
        k_val = k_raw * (1.0 + (a_val - 1.0) * ka)

        w_val = tl.load(w_ptr + scalar_base + d_1d).to(tl.float32)
        if USE_SIGMOID_W:
            w_sig = (1.0 / (1.0 + tl.exp(-w_val))).to(tl.bfloat16).to(tl.float32)
            w_val = (-0.6065306597126334 * w_sig).to(tl.bfloat16).to(tl.float32)
        w_val = tl.exp(w_val)

        r_val = tl.load(r_ptr + scalar_base + d_1d).to(tl.float32)
        value = tl.load(v_ptr + value_base + v_offsets).to(tl.float32)
        sa = tl.sum(state * (-kk_val[:, None]), axis=0)
        new_state = (
            w_val[:, None] * state
            + (kk_val * a_val)[:, None] * sa[None, :]
            + k_val[:, None] * value[None, :]
        )
        tl.store(
            state_base + d_rows * V + v_offsets[None, :],
            new_state,
        )
        out_vec = tl.sum(new_state * r_val[:, None], axis=0)

        # Epilogue: GroupNorm over the V outputs of this head + r_k correction
        # + gating, matching _rwkv7_lnx_rkvres_xg_kernel.
        mean = tl.sum(out_vec, axis=0) / V
        centered = out_vec - mean
        var = tl.sum(centered * centered, axis=0) / V
        rstd = tl.rsqrt(var + eps_norm)
        rk = tl.load(r_k_ptr + head_base + d_1d).to(tl.float32)
        corr = tl.sum(r_val * k_val * rk, axis=0)
        affine_base = head_idx * V
        wv = tl.load(norm_w_ptr + affine_base + v_offsets).to(tl.float32)
        bv = tl.load(norm_b_ptr + affine_base + v_offsets).to(tl.float32)
        gv = tl.load(g_ptr + value_base + v_offsets).to(tl.float32)
        y = centered * rstd * wv + bv + corr * value
        tl.store(
            out_ptr + value_base + v_offsets,
            (y * gv).to(tl.bfloat16),
        )


def rwkv7_decode_t1_epilogue_cache(
    state_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    w: torch.Tensor,
    k_raw: torch.Tensor,
    a: torch.Tensor,
    k_k: torch.Tensor,
    k_a: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    g: torch.Tensor,
    r_k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    has_initial: torch.Tensor | None = None,
    *,
    sigmoid_w: bool = False,
    sigmoid_a: bool = False,
) -> torch.Tensor | None:
    """Fused kk_pre + T1 recurrent cache update + epilogue for decode.

    Returns the epilogue output ``[B, H*V]`` in bf16 (the input to o_proj) or
    None when unsupported.
    """
    if not _flag("RWKV7_USE_FUSED_STATE", default=True):
        return None
    if (
        not _triton_ready(state_cache)
        or state_cache.dtype != torch.float32
        or state_cache.ndim != 4
        or state_cache.shape[-2:] != (64, 64)
        or state_cache.stride(-1) != 1
        or state_cache.stride(-2) != 64
        or state_cache.stride(-3) != 64 * 64
        or slot_ids.ndim != 1
        or slot_ids.numel() == 0
        or slot_ids.device != state_cache.device
        or slot_ids.dtype not in (torch.int32, torch.int64)
        or not slot_ids.is_contiguous()
    ):
        return None
    b = slot_ids.numel()
    h = state_cache.shape[1]
    vdim = state_cache.shape[3]
    if h <= 0 or vdim != 64:
        return None
    other = (w, k_raw, a, v, r, g)
    if any(
        t.dtype != torch.bfloat16
        or not t.is_contiguous()
        or t.device != state_cache.device
        for t in other
    ):
        return None
    if (
        w.shape != (b, h, 64)
        or k_raw.shape != (b, h, 64)
        or a.shape != (b, h, 64)
        or r.shape != (b, h, 64)
        or v.shape != (b, h, vdim)
        or g.shape != (b, h * vdim)
    ):
        return None
    if k_k.shape != (h, 64) or k_a.shape != (h, 64):
        return None
    if k_k.dtype not in (torch.bfloat16, torch.float32) or k_a.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        return None
    if not k_k.is_contiguous() or not k_a.is_contiguous():
        return None
    if r_k.shape != (h, 64) or r_k.dtype != torch.float32 or not r_k.is_contiguous():
        return None
    if (
        norm_weight.shape != (h * vdim,)
        or norm_bias.shape != (h * vdim,)
        or norm_weight.dtype != torch.float32
        or norm_bias.dtype != torch.float32
        or not norm_weight.is_contiguous()
        or not norm_bias.is_contiguous()
    ):
        return None
    initial_mask = None
    if has_initial is not None:
        if (
            has_initial.ndim != 1
            or has_initial.numel() != b
            or has_initial.device != state_cache.device
            or not has_initial.is_contiguous()
            or has_initial.dtype
            not in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.int64)
        ):
            return None
        initial_mask = (
            has_initial
            if has_initial.dtype == torch.int8
            else has_initial.to(torch.int8).contiguous()
        )
    out = torch.empty(
        (b, h * vdim), device=state_cache.device, dtype=torch.bfloat16
    )
    _rwkv7_decode_t1_epilogue_cache_kernel[(b, h)](
        state_cache,
        slot_ids,
        initial_mask if initial_mask is not None else slot_ids,
        w,
        a,
        k_raw,
        k_k,
        k_a,
        v,
        r,
        g,
        r_k,
        norm_weight,
        norm_bias,
        out,
        state_cache.stride(0),
        float(eps),
        H=h,
        D=64,
        V=vdim,
        USE_INITIAL_MASK=initial_mask is not None,
        USE_SIGMOID_W=sigmoid_w,
        USE_SIGMOID_A=sigmoid_a,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Fused decode LayerNorm + token-shift mix (attention) and
# residual-add + LayerNorm + token-shift mix (FFN)
# ---------------------------------------------------------------------------
#
# A decode step used to launch torch LayerNorm, a token-shift kernel and a
# residual add separately per sub-block.  These kernels fuse them into one
# program per batch row (one row of 4096 elements for 13B TP1), reproducing the
# eager bf16 rounding points: the LayerNorm output is rounded to bf16 before
# the shift/mix math, the cached shift state is read/updated in place, and the
# FFN shift kernel keeps its two bf16 rounding steps for ``delta * x_k``.
# They fall back to the separate ops for non-bf16, oversized hidden sizes or
# unsupported tensors.

if HAS_TRITON:

    @triton.jit
    def _rwkv7_ln_leaf_lane(p):
        """Map a reduction-tree leaf position to PyTorch's logical lane.

        PyTorch's vectorized LayerNorm reduces 256 partially reduced lanes
        (4 warps of 64 threads, vec_size=4) with a shuffle tree.  That tree is
        equivalent to a balanced pairwise combine over the lanes in
        bit-reversed order within each warp and across warps.  Loading the
        row in this order lets the explicit balanced combine below reproduce
        the exact rounding order of the reference kernel.
        """
        w0 = (p >> 7) & 1
        w1 = (p >> 6) & 1
        lane = (
            ((p & 1) << 5)
            | (((p >> 1) & 1) << 4)
            | (((p >> 2) & 1) << 3)
            | (((p >> 3) & 1) << 2)
            | (((p >> 4) & 1) << 1)
            | ((p >> 5) & 1)
        )
        return w1 * 128 + w0 * 64 + lane

    @triton.jit
    def _rwkv7_ln_exact_finalize(
        mean_l, s2_l, scratch_ptr, row,
        J: tl.constexpr, H: tl.constexpr, eps,
    ):
        """Bit-exact Welford combine tree and rstd for PyTorch LayerNorm.

        ``mean_l``/``s2_l`` hold the per-lane online Welford partials in
        reduction-tree leaf order.  Levels 0-3 are combined directly; the
        remaining 16 partials round-trip through a tiny per-row scratch buffer
        so the compiler resets the layout before the final levels (without the
        round-trip Triton replicates the whole tree in every thread, which is
        much slower).  The combine order and FMA/rounding points match
        PyTorch's ``vectorized_layer_norm_kernel`` for equal-count groups.
        """
        lm, rm = tl.split(tl.reshape(mean_l, [128, 2]))
        mean_l = 0.5 * rm + 0.5 * lm
        ls, rs = tl.split(tl.reshape(s2_l, [128, 2]))
        d = lm - rm
        s2_l = (rs + ls) + (d * d) * (J * 0.5)

        lm, rm = tl.split(tl.reshape(mean_l, [64, 2]))
        mean_l = 0.5 * rm + 0.5 * lm
        ls, rs = tl.split(tl.reshape(s2_l, [64, 2]))
        d = lm - rm
        s2_l = (rs + ls) + (d * d) * (J * 1.0)

        lm, rm = tl.split(tl.reshape(mean_l, [32, 2]))
        mean_l = 0.5 * rm + 0.5 * lm
        ls, rs = tl.split(tl.reshape(s2_l, [32, 2]))
        d = lm - rm
        s2_l = (rs + ls) + (d * d) * (J * 2.0)

        lm, rm = tl.split(tl.reshape(mean_l, [16, 2]))
        mean_l = 0.5 * rm + 0.5 * lm
        ls, rs = tl.split(tl.reshape(s2_l, [16, 2]))
        d = lm - rm
        s2_l = (rs + ls) + (d * d) * (J * 4.0)

        q = tl.arange(0, 16)
        sb = scratch_ptr + row * 32
        tl.store(sb + q, mean_l)
        tl.store(sb + 16 + q, s2_l)
        # Make the scratch round-trip visible to all warps of the CTA.
        tl.debug_barrier()
        mean_l = tl.load(sb + q)
        s2_l = tl.load(sb + 16 + q)

        lm, rm = tl.split(tl.reshape(mean_l, [8, 2]))
        mean_l = 0.5 * rm + 0.5 * lm
        ls, rs = tl.split(tl.reshape(s2_l, [8, 2]))
        d = lm - rm
        s2_l = (rs + ls) + (d * d) * (J * 8.0)

        lm, rm = tl.split(tl.reshape(mean_l, [4, 2]))
        mean_l = 0.5 * rm + 0.5 * lm
        ls, rs = tl.split(tl.reshape(s2_l, [4, 2]))
        d = lm - rm
        s2_l = (rs + ls) + (d * d) * (J * 16.0)

        lm, rm = tl.split(tl.reshape(mean_l, [2, 2]))
        mean_l = 0.5 * rm + 0.5 * lm
        ls, rs = tl.split(tl.reshape(s2_l, [2, 2]))
        d = lm - rm
        s2_l = (rs + ls) + (d * d) * (J * 32.0)

        lm, rm = tl.split(tl.reshape(mean_l, [1, 2]))
        mean_l = 0.5 * rm + 0.5 * lm
        ls, rs = tl.split(tl.reshape(s2_l, [1, 2]))
        d = lm - rm
        s2_l = (rs + ls) + (d * d) * (J * 64.0)

        mean_s = tl.reshape(mean_l, [1])
        var = tl.reshape(s2_l, [1]) * (1.0 / H)
        rstd_s = libdevice.rsqrt(var + eps)
        return mean_s, rstd_s

    @triton.jit
    def _rwkv7_decode_ln_shift_mix6_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        cache_ptr,
        slot_ids_ptr,
        has_initial_ptr,
        xr_p_ptr,
        xw_p_ptr,
        xk_p_ptr,
        xv_p_ptr,
        xa_p_ptr,
        xg_p_ptr,
        outr_ptr,
        outw_ptr,
        outk_ptr,
        outv_ptr,
        outa_ptr,
        outg_ptr,
        scratch_ptr,
        hidden_size,
        cache_block_stride,
        eps,
        BLOCK: tl.constexpr,
        USE_INITIAL_MASK: tl.constexpr,
        WELFORD: tl.constexpr,
        J: tl.constexpr,
        H_CONST: tl.constexpr,
        RECIPS: tl.constexpr,
    ):
        row = tl.program_id(0)
        slot = tl.load(slot_ids_ptr + row).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < hidden_size
        base = row * hidden_size
        if WELFORD:
            p = tl.arange(0, 256)
            t = _rwkv7_ln_leaf_lane(p)
            mean_l = tl.zeros([256], dtype=tl.float32)
            s2_l = tl.zeros([256], dtype=tl.float32)
            for jj in tl.static_range(J):
                idx = 4 * t + (jj // 4) * 1024 + (jj % 4)
                val = tl.load(x_ptr + base + idx).to(tl.float32)
                delta = val - mean_l
                new_mean = tl.fma(delta, RECIPS[jj], mean_l)
                s2_l = tl.fma(delta, val - new_mean, s2_l)
                mean_l = new_mean
            mean, rstd = _rwkv7_ln_exact_finalize(
                mean_l, s2_l, scratch_ptr, row, J, H_CONST, eps
            )
            x = tl.load(
                x_ptr + base + cols, mask=mask, other=0.0
            ).to(tl.float32)
            gamma = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            beta = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = gamma * (rstd * (x - mean)) + beta
        else:
            x = tl.load(
                x_ptr + base + cols, mask=mask, other=0.0
            ).to(tl.float32)
            inv_n = 1.0 / hidden_size
            mean = tl.sum(x, axis=0) * inv_n
            centered = tl.where(mask, x - mean, 0.0)
            var = tl.sum(centered * centered, axis=0) * inv_n
            rstd = tl.rsqrt(var + eps)
            gamma = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            beta = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = (centered * rstd) * gamma + beta
        y_bf = y.to(tl.bfloat16).to(tl.float32)
        cached = tl.load(
            cache_ptr + slot * cache_block_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if USE_INITIAL_MASK:
            has_init = tl.load(has_initial_ptr + row).to(tl.int32) != 0
            cached = tl.where(has_init, cached, 0.0)
        delta = (cached - y_bf).to(tl.bfloat16).to(tl.float32)
        xr_p = tl.load(xr_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xw_p = tl.load(xw_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xk_p = tl.load(xk_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xv_p = tl.load(xv_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xa_p = tl.load(xa_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xg_p = tl.load(xg_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            outr_ptr + base + cols,
            (y_bf + delta * xr_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outw_ptr + base + cols,
            (y_bf + delta * xw_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outk_ptr + base + cols,
            (y_bf + delta * xk_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outv_ptr + base + cols,
            (y_bf + delta * xv_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outa_ptr + base + cols,
            (y_bf + delta * xa_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outg_ptr + base + cols,
            (y_bf + delta * xg_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            cache_ptr + slot * cache_block_stride + cols,
            y_bf.to(tl.bfloat16),
            mask=mask,
        )

    @triton.jit
    def _rwkv7_decode_add_ln_shift_mix_k_kernel(
        res_ptr,
        attn_ptr,
        w_ptr,
        b_ptr,
        cache_ptr,
        slot_ids_ptr,
        has_initial_ptr,
        xk_p_ptr,
        out_mixed_ptr,
        out_hidden_ptr,
        scratch_ptr,
        hidden_size,
        cache_block_stride,
        eps,
        BLOCK: tl.constexpr,
        USE_INITIAL_MASK: tl.constexpr,
        WELFORD: tl.constexpr,
        J: tl.constexpr,
        H_CONST: tl.constexpr,
        RECIPS: tl.constexpr,
    ):
        row = tl.program_id(0)
        slot = tl.load(slot_ids_ptr + row).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < hidden_size
        base = row * hidden_size
        if WELFORD:
            p = tl.arange(0, 256)
            t = _rwkv7_ln_leaf_lane(p)
            mean_l = tl.zeros([256], dtype=tl.float32)
            s2_l = tl.zeros([256], dtype=tl.float32)
            for jj in tl.static_range(J):
                idx = 4 * t + (jj // 4) * 1024 + (jj % 4)
                res = tl.load(res_ptr + base + idx).to(tl.float32)
                attn = tl.load(attn_ptr + base + idx).to(tl.float32)
                hm_bf = (res + attn).to(tl.bfloat16)
                tl.store(out_hidden_ptr + base + idx, hm_bf)
                val = hm_bf.to(tl.float32)
                delta = val - mean_l
                new_mean = tl.fma(delta, RECIPS[jj], mean_l)
                s2_l = tl.fma(delta, val - new_mean, s2_l)
                mean_l = new_mean
            mean, rstd = _rwkv7_ln_exact_finalize(
                mean_l, s2_l, scratch_ptr, row, J, H_CONST, eps
            )
            x = tl.load(
                out_hidden_ptr + base + cols, mask=mask, other=0.0
            ).to(tl.float32)
            gamma = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            beta = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = gamma * (rstd * (x - mean)) + beta
        else:
            res = tl.load(res_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            attn = tl.load(attn_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            hm_bf = (res + attn).to(tl.bfloat16)
            tl.store(out_hidden_ptr + base + cols, hm_bf, mask=mask)
            x = hm_bf.to(tl.float32)
            inv_n = 1.0 / hidden_size
            mean = tl.sum(x, axis=0) * inv_n
            centered = tl.where(mask, x - mean, 0.0)
            var = tl.sum(centered * centered, axis=0) * inv_n
            rstd = tl.rsqrt(var + eps)
            gamma = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            beta = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = (centered * rstd) * gamma + beta
        y_bf = y.to(tl.bfloat16).to(tl.float32)
        cached = tl.load(
            cache_ptr + slot * cache_block_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if USE_INITIAL_MASK:
            has_init = tl.load(has_initial_ptr + row).to(tl.int32) != 0
            cached = tl.where(has_init, cached, 0.0)
        delta = (cached - y_bf).to(tl.bfloat16).to(tl.float32)
        xk_p = tl.load(xk_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        prod = (delta * xk_p).to(tl.bfloat16).to(tl.float32)
        mixed = (y_bf + prod).to(tl.bfloat16)
        tl.store(out_mixed_ptr + base + cols, mixed, mask=mask)
        tl.store(
            cache_ptr + slot * cache_block_stride + cols,
            y_bf.to(tl.bfloat16),
            mask=mask,
        )

    @triton.jit
    def _rwkv7_decode_add_ln_shift_mix6_kernel(
        residual_a_ptr,
        residual_b_ptr,
        w_ptr,
        b_ptr,
        cache_ptr,
        slot_ids_ptr,
        has_initial_ptr,
        xr_p_ptr,
        xw_p_ptr,
        xk_p_ptr,
        xv_p_ptr,
        xa_p_ptr,
        xg_p_ptr,
        out_res_ptr,
        outr_ptr,
        outw_ptr,
        outk_ptr,
        outv_ptr,
        outa_ptr,
        outg_ptr,
        scratch_ptr,
        hidden_size,
        cache_block_stride,
        eps,
        BLOCK: tl.constexpr,
        USE_INITIAL_MASK: tl.constexpr,
        J: tl.constexpr,
        H_CONST: tl.constexpr,
        RECIPS: tl.constexpr,
    ):
        # Cross-layer fusion: hidden = bf16(residual_a + residual_b) is both
        # stored (it is the next residual) and fed to the exact LayerNorm and
        # token-shift mix.  The bf16 rounding point of the add matches the
        # separate PyTorch add, so the output is bitwise identical.
        row = tl.program_id(0)
        slot = tl.load(slot_ids_ptr + row).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < hidden_size
        base = row * hidden_size
        p = tl.arange(0, 256)
        t = _rwkv7_ln_leaf_lane(p)
        mean_l = tl.zeros([256], dtype=tl.float32)
        s2_l = tl.zeros([256], dtype=tl.float32)
        for jj in tl.static_range(J):
            idx = 4 * t + (jj // 4) * 1024 + (jj % 4)
            a = tl.load(residual_a_ptr + base + idx).to(tl.float32)
            b = tl.load(residual_b_ptr + base + idx).to(tl.float32)
            val = (a + b).to(tl.bfloat16).to(tl.float32)
            delta = val - mean_l
            new_mean = tl.fma(delta, RECIPS[jj], mean_l)
            s2_l = tl.fma(delta, val - new_mean, s2_l)
            mean_l = new_mean
        mean, rstd = _rwkv7_ln_exact_finalize(
            mean_l, s2_l, scratch_ptr, row, J, H_CONST, eps
        )
        a = tl.load(
            residual_a_ptr + base + cols, mask=mask, other=0.0
        ).to(tl.float32)
        b = tl.load(
            residual_b_ptr + base + cols, mask=mask, other=0.0
        ).to(tl.float32)
        x_bf = (a + b).to(tl.bfloat16)
        tl.store(out_res_ptr + base + cols, x_bf, mask=mask)
        x = x_bf.to(tl.float32)
        gamma = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        beta = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = gamma * (rstd * (x - mean)) + beta
        y_bf = y.to(tl.bfloat16).to(tl.float32)
        cached = tl.load(
            cache_ptr + slot * cache_block_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if USE_INITIAL_MASK:
            has_init = tl.load(has_initial_ptr + row).to(tl.int32) != 0
            cached = tl.where(has_init, cached, 0.0)
        delta = (cached - y_bf).to(tl.bfloat16).to(tl.float32)
        xr_p = tl.load(xr_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xw_p = tl.load(xw_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xk_p = tl.load(xk_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xv_p = tl.load(xv_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xa_p = tl.load(xa_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xg_p = tl.load(xg_p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            outr_ptr + base + cols,
            (y_bf + delta * xr_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outw_ptr + base + cols,
            (y_bf + delta * xw_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outk_ptr + base + cols,
            (y_bf + delta * xk_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outv_ptr + base + cols,
            (y_bf + delta * xv_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outa_ptr + base + cols,
            (y_bf + delta * xa_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            outg_ptr + base + cols,
            (y_bf + delta * xg_p).to(tl.bfloat16),
            mask=mask,
        )
        tl.store(
            cache_ptr + slot * cache_block_stride + cols,
            y_bf.to(tl.bfloat16),
            mask=mask,
        )

    @triton.jit
    def _rwkv7_decode_add_ln_exact_kernel(
        residual_a_ptr,
        residual_b_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        scratch_ptr,
        hidden_size,
        eps,
        BLOCK: tl.constexpr,
        J: tl.constexpr,
        H_CONST: tl.constexpr,
        RECIPS: tl.constexpr,
    ):
        # Final FFN residual add fused into the model LayerNorm: the added
        # value is rounded to bf16 before the exact Welford pass, matching a
        # separate bf16 add followed by nn.LayerNorm.
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < hidden_size
        base = row * hidden_size
        p = tl.arange(0, 256)
        t = _rwkv7_ln_leaf_lane(p)
        mean_l = tl.zeros([256], dtype=tl.float32)
        s2_l = tl.zeros([256], dtype=tl.float32)
        for jj in tl.static_range(J):
            idx = 4 * t + (jj // 4) * 1024 + (jj % 4)
            a = tl.load(residual_a_ptr + base + idx).to(tl.float32)
            b = tl.load(residual_b_ptr + base + idx).to(tl.float32)
            val = (a + b).to(tl.bfloat16).to(tl.float32)
            delta = val - mean_l
            new_mean = tl.fma(delta, RECIPS[jj], mean_l)
            s2_l = tl.fma(delta, val - new_mean, s2_l)
            mean_l = new_mean
        mean, rstd = _rwkv7_ln_exact_finalize(
            mean_l, s2_l, scratch_ptr, row, J, H_CONST, eps
        )
        a = tl.load(
            residual_a_ptr + base + cols, mask=mask, other=0.0
        ).to(tl.float32)
        b = tl.load(
            residual_b_ptr + base + cols, mask=mask, other=0.0
        ).to(tl.float32)
        x = (a + b).to(tl.bfloat16).to(tl.float32)
        gamma = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        beta = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = gamma * (rstd * (x - mean)) + beta
        tl.store(out_ptr + base + cols, y.to(tl.bfloat16), mask=mask)

def _fused_norm_ready(norm_weight, norm_bias, hidden: torch.Tensor) -> bool:
    return bool(
        norm_weight is not None
        and norm_bias is not None
        and norm_weight.ndim == 1
        and norm_bias.ndim == 1
        and norm_weight.shape[0] == hidden.shape[1]
        and norm_bias.shape[0] == hidden.shape[1]
        and norm_weight.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and norm_bias.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and norm_weight.is_contiguous()
        and norm_bias.is_contiguous()
        and norm_weight.device == hidden.device
        and norm_bias.device == hidden.device
    )


def _fused_initial_mask(has_initial, b: int, device: torch.device):
    """Return (valid, int8 contiguous mask or None)."""
    if has_initial is None:
        return True, None
    if (
        has_initial.ndim != 1
        or has_initial.numel() != b
        or has_initial.device != device
        or not has_initial.is_contiguous()
        or has_initial.dtype
        not in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.int64)
    ):
        return False, None
    if has_initial.dtype == torch.int8:
        return True, has_initial
    return True, has_initial.to(torch.int8).contiguous()


def rwkv7_decode_ln_shift_mix6(
    hidden: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    has_initial: torch.Tensor | None = None,
):
    """Fused attn_norm + decode shift/mix6 + shift-cache update."""
    if not HAS_TRITON:
        return None
    if (
        hidden.ndim != 2
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or not hidden.is_cuda
        or hidden.shape[0] <= 0
    ):
        return None
    hidden_size = hidden.shape[1]
    if hidden_size <= 0 or hidden_size > 4096:
        return None
    use_fused, exact = _ln_shift_mode(hidden_size)
    if not use_fused:
        return None
    if not _shift_cache_ready(cache, slot_ids, hidden):
        return None
    if not _fused_norm_ready(norm_weight, norm_bias, hidden):
        return None
    if exact:
        # PyTorch's vectorized LayerNorm fast path is only taken for aligned
        # bf16 inputs/parameters with a matching dtype; otherwise fall back to
        # the reference path so the result can never differ.
        if (
            norm_weight.dtype != torch.bfloat16
            or norm_bias.dtype != torch.bfloat16
            or hidden.data_ptr() % 8 != 0
            or norm_weight.data_ptr() % 8 != 0
            or norm_bias.data_ptr() % 8 != 0
        ):
            return None
    params = (x_r, x_w, x_k, x_v, x_a, x_g)
    if any(
        p.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not p.is_contiguous()
        or p.numel() != hidden_size
        or p.device != hidden.device
        for p in params
    ):
        return None
    valid, initial_mask = _fused_initial_mask(has_initial, hidden.shape[0], hidden.device)
    if not valid:
        return None
    block = triton.next_power_of_2(hidden_size)
    if exact:
        welford = True
        j = hidden_size // 256
        h_const = hidden_size
        recips = _LN_SHIFT_RECIPS[j]
        scratch = torch.empty(
            (hidden.shape[0], 32), dtype=torch.float32, device=hidden.device
        )
        # 8 warps keep the shift/epilogue loads and stores at 8 elements per
        # thread; the CTA barrier before the scratch reload keeps the Welford
        # combine order independent of the warp count.
        num_warps = 8
    else:
        welford = False
        j = 1
        h_const = 1
        recips = ()
        scratch = hidden
        num_warps = 8 if block >= 2048 else 4
    outs = _mix6_outputs(hidden)
    _rwkv7_decode_ln_shift_mix6_kernel[(hidden.shape[0],)](
        hidden,
        norm_weight,
        norm_bias,
        cache,
        slot_ids,
        initial_mask if initial_mask is not None else slot_ids,
        x_r, x_w, x_k, x_v, x_a, x_g,
        *outs,
        scratch,
        hidden_size,
        cache.stride(0),
        float(eps),
        BLOCK=block,
        USE_INITIAL_MASK=initial_mask is not None,
        WELFORD=welford,
        J=j,
        H_CONST=h_const,
        RECIPS=recips,
        num_warps=num_warps,
    )
    return tuple(outs)


def rwkv7_decode_add_ln_shift_mix_k(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    x_k: torch.Tensor,
    has_initial: torch.Tensor | None = None,
):
    """Fused residual add + ffn_norm + decode shift/mix_k + cache update.

    Returns ``(hidden_mid, mixed)``.
    """
    if not HAS_TRITON:
        return None
    if (
        residual.ndim != 2
        or residual.dtype != torch.bfloat16
        or not residual.is_contiguous()
        or not residual.is_cuda
        or residual.shape[0] <= 0
    ):
        return None
    if attn_out.shape != residual.shape or attn_out.dtype != torch.bfloat16 or not attn_out.is_contiguous():
        return None
    hidden_size = residual.shape[1]
    if hidden_size <= 0 or hidden_size > 4096:
        return None
    use_fused, exact = _ln_shift_mode(hidden_size)
    if not use_fused:
        return None
    if not _shift_cache_ready(cache, slot_ids, residual):
        return None
    if not _fused_norm_ready(norm_weight, norm_bias, residual):
        return None
    if exact:
        if (
            norm_weight.dtype != torch.bfloat16
            or norm_bias.dtype != torch.bfloat16
            or residual.data_ptr() % 8 != 0
            or attn_out.data_ptr() % 8 != 0
            or norm_weight.data_ptr() % 8 != 0
            or norm_bias.data_ptr() % 8 != 0
        ):
            return None
    if (
        x_k.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not x_k.is_contiguous()
        or x_k.numel() != hidden_size
        or x_k.device != residual.device
    ):
        return None
    valid, initial_mask = _fused_initial_mask(has_initial, residual.shape[0], residual.device)
    if not valid:
        return None
    block = triton.next_power_of_2(hidden_size)
    if exact:
        welford = True
        j = hidden_size // 256
        h_const = hidden_size
        recips = _LN_SHIFT_RECIPS[j]
        scratch = torch.empty(
            (residual.shape[0], 32), dtype=torch.float32, device=residual.device
        )
        # 8 warps keep the shift/epilogue loads and stores at 8 elements per
        # thread; the CTA barrier before the scratch reload keeps the Welford
        # combine order independent of the warp count.
        num_warps = 8
    else:
        welford = False
        j = 1
        h_const = 1
        recips = ()
        scratch = residual
        num_warps = 8 if block >= 2048 else 4
    hidden_mid = torch.empty_like(residual)
    mixed = torch.empty_like(residual)
    _rwkv7_decode_add_ln_shift_mix_k_kernel[(residual.shape[0],)](
        residual,
        attn_out,
        norm_weight,
        norm_bias,
        cache,
        slot_ids,
        initial_mask if initial_mask is not None else slot_ids,
        x_k,
        mixed,
        hidden_mid,
        scratch,
        hidden_size,
        cache.stride(0),
        float(eps),
        BLOCK=block,
        USE_INITIAL_MASK=initial_mask is not None,
        WELFORD=welford,
        J=j,
        H_CONST=h_const,
        RECIPS=recips,
        num_warps=num_warps,
    )
    return hidden_mid, mixed


def rwkv7_decode_add_ln_shift_mix6(
    residual_a: torch.Tensor,
    residual_b: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    has_initial: torch.Tensor | None = None,
):
    """Fused residual add + attn_norm + decode shift/mix6 + cache update.

    Returns ``(residual, (mix_r, mix_w, mix_k, mix_v, mix_a, mix_g))`` where
    ``residual`` is the bf16-rounded ``residual_a + residual_b`` row tensor.
    """
    if not HAS_TRITON:
        return None
    if (
        residual_a.ndim != 2
        or residual_a.dtype != torch.bfloat16
        or not residual_a.is_contiguous()
        or not residual_a.is_cuda
        or residual_a.shape[0] <= 0
    ):
        return None
    if (
        residual_b.shape != residual_a.shape
        or residual_b.dtype != torch.bfloat16
        or not residual_b.is_contiguous()
        or residual_b.device != residual_a.device
    ):
        return None
    hidden_size = residual_a.shape[1]
    if hidden_size <= 0 or hidden_size > 4096:
        return None
    use_fused, exact = _ln_shift_mode(hidden_size)
    if not (use_fused and exact):
        return None
    if not _shift_cache_ready(cache, slot_ids, residual_a):
        return None
    if not _fused_norm_ready(norm_weight, norm_bias, residual_a):
        return None
    if (
        norm_weight.dtype != torch.bfloat16
        or norm_bias.dtype != torch.bfloat16
        or residual_a.data_ptr() % 8 != 0
        or residual_b.data_ptr() % 8 != 0
        or norm_weight.data_ptr() % 8 != 0
        or norm_bias.data_ptr() % 8 != 0
    ):
        return None
    params = (x_r, x_w, x_k, x_v, x_a, x_g)
    if any(
        p.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not p.is_contiguous()
        or p.numel() != hidden_size
        or p.device != residual_a.device
        for p in params
    ):
        return None
    valid, initial_mask = _fused_initial_mask(
        has_initial, residual_a.shape[0], residual_a.device
    )
    if not valid:
        return None
    block = triton.next_power_of_2(hidden_size)
    j = hidden_size // 256
    scratch = torch.empty(
        (residual_a.shape[0], 32), dtype=torch.float32, device=residual_a.device
    )
    out_res = torch.empty_like(residual_a)
    outs = [torch.empty_like(residual_a) for _ in range(6)]
    _rwkv7_decode_add_ln_shift_mix6_kernel[(residual_a.shape[0],)](
        residual_a,
        residual_b,
        norm_weight,
        norm_bias,
        cache,
        slot_ids,
        initial_mask if initial_mask is not None else slot_ids,
        x_r,
        x_w,
        x_k,
        x_v,
        x_a,
        x_g,
        out_res,
        *outs,
        scratch,
        hidden_size,
        cache.stride(0),
        float(eps),
        BLOCK=block,
        USE_INITIAL_MASK=initial_mask is not None,
        J=j,
        H_CONST=hidden_size,
        RECIPS=_LN_SHIFT_RECIPS[j],
        num_warps=8,
    )
    return out_res, tuple(outs)


def rwkv7_decode_add_ln_exact(
    residual_a: torch.Tensor,
    residual_b: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
):
    """Fused bf16 residual add + exact LayerNorm (model final norm)."""
    if not HAS_TRITON:
        return None
    if (
        residual_a.ndim != 2
        or residual_a.dtype != torch.bfloat16
        or not residual_a.is_contiguous()
        or not residual_a.is_cuda
        or residual_a.shape[0] <= 0
    ):
        return None
    if (
        residual_b.shape != residual_a.shape
        or residual_b.dtype != torch.bfloat16
        or not residual_b.is_contiguous()
        or residual_b.device != residual_a.device
    ):
        return None
    hidden_size = residual_a.shape[1]
    if hidden_size <= 0 or hidden_size > 4096:
        return None
    use_fused, exact = _ln_shift_mode(hidden_size)
    if not (use_fused and exact):
        return None
    if not _fused_norm_ready(norm_weight, norm_bias, residual_a):
        return None
    if (
        norm_weight.dtype != torch.bfloat16
        or norm_bias.dtype != torch.bfloat16
        or residual_a.data_ptr() % 8 != 0
        or residual_b.data_ptr() % 8 != 0
        or norm_weight.data_ptr() % 8 != 0
        or norm_bias.data_ptr() % 8 != 0
    ):
        return None
    block = triton.next_power_of_2(hidden_size)
    j = hidden_size // 256
    scratch = torch.empty(
        (residual_a.shape[0], 32), dtype=torch.float32, device=residual_a.device
    )
    out = torch.empty_like(residual_a)
    _rwkv7_decode_add_ln_exact_kernel[(residual_a.shape[0],)](
        residual_a,
        residual_b,
        norm_weight,
        norm_bias,
        out,
        scratch,
        hidden_size,
        float(eps),
        BLOCK=block,
        J=j,
        H_CONST=hidden_size,
        RECIPS=_LN_SHIFT_RECIPS[j],
        num_warps=8,
    )
    return out


# ---------------------------------------------------------------------------
# Fused decode LoRA (w/a/v/g) for TP=1 bf16
# ---------------------------------------------------------------------------
#
# The four RWKV7 LoRA branches are tiny GEMVs (hidden -> 192/192/128/384 and
# back to value_dim) that are latency-bound when issued separately: the vendor
# backend runs the first stage through a split-K GEMM plus an fp32 merge kernel
# and adds the second-stage bias with separate elementwise/copy kernels.
#
# Two Triton kernels batch all four branches into one launch each:
#   * A4: one program per output row (896 rows for XiaoKe), full-K dot product
#     with ``BB`` batch lanes sharing the weight row; folds tanh/sigmoid.
#   * B4: one program per (branch, value tile); row-major weight rows with a
#     BK=64 reduction; folds bias, sigmoid, the w decay scale and the v
#     sigmoid+lerp epilogue.
#
# The bf16 rounding points follow the eager PyTorch path step by step: every
# GEMV result is rounded to bf16 before its activation, each activation result
# is rounded to bf16, and ``torch.lerp`` is evaluated in fp32 from bf16 inputs.
# Only bf16 tensors, TP=1 weights and decode-sized batches are accepted; the
# caller falls back to the original path otherwise.

LOG_DECAY_SCALE_T = -0.6065306597126334


if HAS_TRITON:

    @triton.jit
    def _rwkv7_lora_a_tile(
        x_ptr,
        w_ptr,
        out_ptr,
        n,
        B,
        N: tl.constexpr,
        K: tl.constexpr,
        BB: tl.constexpr,
        BK: tl.constexpr,
        ACT: tl.constexpr,
    ):
        b_off = tl.arange(0, BB)
        bmask = b_off < B
        k_off = tl.arange(0, BK)
        acc = tl.zeros((BB,), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kmask = k0 + k_off < K
            wv = tl.load(
                w_ptr + n * K + k0 + k_off, mask=kmask, other=0.0
            ).to(tl.float32)
            xv = tl.load(
                x_ptr
                + b_off[:, None] * K
                + (k0 + k_off)[None, :],
                mask=bmask[:, None] & kmask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(wv[None, :] * xv, axis=1)
        val = acc.to(tl.bfloat16).to(tl.float32)
        if ACT == 1:
            val = 2.0 / (1.0 + tl.exp(-2.0 * val)) - 1.0
        elif ACT == 2:
            val = 1.0 / (1.0 + tl.exp(-val))
        tl.store(
            out_ptr + b_off * N + n, val.to(tl.bfloat16), mask=bmask
        )

    @triton.jit
    def _rwkv7_lora_a4_kernel(
        xw_ptr,
        xa_ptr,
        xv_ptr,
        xg_ptr,
        ww_ptr,
        wa_ptr,
        wv_ptr,
        wg_ptr,
        ow_ptr,
        oa_ptr,
        ov_ptr,
        og_ptr,
        B,
        K: tl.constexpr,
        NW: tl.constexpr,
        NA: tl.constexpr,
        NV: tl.constexpr,
        NG: tl.constexpr,
        BB: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid < NW:
            _rwkv7_lora_a_tile(
                xw_ptr, ww_ptr, ow_ptr, pid, B, NW, K, BB, BK, 1
            )
        elif pid < NW + NA:
            _rwkv7_lora_a_tile(
                xa_ptr, wa_ptr, oa_ptr, pid - NW, B, NA, K, BB, BK, 0
            )
        elif pid < NW + NA + NV:
            _rwkv7_lora_a_tile(
                xv_ptr, wv_ptr, ov_ptr, pid - NW - NA, B, NV, K, BB, BK, 0
            )
        else:
            _rwkv7_lora_a_tile(
                xg_ptr, wg_ptr, og_ptr, pid - NW - NA - NV, B, NG, K, BB, BK, 2
            )

    @triton.jit
    def _rwkv7_lora_b4_tile(
        x_ptr, w_ptr, bias_ptr, out_ptr, v_proj_ptr, v_first_ptr, scale,
        n_rows,
        N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        MODE: tl.constexpr,
    ):
        k_off = tl.arange(0, BK)
        acc = tl.zeros((BN,), dtype=tl.float32)
        for k0 in range(0, K, BK):
            wv = tl.load(
                w_ptr + n_rows[:, None] * K + (k0 + k_off)[None, :]
            ).to(tl.float32)
            xv = tl.load(x_ptr + k0 + k_off).to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)
        if MODE != 2:
            acc += tl.load(bias_ptr + n_rows).to(tl.float32)
        val = acc.to(tl.bfloat16).to(tl.float32)
        if MODE == 0:
            sig = 1.0 / (1.0 + tl.exp(-val))
            sig = sig.to(tl.bfloat16).to(tl.float32)
            out = (scale * sig).to(tl.bfloat16)
        elif MODE == 1:
            out = (1.0 / (1.0 + tl.exp(-val))).to(tl.bfloat16)
        elif MODE == 3:
            sig = 1.0 / (1.0 + tl.exp(-val))
            sig = sig.to(tl.bfloat16).to(tl.float32)
            vp = tl.load(v_proj_ptr + n_rows).to(tl.float32)
            vf = tl.load(v_first_ptr + n_rows).to(tl.float32)
            out = (vp + (vf - vp) * sig).to(tl.bfloat16)
        else:
            out = val.to(tl.bfloat16)
        tl.store(out_ptr + n_rows, out)

    @triton.jit
    def _rwkv7_lora_b4_kernel(
        xw_ptr, xa_ptr, xv_ptr, xg_ptr,
        wb_ptr, wbias_ptr, ab_ptr, abias_ptr, vb_ptr, vbias_ptr, gb_ptr,
        ow_ptr, oa_ptr, ov_ptr, og_ptr,
        v_proj_ptr, v_first_ptr, scale,
        N: tl.constexpr, RW: tl.constexpr, RA: tl.constexpr, RV: tl.constexpr,
        RG: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        branch = tl.program_id(0)
        tile = tl.program_id(1)
        n_rows = tile * BN + tl.arange(0, BN)
        if branch == 0:
            _rwkv7_lora_b4_tile(
                xw_ptr, wb_ptr, wbias_ptr, ow_ptr, v_proj_ptr, v_first_ptr,
                scale, n_rows, N, RW, BN, BK, 0,
            )
        elif branch == 1:
            _rwkv7_lora_b4_tile(
                xa_ptr, ab_ptr, abias_ptr, oa_ptr, v_proj_ptr, v_first_ptr,
                scale, n_rows, N, RA, BN, BK, 1,
            )
        elif branch == 2:
            _rwkv7_lora_b4_tile(
                xv_ptr, vb_ptr, vbias_ptr, ov_ptr, v_proj_ptr, v_first_ptr,
                scale, n_rows, N, RV, BN, BK, 3,
            )
        else:
            _rwkv7_lora_b4_tile(
                xg_ptr, gb_ptr, gb_ptr, og_ptr, v_proj_ptr, v_first_ptr,
                scale, n_rows, N, RG, BN, BK, 2,
            )

def _lora_plan(bsz: int):
    """Pick (BB, BK) for decode batch sizes; None when unsupported."""
    if bsz <= 0 or bsz > 16:
        return None
    bb = triton.next_power_of_2(bsz)
    if bb <= 4:
        bk = 1024
    elif bb <= 8:
        bk = 512
    else:
        bk = 256
    return bb, bk


def rwkv7_lora_a4(
    xw: torch.Tensor,
    xa: torch.Tensor,
    xv: torch.Tensor,
    xg: torch.Tensor,
    ww: torch.Tensor,
    wa: torch.Tensor,
    wv: torch.Tensor,
    wg: torch.Tensor,
    *,
    bn: int | None = None,
    bk: int | None = None,
    num_warps: int | None = None,
):
    """Batched first-stage LoRA projections (hidden -> ranks) in one launch."""
    if not _flag("RWKV7_USE_FUSED_LORA", default=True) or not HAS_TRITON:
        return None
    xs = (xw, xa, xv, xg)
    ws = (ww, wa, wv, wg)
    if any(t.dtype != torch.bfloat16 for t in (*xs, *ws)):
        return None
    if any(not t.is_cuda or not t.is_contiguous() for t in (*xs, *ws)):
        return None
    if xw.ndim != 2 or any(t.shape != xw.shape for t in xs):
        return None
    bsz, k = xw.shape
    ranks = tuple(w.shape[0] for w in ws)
    if any(w.ndim != 2 or w.shape[1] != k for w in ws):
        return None
    if any(w.shape[0] <= 0 for w in ws):
        return None
    plan = _lora_plan(bsz)
    if plan is None:
        return None
    bb, default_bk = plan
    if bk is not None:
        default_bk = bk
    if num_warps is None:
        num_warps = 4
    nw, na, nv, ng = ranks
    outs = [
        torch.empty((bsz, n), device=xw.device, dtype=torch.bfloat16)
        for n in ranks
    ]
    _rwkv7_lora_a4_kernel[(nw + na + nv + ng,)](
        xw, xa, xv, xg, ww, wa, wv, wg, *outs,
        bsz,
        K=k,
        NW=nw, NA=na, NV=nv, NG=ng,
        BB=bb, BK=default_bk,
        num_warps=num_warps,
    )
    return tuple(outs)


def rwkv7_lora_b4(
    wh: torch.Tensor,
    ah: torch.Tensor,
    vh: torch.Tensor,
    gh: torch.Tensor,
    ww: torch.Tensor,
    wb: torch.Tensor,
    wbias: torch.Tensor,
    wa: torch.Tensor,
    ab: torch.Tensor,
    abias: torch.Tensor,
    wv: torch.Tensor,
    vb: torch.Tensor,
    vbias: torch.Tensor,
    wg: torch.Tensor,
    gb: torch.Tensor,
    v_proj: torch.Tensor,
    v_first: torch.Tensor,
    *,
    scale: float = LOG_DECAY_SCALE_T,
    bn: int | None = None,
    bk: int | None = None,
    num_warps: int | None = None,
):
    """Fused second-stage LoRA projections (decode B=1) with folded epilogues."""
    if not _flag("RWKV7_USE_FUSED_LORA", default=True) or not HAS_TRITON:
        return None
    hs = (wh, ah, vh, gh)
    bs = (wb, ab, vb, gb)
    biases = (wbias, abias, vbias)
    if any(
        t.dtype != torch.bfloat16
        for t in (*hs, *bs, *biases, v_proj, v_first)
    ):
        return None
    if any(
        not t.is_cuda or not t.is_contiguous()
        for t in (*hs, *bs, *biases, v_proj, v_first)
    ):
        return None
    if wh.ndim != 2 or wh.shape[0] != 1:
        return None
    ranks = (wb.shape[1], ab.shape[1], vb.shape[1], gb.shape[1])
    if any(h.shape != (1, r) for h, r in zip(hs, ranks)):
        return None
    if any(w.ndim != 2 for w in bs):
        return None
    n = wb.shape[0]
    if any(w.shape[0] != n for w in bs):
        return None
    if any(b.shape != (n,) for b in biases):
        return None
    if v_proj.shape != (1, n) or v_first.shape != (1, n):
        return None
    if bn is None:
        bn = 4
    if bk is None:
        bk = 32
    if num_warps is None:
        num_warps = 1
    if n % bn != 0 or any(r % bk != 0 for r in ranks):
        return None
    outs = [
        torch.empty((1, n), device=wh.device, dtype=torch.bfloat16)
        for _ in range(4)
    ]
    _rwkv7_lora_b4_kernel[(4, n // bn)](
        wh, ah, vh, gh,
        wb, wbias, ab, abias, vb, vbias, gb,
        *outs,
        v_proj, v_first,
        1.0 * scale,
        N=n,
        RW=ranks[0], RA=ranks[1], RV=ranks[2], RG=ranks[3],
        BN=bn, BK=bk,
        num_warps=num_warps,
    )
    return tuple(outs)

def rwkv7_lora_decode(
    xw: torch.Tensor,
    xa: torch.Tensor,
    xv: torch.Tensor,
    xg: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    w_bias: torch.Tensor,
    a_a: torch.Tensor,
    a_b: torch.Tensor,
    a_bias: torch.Tensor,
    v_a: torch.Tensor,
    v_b: torch.Tensor,
    v_bias: torch.Tensor,
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    v_proj: torch.Tensor,
    v_first: torch.Tensor,
    *,
    scale: float = LOG_DECAY_SCALE_T,
):
    """Full fused w/a/v/g LoRA chain for decode (two Triton launches)."""
    phi = rwkv7_lora_a4(xw, xa, xv, xg, w_a, a_a, v_a, g_a)
    if phi is None:
        return None
    return rwkv7_lora_b4(
        phi[0], phi[1], phi[2], phi[3],
        w_a, w_b, w_bias, a_a, a_b, a_bias, v_a, v_b, v_bias, g_a, g_b,
        v_proj, v_first,
        scale=scale,
    )


# ---------------------------------------------------------------------------
# Large-batch (B > RWKV7_FUSED_LORA_MAX_BATCH) LoRA activation / epilogue
# ---------------------------------------------------------------------------
#
# For decode batches above the A4/B4 fast-path gate the vendor LoRA GEMMs are
# kept, but the surrounding PyTorch elementwise chain (tanh on the w branch,
# sigmoid on the g branch, then sigmoid w/a, sigmoid+lerp v, and the decay
# scale multiply) is folded into two elementwise Triton launches instead of
# seven.  The bf16 rounding points follow the eager PyTorch ops exactly:
# tanh/sigmoid results are rounded to bf16 before the scale multiply and the
# lerp, and libdevice exp/tanh match torch's bf16 kernel outputs bit-for-bit.

if HAS_TRITON:

    @triton.jit(do_not_specialize=["n_w", "n_g"])
    def _rwkv7_lora_act_wg_kernel(
        w_in_ptr,
        g_in_ptr,
        w_out_ptr,
        g_out_ptr,
        n_w,
        n_g,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mw = offs < n_w
        w = tl.load(w_in_ptr + offs, mask=mw, other=0.0).to(tl.float32)
        tl.store(w_out_ptr + offs, libdevice.tanh(w).to(tl.bfloat16), mask=mw)
        mg = offs < n_g
        g = tl.load(g_in_ptr + offs, mask=mg, other=0.0).to(tl.float32)
        sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
        tl.store(g_out_ptr + offs, sig.to(tl.bfloat16), mask=mg)

    @triton.jit(do_not_specialize=["n_w", "n_v"])
    def _rwkv7_lora_epilogue_wav_kernel(
        w_in_ptr,
        a_in_ptr,
        v_in_ptr,
        vproj_ptr,
        vfirst_ptr,
        w_out_ptr,
        a_out_ptr,
        v_out_ptr,
        n_w,
        n_v,
        scale,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mw = offs < n_w
        w = tl.load(w_in_ptr + offs, mask=mw, other=0.0).to(tl.float32)
        sig_w = tl.div_rn(1.0, 1.0 + libdevice.exp(-w))
        sig_w = sig_w.to(tl.bfloat16).to(tl.float32)
        tl.store(w_out_ptr + offs, (sig_w * scale).to(tl.bfloat16), mask=mw)
        a = tl.load(a_in_ptr + offs, mask=mw, other=0.0).to(tl.float32)
        sig_a = tl.div_rn(1.0, 1.0 + libdevice.exp(-a))
        tl.store(a_out_ptr + offs, sig_a.to(tl.bfloat16), mask=mw)
        mv = offs < n_v
        v = tl.load(v_in_ptr + offs, mask=mv, other=0.0).to(tl.float32)
        sig_v = tl.div_rn(1.0, 1.0 + libdevice.exp(-v))
        sig_v = sig_v.to(tl.bfloat16).to(tl.float32)
        vp = tl.load(vproj_ptr + offs, mask=mv, other=0.0).to(tl.float32)
        vf = tl.load(vfirst_ptr + offs, mask=mv, other=0.0).to(tl.float32)
        tl.store(
            v_out_ptr + offs, (vp + (vf - vp) * sig_v).to(tl.bfloat16), mask=mv
        )


def rwkv7_lora_act_wg(
    w_h: torch.Tensor,
    g_h: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused ``tanh(w_h)`` + ``sigmoid(g_h)`` for the large-batch LoRA path."""
    if not _flag("RWKV7_USE_FUSED_LORA", default=True) or not HAS_TRITON:
        return None
    if (
        w_h.dtype != torch.bfloat16
        or g_h.dtype != torch.bfloat16
        or not w_h.is_contiguous()
        or not g_h.is_contiguous()
        or not w_h.is_cuda
        or not g_h.is_cuda
        or w_h.numel() == 0
        or g_h.numel() == 0
    ):
        return None
    n_w = w_h.numel()
    n_g = g_h.numel()
    block = 1024
    w_out = torch.empty_like(w_h)
    g_out = torch.empty_like(g_h)
    _rwkv7_lora_act_wg_kernel[(triton.cdiv(max(n_w, n_g), block),)](
        w_h,
        g_h,
        w_out,
        g_out,
        n_w,
        n_g,
        BLOCK=block,
        num_warps=4,
    )
    return w_out, g_out


def rwkv7_lora_epilogue_wav(
    w_raw: torch.Tensor,
    a_raw: torch.Tensor,
    v_raw: torch.Tensor,
    v_proj: torch.Tensor,
    v_first: torch.Tensor,
    *,
    scale: float = LOG_DECAY_SCALE_T,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fused w/a/v LoRA epilogue for the large-batch decode path.

    Replaces ``scale * sigmoid(w)``, ``sigmoid(a)`` and
    ``lerp(v_proj, v_first, sigmoid(v))`` with one launch while preserving the
    bf16 rounding points of the eager PyTorch ops.
    """
    if not _flag("RWKV7_USE_FUSED_LORA", default=True) or not HAS_TRITON:
        return None
    tensors = (w_raw, a_raw, v_raw, v_proj, v_first)
    if (
        any(
            t.dtype != torch.bfloat16 or not t.is_contiguous() or not t.is_cuda
            for t in tensors
        )
        or w_raw.shape != a_raw.shape
        or v_raw.shape != v_proj.shape
        or v_proj.shape != v_first.shape
        or w_raw.numel() == 0
        or v_raw.numel() == 0
    ):
        return None
    n_w = w_raw.numel()
    n_v = v_raw.numel()
    block = 1024
    w_out = torch.empty_like(w_raw)
    a_out = torch.empty_like(a_raw)
    v_out = torch.empty_like(v_raw)
    _rwkv7_lora_epilogue_wav_kernel[(triton.cdiv(max(n_w, n_v), block),)](
        w_raw,
        a_raw,
        v_raw,
        v_proj,
        v_first,
        w_out,
        a_out,
        v_out,
        n_w,
        n_v,
        float(scale),
        BLOCK=block,
        num_warps=4,
    )
    return w_out, a_out, v_out


# ---------------------------------------------------------------------------
# Packed first-stage LoRA projection for large decode batches
# ---------------------------------------------------------------------------
#
# The four LoRA-A projections read four token-shifted inputs xw/xa/xv/xg but
# share the hidden dimension.  Calling them separately issues four small
# split-K GEMVs/GEMs per layer (plus their partial merges in the torch GEMM
# path).  For B > 4 the caller packs the four weights as
# ``W_cat = cat([W_w, W_a, W_v, W_g], dim=0)`` once and stacks the inputs row
# wise as ``X_cat = cat([xw, xa, xv, xg], dim=0)``; one
# ``X_cat @ W_cat.T`` GEMM then produces all four rank outputs (with discarded
# cross blocks).  The bf16 GEMM output is [4*B, sum(ranks)]; this kernel
# extracts the four diagonal blocks into contiguous [B, rank] tensors and
# folds the w tanh / g sigmoid activations of the large-batch path.  Its
# bf16 rounding points are identical to ``rwkv7_lora_act_wg`` (fp32 tanh /
# sigmoid on the bf16 GEMM outputs, stored as bf16); a/v are copied unchanged.

if HAS_TRITON:

    @triton.jit
    def _rwkv7_lora_a_packed_gather_kernel(
        y_ptr,
        w_out_ptr,
        a_out_ptr,
        v_out_ptr,
        g_out_ptr,
        B,
        RW: tl.constexpr,
        RA: tl.constexpr,
        RV: tl.constexpr,
        RG: tl.constexpr,
        TOTAL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        branch = tl.program_id(0)
        row = tl.program_id(1)
        offs = tl.arange(0, BLOCK)
        if branch == 0:
            mask = offs < RW
            w_val = tl.load(
                y_ptr + row * TOTAL + offs, mask=mask, other=0.0
            ).to(tl.float32)
            tl.store(
                w_out_ptr + row * RW + offs,
                libdevice.tanh(w_val).to(tl.bfloat16),
                mask=mask,
            )
        elif branch == 1:
            mask = offs < RA
            a_val = tl.load(
                y_ptr + (B + row) * TOTAL + RW + offs,
                mask=mask,
                other=0.0,
            )
            tl.store(a_out_ptr + row * RA + offs, a_val, mask=mask)
        elif branch == 2:
            mask = offs < RV
            v_val = tl.load(
                y_ptr + (2 * B + row) * TOTAL + RW + RA + offs,
                mask=mask,
                other=0.0,
            )
            tl.store(v_out_ptr + row * RV + offs, v_val, mask=mask)
        else:
            mask = offs < RG
            g_val = tl.load(
                y_ptr + (3 * B + row) * TOTAL + RW + RA + RV + offs,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-g_val))
            tl.store(
                g_out_ptr + row * RG + offs,
                sig.to(tl.bfloat16),
                mask=mask,
            )


def rwkv7_lora_a_packed_gather_act(
    y: torch.Tensor,
    ranks: tuple[int, int, int, int],
    *,
    num_warps: int = 4,
):
    """Gather+activate packed LoRA-A GEMM output ``[4*B, sum(ranks)]``.

    Returns ``(tanh(w), a, v, sigmoid(g))`` as contiguous ``[B, rank]``
    bf16 tensors, or ``None`` when the layout/kernel is unsupported.
    """
    if not _flag("RWKV7_USE_FUSED_LORA", default=True) or not HAS_TRITON:
        return None
    if (
        not _triton_ready(y)
        or y.ndim != 2
        or y.dtype != torch.bfloat16
        or not y.is_contiguous()
        or not y.is_cuda
    ):
        return None
    try:
        rw, ra, rv, rg = (int(r) for r in ranks)
    except (TypeError, ValueError):
        return None
    if min(rw, ra, rv, rg) <= 0:
        return None
    total = rw + ra + rv + rg
    if y.shape[0] <= 0 or y.shape[0] % 4 != 0 or y.shape[1] != total:
        return None
    bsz = y.shape[0] // 4
    block = triton.next_power_of_2(max(rw, ra, rv, rg))
    if block < 16 or block > 1024:
        return None
    outs = [
        torch.empty((bsz, r), dtype=torch.bfloat16, device=y.device)
        for r in (rw, ra, rv, rg)
    ]
    _rwkv7_lora_a_packed_gather_kernel[(4, bsz)](
        y,
        *outs,
        bsz,
        RW=rw,
        RA=ra,
        RV=rv,
        RG=rg,
        TOTAL=total,
        BLOCK=block,
        num_warps=num_warps,
    )
    return tuple(outs)


__all__ = [
    "rwkv7_lora_a4",
    "rwkv7_lora_b4",
    "rwkv7_lora_decode",
    "rwkv7_lora_a_packed_gather_act",
    "rwkv7_lora_act_wg",
    "rwkv7_lora_epilogue_wav",
]
