# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""GPU parity checks for the RWKV7 Triton kernels.

Run inside the SDK 5.0.0 container with a GPU:

    PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_gpu_kernel_check.py

The script exercises the kernels against their pure PyTorch references on
realistic XiaoKe shapes (H heads, K=V=64), including non-contiguous state
cache views like those returned by ``MambaBase.bind_kv_cache``.
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F

from vllm_iluvatar.models.rwkv7 import triton_ops as ops

DEV = "cuda"


def _ok(name: str, diff: float, tol: float = 2e-3) -> None:
    print(f"ok {name}: {diff:.3e}")
    assert diff <= tol, f"{name}: diff {diff} > {tol}"


def _norm_kk(T, H, K):
    return F.normalize(torch.randn(T, H, K, device=DEV), dim=-1, p=2.0)


def _reference_t1(state, w, kk, a, k, v, r):
    sa = (state * (-kk).unsqueeze(-1)).sum(dim=-2)
    new_state = (
        torch.exp(w).unsqueeze(-1) * state
        + (kk * a).unsqueeze(-1) * sa.unsqueeze(-2)
        + k.unsqueeze(-1) * v.unsqueeze(-2)
    )
    return new_state, (new_state * r.unsqueeze(-1)).sum(dim=-2)


def test_decode_t1_direct_cache():
    torch.manual_seed(0)
    B, H, K, V = 4, 40, 64, 64
    slots = 8
    base = torch.randn(slots, H * K * V + 128, device=DEV, dtype=torch.float32)
    cache = base[:, : H * K * V].view(slots, H, K, V)
    slots_ids = torch.tensor([0, 2, 5, 7], device=DEV, dtype=torch.int32)
    before = cache.index_select(0, slots_ids).clone()
    w = -torch.rand(B, H, K, device=DEV, dtype=torch.float32) * 0.6
    kk = _norm_kk(B, H, K)
    a = torch.sigmoid(torch.randn(B, H, K, device=DEV))
    k = torch.randn(B, H, K, device=DEV, dtype=torch.bfloat16)
    v = torch.randn(B, H, V, device=DEV, dtype=torch.bfloat16)
    r = torch.randn(B, H, K, device=DEV, dtype=torch.bfloat16)
    out = ops.rwkv7_recurrent_t1_cache(cache, slots_ids, w, kk, a, k, v, r)
    assert out is not None
    ref_state, ref_out = _reference_t1(
        before, w, kk, a, k.float(), v.float(), r.float()
    )
    _ok("t1_cache state", (cache.index_select(0, slots_ids) - ref_state).abs().max().item(), 1e-4)
    _ok("t1_cache out", (out - ref_out).abs().max().item(), 2e-3)


def test_varlen_prefill():
    torch.manual_seed(1)
    H, K, V = 40, 64, 64
    lens = [5, 9, 3]
    T = sum(lens)
    r = torch.randn(T, H, K, device=DEV)
    w = -torch.rand(T, H, K, device=DEV) * 0.6
    k = torch.randn(T, H, K, device=DEV)
    v = torch.randn(T, H, V, device=DEV)
    kk = _norm_kk(T, H, K)
    a = torch.sigmoid(torch.randn(T, H, K, device=DEV))
    init = torch.randn(len(lens), H, K, V, device=DEV) * 0.1
    cu = torch.tensor([0, 5, 14, 17], dtype=torch.int32, device=DEV)
    out, final_state = ops.rwkv7_recurrent_prefill(r, w, k, v, kk, a, init, cu)
    ref_outs = []
    ref_states = []
    for i, length in enumerate(lens):
        state = init[i].clone()
        bos = sum(lens[:i])
        for j in range(length):
            idx = bos + j
            sa = (state * (-kk[idx]).unsqueeze(-1)).sum(dim=-2)
            state = (
                torch.exp(w[idx]).unsqueeze(-1) * state
                + (kk[idx] * a[idx]).unsqueeze(-1) * sa.unsqueeze(-2)
                + k[idx].unsqueeze(-1) * v[idx].unsqueeze(-2)
            )
            ref_outs.append((state * r[idx].unsqueeze(-1)).sum(dim=-2))
        ref_states.append(state)
    _ok("varlen_prefill out", (out - torch.stack(ref_outs)).abs().max().item(), 1e-3)
    _ok("varlen_prefill state", (final_state - torch.stack(ref_states)).abs().max().item(), 1e-4)


def test_kk_pre_and_epilogue():
    torch.manual_seed(2)
    T, H, K, V = 16, 40, 64, 64
    k = torch.randn(T, H, K, device=DEV, dtype=torch.bfloat16)
    a = torch.sigmoid(torch.randn(T, H, K, device=DEV, dtype=torch.bfloat16))
    kk = torch.randn(H, K, device=DEV, dtype=torch.bfloat16)
    ka = torch.randn(H, K, device=DEV, dtype=torch.bfloat16)
    got_k, got_kk = ops.rwkv7_kk_pre(k, kk, a, ka)
    ref_k = k.float() * (1 + (a.float() - 1) * ka.float())
    ref_kk = F.normalize(k.float() * kk.float(), dim=-1, p=2.0)
    _ok("kk_pre k", (got_k - ref_k).abs().max().item(), 1e-5)
    _ok("kk_pre kk", (got_kk - ref_kk).abs().max().item(), 1e-5)

    x = torch.randn(T, H, V, device=DEV)
    r = torch.randn(T, H, K, device=DEV, dtype=torch.bfloat16)
    v = torch.randn(T, H, V, device=DEV, dtype=torch.bfloat16)
    g = torch.randn(T, H * V, device=DEV, dtype=torch.bfloat16)
    r_k = torch.randn(H, K, device=DEV)
    weight = torch.randn(H * V, device=DEV)
    bias = torch.randn(H * V, device=DEV)
    eps = 64 * 1e-5
    out = ops.rwkv7_epilogue(
        x, r, got_k, v, r_k, weight, bias, g, eps, torch.bfloat16
    )
    y = F.group_norm(
        x.reshape(-1, H * V).unsqueeze(-1),
        num_groups=H,
        weight=weight,
        bias=bias,
        eps=eps,
    ).squeeze(-1)
    corr = (
        (r.float() * got_k * r_k.unsqueeze(0)).sum(-1, keepdim=True) * v.float()
    ).reshape(-1, H * V)
    ref = ((y + corr) * g.float()).to(torch.bfloat16)
    _ok("epilogue", (out.float() - ref.float()).abs().max().item(), 1e-2)


def test_row_blocked_kernels_and_sqrelu():
    """Row-tiled kk_pre/epilogue and the fused sqrelu activation.

    Row tiling must be bit-identical to the single-row kernel (it is a pure
    scheduling change), and the row count must be tunable through
    ``RWKV7_KKPRE_ROWS`` / ``RWKV7_EPILOGUE_ROWS``.  ``rwkv7_sqrelu`` must
    match ``relu(x).square()`` exactly and must return ``None`` when disabled
    so callers can fall back to PyTorch.
    """
    torch.manual_seed(7)
    H, K, V = 40, 64, 64
    for rows in (1, 4, 16):
        os.environ["RWKV7_KKPRE_ROWS"] = str(rows)
        os.environ["RWKV7_EPILOGUE_ROWS"] = str(rows)
        for T in (1, 16, 194):
            k = torch.randn(T, H, K, device=DEV, dtype=torch.bfloat16)
            a = torch.sigmoid(
                torch.randn(T, H, K, device=DEV, dtype=torch.bfloat16)
            )
            kk = torch.randn(H, K, device=DEV, dtype=torch.bfloat16)
            ka = torch.randn(H, K, device=DEV, dtype=torch.bfloat16)
            got_k, got_kk = ops.rwkv7_kk_pre(k, kk, a, ka)
            if rows == 1:
                ref_k, ref_kk = got_k, got_kk
            else:
                _ok(
                    f"kk_pre rows={rows} T={T} k",
                    (got_k - ref_k).abs().max().item(),
                    0.0,
                )
                _ok(
                    f"kk_pre rows={rows} T={T} kk",
                    (got_kk - ref_kk).abs().max().item(),
                    0.0,
                )
            x = torch.randn(T, H, V, device=DEV)
            r = torch.randn(T, H, K, device=DEV, dtype=torch.bfloat16)
            v = torch.randn(T, H, V, device=DEV, dtype=torch.bfloat16)
            g = torch.randn(T, H * V, device=DEV, dtype=torch.bfloat16)
            r_k = torch.randn(H, K, device=DEV)
            weight = torch.randn(H * V, device=DEV)
            bias = torch.randn(H * V, device=DEV)
            eps = 64 * 1e-5
            out = ops.rwkv7_epilogue(
                x, r, got_k, v, r_k, weight, bias, g, eps, torch.bfloat16
            )
            if rows == 1:
                ref_ep = out
            else:
                _ok(
                    f"epilogue rows={rows} T={T}",
                    (out.float() - ref_ep.float()).abs().max().item(),
                    0.0,
                )
        os.environ.pop("RWKV7_KKPRE_ROWS", None)
        os.environ.pop("RWKV7_EPILOGUE_ROWS", None)

    for T in (1, 16, 1024):
        for D in (64, 16384):
            x = torch.randn(T, D, device=DEV, dtype=torch.bfloat16)
            ref = torch.relu(x).square()
            got = ops.rwkv7_sqrelu(x)
            assert got is not None
            _ok(
                f"sqrelu T={T} D={D}",
                (got.float() - ref.float()).abs().max().item(),
                0.0,
            )
    os.environ["RWKV7_USE_TRITON_SQRELU"] = "0"
    try:
        x = torch.randn(4, 64, device=DEV, dtype=torch.bfloat16)
        assert ops.rwkv7_sqrelu(x) is None
    finally:
        os.environ.pop("RWKV7_USE_TRITON_SQRELU", None)
    # Scan env overrides for the two auto-tuned configurations stay correct.
    T, H = 32, 40
    r = torch.randn(T, H, K, device=DEV)
    w = -torch.rand(T, H, K, device=DEV) * 0.3
    k = torch.randn(T, H, K, device=DEV)
    v = torch.randn(T, H, V, device=DEV)
    kk = _norm_kk(T, H, K)
    a = torch.sigmoid(torch.randn(T, H, K, device=DEV))
    init = torch.randn(1, H, K, V, device=DEV) * 0.1
    cu = torch.tensor([0, T], dtype=torch.int32, device=DEV)
    ref_out, ref_state = ops.rwkv7_recurrent_prefill(
        r, w, k, v, kk, a, init, cu
    )
    for bv, warps in ((8, 2), (16, 1)):
        os.environ["RWKV7_PREFILL_BV"] = str(bv)
        os.environ["RWKV7_PREFILL_WARPS"] = str(warps)
        out, state = ops.rwkv7_recurrent_prefill(r, w, k, v, kk, a, init, cu)
        _ok(
            f"scan bv={bv} warps={warps} out",
            (out - ref_out).abs().max().item(),
            1e-3,
        )
        _ok(
            f"scan bv={bv} warps={warps} state",
            (state - ref_state).abs().max().item(),
            1e-4,
        )
    os.environ.pop("RWKV7_PREFILL_BV", None)
    os.environ.pop("RWKV7_PREFILL_WARPS", None)


def test_decode_shift_fusion():
    torch.manual_seed(3)
    B, H = 4, 40
    slots = 6
    base = torch.randn(slots, H + 16, device=DEV, dtype=torch.bfloat16)
    cache = base[:, :H]
    slot_ids = torch.tensor([0, 2, 4, 5], device=DEV, dtype=torch.int32)
    x = torch.randn(B, H, device=DEV, dtype=torch.bfloat16)
    params = [torch.randn(H, device=DEV, dtype=torch.bfloat16) for _ in range(6)]
    old = cache.index_select(0, slot_ids).clone()
    got = ops.rwkv7_decode_shift_mix6(cache, slot_ids, x, *params)
    assert got is not None
    delta = (old.float() - x.float()).to(torch.bfloat16).float()
    refs = [
        (x.float() + delta * p.float()).to(torch.bfloat16) for p in params
    ]
    diff = max((a.float() - b.float()).abs().max().item() for a, b in zip(got, refs))
    _ok("decode mix6 refs", diff, 1e-5)
    _ok("decode mix6 cache", (cache.index_select(0, slot_ids) - x).abs().max().item(), 0.0)

    old2 = cache.index_select(0, slot_ids).clone()
    x_k = torch.randn(H, device=DEV, dtype=torch.bfloat16)
    mixed = ops.rwkv7_decode_shift_mix_k(cache, slot_ids, x, x_k)
    delta2 = (old2.float() - x.float()).to(torch.bfloat16).float()
    prod = (delta2 * x_k.float()).to(torch.bfloat16).float()
    ref_mixed = (x.float() + prod).to(torch.bfloat16)
    _ok("decode mix_k", (mixed.float() - ref_mixed.float()).abs().max().item(), 1e-5)
    _ok("decode mix_k cache", (cache.index_select(0, slot_ids) - x).abs().max().item(), 0.0)


def test_prefill_shift_fusion():
    torch.manual_seed(4)
    H = 40
    lens = [5, 4, 3]
    T = sum(lens)
    slots = 5
    slot_ids = torch.tensor([0, 3, 4], device=DEV, dtype=torch.int32)
    base = torch.randn(slots, H + 16, device=DEV, dtype=torch.bfloat16)
    cache = base[:, :H]
    initial_cache = cache.index_select(0, slot_ids).clone()
    has_initial = torch.tensor([1, 0, 1], device=DEV, dtype=torch.int8)
    cu = torch.tensor([0, 5, 9, 12], device=DEV, dtype=torch.int32)
    seq_ids = torch.tensor(
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2], device=DEV, dtype=torch.int32
    )
    x = torch.randn(T, H, device=DEV, dtype=torch.bfloat16)
    params = [torch.randn(H, device=DEV, dtype=torch.bfloat16) for _ in range(6)]
    # cache after both branches must hold the last token of each sequence
    got = ops.rwkv7_prefill_shift_mix6(
        cache, slot_ids, x, cu, seq_ids, has_initial, *params
    )
    assert got is not None
    # reference delta for each sequence (rounded to bf16 like PyTorch)
    delta = torch.empty_like(x)
    for i, length in enumerate(lens):
        bos = int(cu[i].item())
        if has_initial[i].item():
            first_delta = initial_cache[i].float() - x[bos].float()
        else:
            first_delta = -x[bos].float()
        delta[bos] = first_delta.to(torch.bfloat16)
        if length > 1:
            delta[bos + 1 : bos + length] = (
                x[bos : bos + length - 1].float()
                - x[bos + 1 : bos + length].float()
            ).to(torch.bfloat16)
    refs = [
        (x.float() + delta.float() * p.float()).to(torch.bfloat16)
        for p in params
    ]
    diff = max((a.float() - b.float()).abs().max().item() for a, b in zip(got, refs))
    _ok("prefill mix6 refs", diff, 1e-5)
    # The shift kernel must not overwrite the cached initial rows: the last
    # token's write-back is a separate step so the first token's read cannot
    # race with it.
    _ok(
        "prefill mix6 cache unchanged",
        (cache.index_select(0, slot_ids) - initial_cache).abs().max().item(),
        0.0,
    )

    x_k = torch.randn(H, device=DEV, dtype=torch.bfloat16)
    mixed = ops.rwkv7_prefill_shift_mix_k(
        cache, slot_ids, x, cu, seq_ids, has_initial, x_k
    )
    prod = (delta.float() * x_k.float()).to(torch.bfloat16).float()
    ref_mixed = (x.float() + prod).to(torch.bfloat16)
    _ok("prefill mix_k", (mixed.float() - ref_mixed.float()).abs().max().item(), 1e-5)
    _ok(
        "prefill mix_k cache unchanged",
        (cache.index_select(0, slot_ids) - initial_cache).abs().max().item(),
        0.0,
    )
    # Separate store step writes each sequence's last token into the cache.
    assert ops.rwkv7_prefill_shift_store(cache, slot_ids, x, cu)
    last = (cu[1:] - 1).to(torch.long)
    _ok(
        "prefill shift store",
        (cache.index_select(0, slot_ids) - x.index_select(0, last)).abs().max().item(),
        0.0,
    )


def test_decode_initial_mask():
    torch.manual_seed(5)
    B, H, K, V = 3, 40, 64, 64
    slots = 6
    slot_ids = torch.tensor([0, 2, 5], device=DEV, dtype=torch.int32)
    has_initial = torch.tensor([True, False, True], device=DEV)

    # Recurrent direct-cache T1 with a fresh row (has_initial=False).
    state_cache = torch.randn(slots, H, K, V, device=DEV, dtype=torch.float32)
    init = state_cache.index_select(0, slot_ids).clone()
    eff_init = init.clone()
    eff_init[~has_initial] = 0
    w = -torch.rand(B, H, K, device=DEV, dtype=torch.float32) * 0.6
    kk = _norm_kk(B, H, K)
    a = torch.sigmoid(torch.randn(B, H, K, device=DEV))
    k = torch.randn(B, H, K, device=DEV, dtype=torch.bfloat16)
    v = torch.randn(B, H, V, device=DEV, dtype=torch.bfloat16)
    r = torch.randn(B, H, K, device=DEV, dtype=torch.bfloat16)
    out = ops.rwkv7_recurrent_t1_cache(
        state_cache, slot_ids, w, kk, a, k, v, r, has_initial=has_initial
    )
    assert out is not None
    ref_state, ref_out = _reference_t1(
        eff_init, w, kk, a, k.float(), v.float(), r.float()
    )
    _ok(
        "t1_cache mask state",
        (state_cache.index_select(0, slot_ids) - ref_state).abs().max().item(),
        1e-4,
    )
    _ok("t1_cache mask out", (out - ref_out).abs().max().item(), 2e-3)

    # Fused shift+mix6 / shift+mix_k with a fresh row.
    base = torch.randn(slots, H + 16, device=DEV, dtype=torch.bfloat16)
    cache = base[:, :H]
    initial_cache = cache.index_select(0, slot_ids).clone()
    x = torch.randn(B, H, device=DEV, dtype=torch.bfloat16)
    params = [torch.randn(H, device=DEV, dtype=torch.bfloat16) for _ in range(6)]
    got = ops.rwkv7_decode_shift_mix6(
        cache, slot_ids, x, *params, has_initial=has_initial
    )
    assert got is not None
    c_old = initial_cache.float()
    c_old[~has_initial] = 0
    delta = (c_old - x.float()).to(torch.bfloat16).float()
    refs = [
        (x.float() + delta * p.float()).to(torch.bfloat16) for p in params
    ]
    _ok(
        "decode mix6 mask refs",
        max((a.float() - b.float()).abs().max().item() for a, b in zip(got, refs)),
        1e-5,
    )
    _ok(
        "decode mix6 mask cache",
        (cache.index_select(0, slot_ids) - x).abs().max().item(),
        0.0,
    )

    cache.index_copy_(0, slot_ids.to(torch.long), initial_cache)
    x_k = torch.randn(H, device=DEV, dtype=torch.bfloat16)
    mixed = ops.rwkv7_decode_shift_mix_k(
        cache, slot_ids, x, x_k, has_initial=has_initial
    )
    assert mixed is not None
    prod = (delta * x_k.float()).to(torch.bfloat16).float()
    ref_mixed = (x.float() + prod).to(torch.bfloat16)
    _ok(
        "decode mix_k mask",
        (mixed.float() - ref_mixed.float()).abs().max().item(),
        1e-5,
    )
    _ok(
        "decode mix_k mask cache",
        (cache.index_select(0, slot_ids) - x).abs().max().item(),
        0.0,
    )


def main() -> int:
    if not torch.cuda.is_available() or not ops.HAS_TRITON:
        print("SKIP: CUDA/Triton unavailable")
        return 0
    test_decode_t1_direct_cache()
    test_varlen_prefill()
    test_kk_pre_and_epilogue()
    test_row_blocked_kernels_and_sqrelu()
    test_decode_shift_fusion()
    test_decode_initial_mask()
    test_prefill_shift_fusion()
    print("ALL GPU KERNEL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
