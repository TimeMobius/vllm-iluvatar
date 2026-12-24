"""Bitwise checks for the exact fused decode LN + shift kernels.

Runs on GPU.  Verifies that the default fused path
(``RWKV7_USE_FUSED_LN_SHIFT`` unset) reproduces PyTorch ``layer_norm`` plus
the separate shift kernels bit-for-bit for hidden sizes 1024/2048/4096 and
decode batch sizes 1..16, with and without ``has_initial``, and that
unsupported hidden sizes / misaligned inputs fall back to PyTorch.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from vllm_iluvatar.models.rwkv7 import triton_ops as tops

DEV = "cuda"


def _check_hidden(H: int, B: int, masked: bool, seed: int) -> bool:
    g = torch.Generator(device=DEV).manual_seed(seed + H * 31 + B)
    x = (torch.randn(B, H, device=DEV, generator=g) * 3.0).to(torch.bfloat16)
    w = (torch.randn(H, device=DEV, generator=g) * 0.1 + 1.0).to(torch.bfloat16)
    b = (torch.randn(H, device=DEV, generator=g) * 0.05).to(torch.bfloat16)
    eps = 1e-5
    slots = 32
    cache = (torch.randn(slots, H, device=DEV, generator=g) * 2.0).to(torch.bfloat16)
    slot_ids = torch.randperm(slots, device=DEV, generator=g)[:B].to(torch.long)
    params = [
        (torch.randn(H, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
        for _ in range(6)
    ]
    xr, xw, xk, xv, xa, xg = params
    hi = None
    if masked:
        hi = torch.tensor(
            [1 if i % 2 == 0 else 0 for i in range(B)], device=DEV, dtype=torch.int8
        )

    def masked_cache():
        out = cache.clone()
        if hi is not None:
            rows = out.index_select(0, slot_ids).clone()
            rows = torch.where(hi[:, None] != 0, rows, torch.zeros_like(rows))
            out.index_copy_(0, slot_ids, rows)
        return out

    ok = True
    cache_ref = masked_cache()
    cache_got = cache.clone()
    with torch.no_grad():
        y = F.layer_norm(x, [H], w, b, eps)
        ref = tops.rwkv7_decode_shift_mix6(
            cache_ref, slot_ids, y, xr, xw, xk, xv, xa, xg, has_initial=hi
        )
        got = tops.rwkv7_decode_ln_shift_mix6(
            x, w, b, eps, cache_got, slot_ids, xr, xw, xk, xv, xa, xg,
            has_initial=hi,
        )
    assert ref is not None and got is not None
    for i, (a, c) in enumerate(zip(got, ref)):
        if not torch.equal(a, c):
            print(f"FAIL H={H} B={B} masked={masked} ln_shift_mix6 out{i}")
            ok = False
    if not torch.equal(cache_got, cache_ref):
        print(f"FAIL H={H} B={B} masked={masked} ln_shift_mix6 cache")
        ok = False

    attn_out = (torch.randn(B, H, device=DEV, generator=g) * 2.0).to(torch.bfloat16)
    cache_ref2 = masked_cache()
    cache_got2 = cache.clone()
    with torch.no_grad():
        hm_ref = x + attn_out
        ffn_in = F.layer_norm(hm_ref, [H], w, b, eps)
        mixed_ref = tops.rwkv7_decode_shift_mix_k(
            cache_ref2, slot_ids, ffn_in, xk, has_initial=hi
        )
        fused = tops.rwkv7_decode_add_ln_shift_mix_k(
            x, attn_out, w, b, eps, cache_got2, slot_ids, xk, has_initial=hi
        )
    assert mixed_ref is not None and fused is not None
    hm_got, mixed_got = fused
    if not torch.equal(hm_got, hm_ref):
        print(f"FAIL H={H} B={B} masked={masked} add_ln_shift_mix_k hidden")
        ok = False
    if not torch.equal(mixed_got, mixed_ref):
        print(f"FAIL H={H} B={B} masked={masked} add_ln_shift_mix_k mixed")
        ok = False
    if not torch.equal(cache_got2, cache_ref2):
        print(f"FAIL H={H} B={B} masked={masked} add_ln_shift_mix_k cache")
        ok = False
    return ok


def main() -> None:
    os.environ.pop("RWKV7_USE_FUSED_LN_SHIFT", None)
    ok = True
    for H in (1024, 2048, 4096):
        for B in (1, 2, 4, 8, 16):
            for masked in (False, True):
                ok = _check_hidden(H, B, masked, seed=0) and ok
        print(f"H={H} bitwise checks done", flush=True)

    # Unsupported hidden size: default falls back, explicit opt-in uses the
    # approximate fused kernel.
    H, B = 2560, 4
    g = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn(B, H, device=DEV, generator=g).to(torch.bfloat16)
    w = (torch.randn(H, device=DEV, generator=g) * 0.1 + 1.0).to(torch.bfloat16)
    b = (torch.randn(H, device=DEV, generator=g) * 0.05).to(torch.bfloat16)
    cache = torch.randn(8, H, device=DEV, generator=g).to(torch.bfloat16)
    slots = torch.arange(B, device=DEV, dtype=torch.long)
    params = [torch.randn(H, device=DEV, generator=g).to(torch.bfloat16) for _ in range(6)]
    with torch.no_grad():
        assert (
            tops.rwkv7_decode_ln_shift_mix6(x, w, b, 1e-5, cache, slots, *params)
            is None
        )
        assert (
            tops.rwkv7_decode_add_ln_shift_mix_k(
                x, x, w, b, 1e-5, cache, slots, params[2]
            )
            is None
        )
        os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "1"
        assert (
            tops.rwkv7_decode_ln_shift_mix6(x, w, b, 1e-5, cache, slots, *params)
            is not None
        )
    os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "0"
    with torch.no_grad():
        assert (
            tops.rwkv7_decode_ln_shift_mix6(x, w, b, 1e-5, cache, slots, *params)
            is None
        )
    os.environ.pop("RWKV7_USE_FUSED_LN_SHIFT", None)

    # Misaligned hidden input must fall back under the default (exact-only) mode.
    H, B = 4096, 2
    big = torch.randn(B * H + 4, device=DEV).to(torch.bfloat16)
    xm = big[1 : 1 + B * H].view(B, H)
    assert xm.is_contiguous() and xm.data_ptr() % 8 != 0
    w = torch.ones(H, device=DEV, dtype=torch.bfloat16)
    b = torch.zeros(H, device=DEV, dtype=torch.bfloat16)
    cache = torch.zeros(4, H, device=DEV, dtype=torch.bfloat16)
    slots = torch.arange(B, device=DEV, dtype=torch.long)
    params = [torch.zeros(H, device=DEV, dtype=torch.bfloat16) for _ in range(6)]
    with torch.no_grad():
        assert (
            tops.rwkv7_decode_ln_shift_mix6(xm, w, b, 1e-5, cache, slots, *params)
            is None
        )

    print("ALL BITWISE LN+SHIFT CHECKS PASS" if ok else "FAILURES PRESENT", flush=True)
    assert ok


if __name__ == "__main__":
    main()
