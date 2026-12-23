"""Bitwise checks for the fused decode residual-add + LayerNorm kernels.

Runs on GPU.  Verifies that the cross-layer residual fusion kernels reproduce
the current default path bit-for-bit:

* ``rwkv7_decode_add_ln_shift_mix6(a, b, ...)`` vs a separate bf16
  ``a + b`` followed by ``rwkv7_decode_ln_shift_mix6`` (which is already
  bitwise-equal to ``F.layer_norm`` + shift/mix), for hidden sizes
  1024/2048/4096 and decode batch sizes 1..16, with/without ``has_initial``.
* ``rwkv7_decode_add_ln_exact(a, b, ...)`` vs ``F.layer_norm(a + b)``
  (model final norm).

Also checks fallbacks (unsupported hidden size, env off, non-bf16 input).
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from vllm_iluvatar.models.rwkv7 import triton_ops as tops

DEV = "cuda"


def _check_hidden(H: int, B: int, masked: bool, seed: int) -> bool:
    g = torch.Generator(device=DEV).manual_seed(seed + H * 31 + B)
    a = (torch.randn(B, H, device=DEV, generator=g) * 3.0).to(torch.bfloat16)
    b = (torch.randn(B, H, device=DEV, generator=g) * 2.0).to(torch.bfloat16)
    w = (torch.randn(H, device=DEV, generator=g) * 0.1 + 1.0).to(torch.bfloat16)
    beta = (torch.randn(H, device=DEV, generator=g) * 0.05).to(torch.bfloat16)
    eps = 1e-5
    slots = 32
    cache0 = (torch.randn(slots, H, device=DEV, generator=g) * 2.0).to(
        torch.bfloat16
    )
    slot_ids = torch.randperm(slots, device=DEV, generator=g)[:B].to(torch.long)
    params = [
        (torch.randn(H, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
        for _ in range(6)
    ]
    hi = None
    if masked:
        hi = torch.tensor(
            [1 if i % 2 == 0 else 0 for i in range(B)],
            device=DEV,
            dtype=torch.int8,
        )

    ok = True
    cache_ref = cache0.clone()
    cache_got = cache0.clone()
    with torch.no_grad():
        residual_ref = a + b
        mixed_ref = tops.rwkv7_decode_ln_shift_mix6(
            residual_ref, w, beta, eps, cache_ref, slot_ids, *params,
            has_initial=hi,
        )
        fused = tops.rwkv7_decode_add_ln_shift_mix6(
            a, b, w, beta, eps, cache_got, slot_ids, *params, has_initial=hi
        )
    assert mixed_ref is not None and fused is not None
    residual_got, mixed_got = fused
    if not torch.equal(residual_got, residual_ref):
        print(f"FAIL H={H} B={B} masked={masked} add_ln_shift_mix6 residual")
        ok = False
    for i, (x, y) in enumerate(zip(mixed_got, mixed_ref)):
        if not torch.equal(x, y):
            print(f"FAIL H={H} B={B} masked={masked} add_ln_shift_mix6 mix{i}")
            ok = False
    if not torch.equal(cache_got, cache_ref):
        print(f"FAIL H={H} B={B} masked={masked} add_ln_shift_mix6 cache")
        ok = False

    with torch.no_grad():
        out_ref = F.layer_norm(a + b, [H], w, beta, eps)
        out_got = tops.rwkv7_decode_add_ln_exact(a, b, w, beta, eps)
    assert out_got is not None
    if not torch.equal(out_got, out_ref):
        print(f"FAIL H={H} B={B} masked={masked} add_ln_exact")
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

    # Unsupported hidden size: default mode falls back.
    H, B = 2560, 4
    g = torch.Generator(device=DEV).manual_seed(1)
    a = torch.randn(B, H, device=DEV, generator=g).to(torch.bfloat16)
    b = torch.randn(B, H, device=DEV, generator=g).to(torch.bfloat16)
    w = torch.ones(H, device=DEV, dtype=torch.bfloat16)
    beta = torch.zeros(H, device=DEV, dtype=torch.bfloat16)
    cache = torch.zeros(8, H, device=DEV, dtype=torch.bfloat16)
    slots = torch.arange(B, device=DEV, dtype=torch.long)
    params = [torch.zeros(H, device=DEV, dtype=torch.bfloat16) for _ in range(6)]
    with torch.no_grad():
        assert (
            tops.rwkv7_decode_add_ln_shift_mix6(
                a, b, w, beta, 1e-5, cache, slots, *params
            )
            is None
        )
        assert tops.rwkv7_decode_add_ln_exact(a, b, w, beta, 1e-5) is None

    # env off disables the exact path, so both kernels fall back.
    os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "0"
    H = 4096
    a = torch.randn(B, H, device=DEV, generator=g).to(torch.bfloat16)
    b = torch.randn(B, H, device=DEV, generator=g).to(torch.bfloat16)
    w = torch.ones(H, device=DEV, dtype=torch.bfloat16)
    beta = torch.zeros(H, device=DEV, dtype=torch.bfloat16)
    cache = torch.zeros(8, H, device=DEV, dtype=torch.bfloat16)
    params = [torch.zeros(H, device=DEV, dtype=torch.bfloat16) for _ in range(6)]
    with torch.no_grad():
        assert (
            tops.rwkv7_decode_add_ln_shift_mix6(
                a, b, w, beta, 1e-5, cache, slots, *params
            )
            is None
        )
        assert tops.rwkv7_decode_add_ln_exact(a, b, w, beta, 1e-5) is None
    os.environ.pop("RWKV7_USE_FUSED_LN_SHIFT", None)

    # fp16 / non-contiguous inputs must fall back.
    a16 = a.to(torch.float16)
    assert tops.rwkv7_decode_add_ln_exact(a16, b.to(torch.float16), w, beta, 1e-5) is None
    big = torch.randn(B * H + 3, device=DEV).to(torch.bfloat16)
    b_view = big[: B * H].view(B, H)
    with torch.no_grad():
        assert (
            tops.rwkv7_decode_add_ln_shift_mix6(
                a, b_view, w, beta, 1e-5, cache, slots, *params
            )
            is not None
        )
    # misaligned bf16 view must fall back (ptr % 8 != 0)
    big2 = torch.randn(B * H + 4, device=DEV).to(torch.bfloat16)
    mis = big2[1 : 1 + B * H].view(B, H)
    assert mis.is_contiguous() and mis.data_ptr() % 8 != 0
    assert tops.rwkv7_decode_add_ln_exact(a, mis, w, beta, 1e-5) is None

    print("ALL RESIDUAL FUSION KERNEL CHECKS PASS" if ok else "FAILURES PRESENT", flush=True)
    assert ok


if __name__ == "__main__":
    main()
