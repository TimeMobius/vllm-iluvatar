# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""GPU checks for the packed B>4 LoRA-A single-GEMM path.

For decode batches above ``RWKV7_FUSED_LORA_MAX_BATCH`` the four first-stage
LoRA projections can be issued as one ``X_cat @ W_cat.T`` GEMM over weights
packed once per layer (``RWKV7_USE_PACKED_LORA_A_LARGE_BATCH`` default on).
The GEMM output is gathered into the four rank tensors while folding the w
tanh / g sigmoid activations, then the second-stage vendor GEMMs and the
folded epilogue run unchanged.

This check covers:
  * the gather+activation kernel against PyTorch (bitwise) and its fallback;
  * zero-copy input stacking from the fused decode mix kernels;
  * attention-layer parity (packed vs per-branch vendor path) at B=8/16;
  * weight packing/lifetime/env gate/TP and layer-0 gates;
  * B<=4 not touching the packed path (A4 gate);
  * CUDA-graph capture/replay with a warmed cache and the cold-capture
    fallback that never allocates/copies during capture.

Run in the SDK 5.0.0 container:

    PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_gpu_lora_packed_check.py
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)

from vllm_iluvatar.models.rwkv7 import triton_ops as tops
from vllm_iluvatar.models.rwkv7.configuration_rwkv7 import RWKV7Config
from vllm_iluvatar.models.rwkv7.model import (
    RWKV7Attention,
    _packed_lora_x_cat,
)

DEV = "cuda"
MODEL = "/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
ENV = "RWKV7_USE_PACKED_LORA_A_LARGE_BATCH"
RANKS = (192, 192, 128, 384)


def _maxdiff(a, b) -> float:
    return max(
        (x.float() - y.float()).abs().max().item() for x, y in zip(a, b)
    )


def _mismatch(a, b) -> int:
    return sum(int((x != y).sum()) for x, y in zip(a, b))


def _check_kernel() -> None:
    torch.manual_seed(0)
    for bsz in (8, 16):
        y = (
            torch.randn(4 * bsz, sum(RANKS), device=DEV) * 2.0
        ).to(torch.bfloat16)
        out = tops.rwkv7_lora_a_packed_gather_act(y, RANKS)
        assert out is not None, "packed gather kernel unavailable"
        assert torch.equal(out[0], torch.tanh(y[0:bsz, 0:192]))
        assert torch.equal(out[1], y[bsz : 2 * bsz, 192:384])
        assert torch.equal(out[2], y[2 * bsz : 3 * bsz, 384:512])
        assert torch.equal(out[3], torch.sigmoid(y[3 * bsz : 4 * bsz, 512:896]))
    # Shape/layout fallbacks.
    assert tops.rwkv7_lora_a_packed_gather_act(y[:, :-1].contiguous(), RANKS) is None
    assert tops.rwkv7_lora_a_packed_gather_act(y, (192, 192, 128, 0)) is None
    print("ok packed gather/activation kernel bitwise", flush=True)


def _check_zero_copy_inputs() -> None:
    bsz, hidden = 8, 4096
    torch.manual_seed(1)
    h = torch.randn(bsz, hidden, device=DEV, dtype=torch.bfloat16)
    delta = torch.randn_like(h)
    params = [
        torch.randn(hidden, device=DEV, dtype=torch.bfloat16)
        for _ in range(6)
    ]
    cache = torch.randn(16, hidden, device=DEV, dtype=torch.bfloat16)
    slot = torch.arange(bsz, dtype=torch.long, device=DEV)
    variants = [
        ("mix6", tops.rwkv7_mix6(h, delta, *params)),
        ("shift_mix6", tops.rwkv7_decode_shift_mix6(cache, slot, h, *params)),
        (
            "ln_shift_mix6",
            tops.rwkv7_decode_ln_shift_mix6(
                h,
                torch.ones(hidden, device=DEV, dtype=torch.bfloat16),
                torch.zeros(hidden, device=DEV, dtype=torch.bfloat16),
                1e-5,
                cache,
                slot,
                *params,
            ),
        ),
    ]
    for name, mixed in variants:
        assert mixed is not None, f"{name} unavailable"
        xw, xa, xv, xg = mixed[1], mixed[4], mixed[3], mixed[5]
        assert all(t.is_contiguous() for t in (xw, xa, xv, xg)), name
        cat = _packed_lora_x_cat(xw, xa, xv, xg)
        ref = torch.cat((xw, xa, xv, xg), dim=0)
        assert cat.shape == (4 * bsz, hidden)
        assert torch.equal(cat, ref), f"{name} stack mismatch"
        assert cat.untyped_storage().data_ptr() == xw.untyped_storage().data_ptr(), (
            f"{name} did not take the zero-copy view"
        )
    print("ok zero-copy packed LoRA input views", flush=True)


def _init_attention(cfg, layer_idx: int) -> RWKV7Attention:
    with set_current_vllm_config(VllmConfig()):
        attn = RWKV7Attention(cfg, layer_idx=layer_idx, quant_config=None)
    with torch.no_grad():
        for name, prm in attn.named_parameters():
            if "g_norm" in name and name.endswith("weight"):
                prm.fill_(1.0)
            elif "g_norm" in name and name.endswith("bias"):
                prm.zero_()
            elif prm.dim() >= 2:
                prm.normal_(0, 0.02)
            else:
                prm.normal_(0, 0.05)
    return attn


def _make_inputs(bsz: int, seed: int):
    torch.manual_seed(seed)
    xs = [
        torch.randn(bsz, 4096, device=DEV, dtype=torch.bfloat16)
        for _ in range(4)
    ]
    v_proj = torch.randn(bsz, 4096, device=DEV, dtype=torch.bfloat16)
    v_first = torch.randn(bsz, 4096, device=DEV, dtype=torch.bfloat16)
    return xs, v_proj, v_first


def _check_layer(attn: RWKV7Attention) -> None:
    with torch.no_grad():
        for bsz in (8, 16):
            xs, v_proj, v_first = _make_inputs(bsz, 100 + bsz)
            os.environ[ENV] = "1"
            out_on = attn._project_decode_lora_large_batch(
                *xs, v_proj, v_first
            )
            os.environ[ENV] = "0"
            out_off = attn._project_decode_lora_large_batch(
                *xs, v_proj, v_first
            )
            os.environ[ENV] = "1"
            diff = _maxdiff(out_on, out_off)
            mism = _mismatch(out_on, out_off)
            total = sum(t.numel() for t in out_on)
            print(
                f"  B={bsz:2d} packed vs vendor maxdiff={diff:.3e} "
                f"mismatch={mism}/{total}",
                flush=True,
            )
            assert diff <= 2e-2, f"B={bsz} packed layer output differs: {diff}"
            assert mism <= max(8, total // 200), (
                f"B={bsz} too many mismatches: {mism}/{total}"
            )
    print("ok packed LoRA-A layer parity B=8/16", flush=True)


def _check_gates(attn: RWKV7Attention) -> None:
    os.environ.pop(ENV, None)
    assert attn._packed_lora_a_weights() is None, (
        "packed LoRA-A path must be opt-in (default off)"
    )
    os.environ[ENV] = "1"
    first = attn._packed_lora_a_weights()
    assert first is not None
    w_cat, w_cat_t, ranks = first
    assert tuple(w_cat.shape) == (sum(RANKS), 4096)
    assert w_cat_t.shape == (4096, sum(RANKS))
    assert w_cat.dtype == torch.bfloat16 and w_cat.is_contiguous()
    assert tuple(ranks) == RANKS
    second = attn._packed_lora_a_weights()
    assert second is first and second[0] is w_cat, "packed weight not cached"

    os.environ[ENV] = "0"
    assert attn._packed_lora_a_weights() is None, "env gate did not disable"
    os.environ[ENV] = "1"

    attn.tp_size = 2
    try:
        assert attn._packed_lora_a_weights() is None, "TP gate did not disable"
    finally:
        attn.tp_size = 1

    # B<=4 must not build/use the packed cache.
    for name in ("_packed_lora_a", "_fused_lora_a"):
        if hasattr(attn, name):
            delattr(attn, name)
    with torch.no_grad():
        torch.manual_seed(7)
        bsz = 4
        xs = [
            torch.randn(bsz, 4096, device=DEV, dtype=torch.bfloat16)
            for _ in range(6)
        ]
        v_first = torch.randn(bsz, 4096, device=DEV, dtype=torch.bfloat16)
        out = attn._project_decode(*xs, v_first)
        assert all(t is not None for t in out)
        assert not hasattr(attn, "_packed_lora_a"), (
            "B<=4 unexpectedly built packed LoRA-A weights"
        )
    print("ok packed LoRA-A cache/env/TP/B<=4 gates", flush=True)


def _check_graph(attn: RWKV7Attention) -> None:
    with torch.no_grad():
        xs, v_proj, v_first = _make_inputs(8, 999)
        os.environ[ENV] = "1"
        if hasattr(attn, "_packed_lora_a"):
            delattr(attn, "_packed_lora_a")
        # Warmup builds the packed weight before capture (vLLM warmups do the
        # same before _warmup_and_capture).
        out_eager = tuple(
            t.clone()
            for t in attn._project_decode_lora_large_batch(
                *xs, v_proj, v_first
            )
        )
        assert hasattr(attn, "_packed_lora_a")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = attn._project_decode_lora_large_batch(
                *xs, v_proj, v_first
            )
        graph.replay()
        torch.cuda.synchronize()
        assert _mismatch(out_graph, out_eager) == 0, (
            "warm packed graph replay differs from eager"
        )

        # Cold capture: the cache is cleared, so the guard must fall back to
        # the per-branch path and must not allocate the packed weight during
        # capture; replay must stay correct.
        for name in ("_packed_lora_a", "_fused_lora_a"):
            if hasattr(attn, name):
                delattr(attn, name)
        cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold):
            out_cold = attn._project_decode_lora_large_batch(
                *xs, v_proj, v_first
            )
        assert not hasattr(attn, "_packed_lora_a"), (
            "packed weight was built during CUDA graph capture"
        )
        os.environ[ENV] = "0"
        out_ref = tuple(
            t.clone()
            for t in attn._project_decode_lora_large_batch(
                *xs, v_proj, v_first
            )
        )
        os.environ[ENV] = "1"
        cold.replay()
        torch.cuda.synchronize()
        diff = _maxdiff(out_cold, out_ref)
        assert diff <= 2e-2, f"cold-capture fallback differs: {diff}"
        print(
            f"ok packed LoRA-A CUDA graph replay (cold fallback diff {diff:.3e})",
            flush=True,
        )


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP: CUDA unavailable")
        return 0
    torch.set_default_device(DEV)
    torch.set_default_dtype(torch.bfloat16)
    os.environ[ENV] = "1"
    _check_kernel()
    _check_zero_copy_inputs()
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method="tcp://127.0.0.1:29631",
            backend="nccl",
        )
        initialize_model_parallel(tensor_model_parallel_size=1)
        cfg = RWKV7Config.from_pretrained(MODEL)
        attn = _init_attention(cfg, layer_idx=1)
        attn0 = _init_attention(cfg, layer_idx=0)
    _check_layer(attn)
    _check_gates(attn)
    _check_graph(attn)
    os.environ[ENV] = "1"
    assert attn0._packed_lora_a_weights() is None
    print("ok layer 0 (no v_lora) keeps eager path", flush=True)
    print("ALL PACKED LORA-A CHECKS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
