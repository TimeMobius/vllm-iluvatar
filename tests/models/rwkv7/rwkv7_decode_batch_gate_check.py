# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""GPU checks for RWKV7 decode batch-size gates and fused-state parity.

The fused LoRA A4 kernel re-reads the whole x[bsz, hidden] tile per output
row and therefore loses to the vendor split-K GEMVs from bsz >= 8 on
(B=8: 144 vs 61 us, B=16: 298 vs 63 us per layer), so both the model dispatch
and the Triton wrappers cap it with ``RWKV7_FUSED_LORA_MAX_BATCH`` (default
4).  The fused kk_pre+T1+epilogue state kernel is capped the same way by
``RWKV7_FUSED_STATE_MAX_BATCH`` (default 4).

This check verifies:
  * tiny bf16 model parity: default (fused LoRA+state) vs all-off for
    B=1/2/4 (small 1-ulp fold differences) and *bitwise* equality for
    B=8/16, where both gates fall back to the original vendor/3-kernel path;
  * bitwise parity of the fused state kernel path (kk_pre folded into
    T1+epilogue, vendor LoRA) vs all-off at every batch size, proving the
    kk fold itself is numerically identical;
  * the env threshold boundary (B=4 with ``RWKV7_FUSED_LORA_MAX_BATCH=2``) and
    state threshold (B=4 with ``RWKV7_FUSED_STATE_MAX_BATCH=2`` -> vendor
    state chain bitwise);
  * CUDA-graph capture/replay of the gate fallback at B=8.

Run in the SDK 5.0.0 container:

    PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_decode_batch_gate_check.py
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rwkv7_gpu_fusion_check as fg

DEV = "cuda"
_GATE_ENVS = (
    "RWKV7_USE_FUSED_LORA",
    "RWKV7_USE_FUSED_LORA_B4",
    "RWKV7_USE_FUSED_STATE",
    "RWKV7_USE_FUSED_LN_SHIFT",
    "RWKV7_FUSED_LORA_MAX_BATCH",
    "RWKV7_FUSED_STATE_MAX_BATCH",
    "RWKV7_USE_PACKED_LORA_A_LARGE_BATCH",
)


def _clear_env() -> None:
    for key in _GATE_ENVS:
        os.environ.pop(key, None)


def _default_flags() -> None:
    _clear_env()
    os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "0"
    # Keep this check on the original B>4 vendor-A fallback; the packed and
    # fused large-batch paths have separate checks
    # (rwkv7_gpu_lora_packed_check.py / rwkv7_gpu_lora_large_check.py), and on
    # torch 2.13 the fused sigmoid may differ by one bf16 ulp on rare ties.
    os.environ["RWKV7_USE_PACKED_LORA_A_LARGE_BATCH"] = "0"
    os.environ["RWKV7_USE_FUSED_LORA_LARGE_BATCH"] = "0"


def _off_flags() -> None:
    _clear_env()
    os.environ["RWKV7_USE_FUSED_LORA"] = "0"
    os.environ["RWKV7_USE_FUSED_LORA_B4"] = "0"
    os.environ["RWKV7_USE_FUSED_STATE"] = "0"
    os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "0"
    os.environ["RWKV7_USE_PACKED_LORA_A_LARGE_BATCH"] = "0"
    os.environ["RWKV7_USE_FUSED_LORA_LARGE_BATCH"] = "0"


def _maxdiff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def _state_maxdiff(sa, sb) -> float:
    return max(
        (a.float() - b.float()).abs().max().item()
        for fa, fb in zip(sa, sb)
        for a, b in zip(fa, fb)
    )


def test_model_gate_and_state_parity() -> None:
    # Gate/fallback bitwise checks isolate the B<=4 fused paths; the large
    # batch fused sigmoid has its own check (and rare 1-ulp ties on torch 2.13).
    os.environ["RWKV7_USE_FUSED_LORA_LARGE_BATCH"] = "0"
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model, vc, _ = fg._build_bf16_model()
    model._decode_graph_disabled = True

    for bsz in (1, 2, 4, 8, 16):
        ids = torch.randint(0, 256, (bsz,), device=DEV)
        slots = list(range(4, 4 + bsz))
        fg._bind_bf16_caches(model, seed=7 + bsz)
        snap = fg._snapshot(model)

        # All fused paths off.
        _off_flags()
        fg._clear_lora_cache(model)
        fg._restore(model, snap)
        out_off = fg._run_decode(model, vc, ids, slots)
        state_off = fg._snapshot(model)

        # Defaults: fused LoRA+state for B<=4, vendor/3-kernel fallback for B>4.
        _default_flags()
        fg._clear_lora_cache(model)
        fg._restore(model, snap)
        out_on = fg._run_decode(model, vc, ids, slots)
        state_on = fg._snapshot(model)

        out_diff = _maxdiff(out_off, out_on)
        state_diff = _state_maxdiff(state_off, state_on)
        exact = (out_off == out_on).float().mean().item() * 100
        print(
            f"  B={bsz:2d} default vs off: exact={exact:.2f}% "
            f"out={out_diff:.3e} state={state_diff:.3e}",
            flush=True,
        )
        if bsz <= 4:
            fg._ok(f"default_gate_out B={bsz}", out_diff, 2e-2)
            fg._ok(f"default_gate_state B={bsz}", state_diff, 2e-2)
        else:
            assert out_diff == 0.0 and state_diff == 0.0, (
                f"B={bsz} gate fallback must be bitwise identical to all-off"
            )

        # Fused state kernel only (kk_pre folded into T1+epilogue, vendor LoRA):
        # must be bitwise identical to the off path at every batch size.
        _clear_env()
        os.environ["RWKV7_USE_FUSED_LORA"] = "0"
        os.environ["RWKV7_USE_FUSED_LORA_B4"] = "0"
        os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "0"
        fg._clear_lora_cache(model)
        fg._restore(model, snap)
        out_state = fg._run_decode(model, vc, ids, slots)
        state_s = fg._snapshot(model)
        assert (out_state == out_off).all(), (
            f"B={bsz} fused-state kk fold differs from 3-kernel chain: "
            f"{_maxdiff(out_state, out_off):.3e}"
        )
        assert _state_maxdiff(state_s, state_off) == 0.0
        print(f"  B={bsz:2d} fused-state-only bitwise == off", flush=True)

        # Threshold boundary: B=4 with LoRA cap 2 must equal the state-only
        # (vendor LoRA) path bitwise; B=4 with state cap 2 must equal the
        # all-off 3-kernel chain bitwise (with FUSED_LORA off for clean check).
        if bsz == 4:
            _clear_env()
            os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "0"
            os.environ["RWKV7_FUSED_LORA_MAX_BATCH"] = "2"
            fg._clear_lora_cache(model)
            fg._restore(model, snap)
            out_cap = fg._run_decode(model, vc, ids, slots)
            assert (out_cap == out_state).all(), (
                f"B=4 lora cap 2 should fall back to vendor bitwise: "
                f"{_maxdiff(out_cap, out_state):.3e}"
            )
            print("  B= 4 lora cap 2 falls back to vendor bitwise", flush=True)
            _clear_env()
            os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "0"
            os.environ["RWKV7_USE_FUSED_LORA"] = "0"
            os.environ["RWKV7_USE_FUSED_LORA_B4"] = "0"
            os.environ["RWKV7_FUSED_STATE_MAX_BATCH"] = "2"
            fg._clear_lora_cache(model)
            fg._restore(model, snap)
            out_scap = fg._run_decode(model, vc, ids, slots)
            assert (out_scap == out_off).all(), (
                f"B=4 state cap 2 should fall back to 3-kernel bitwise: "
                f"{_maxdiff(out_scap, out_off):.3e}"
            )
            print("  B= 4 state cap 2 falls back to 3-kernel bitwise", flush=True)

        # CUDA-graph capture/replay of the B=8 gate fallback equals a single
        # eager decode step from the same state snapshot.
        if bsz == 8:
            _default_flags()
            fg._clear_lora_cache(model)
            fg._restore(model, snap)
            out_single = fg._run_decode(model, vc, ids, slots, single=True)
            fg._clear_lora_cache(model)
            fg._restore(model, snap)
            graph, out_graph = fg._run_decode(
                model, vc, ids, slots, capture_graph=True
            )
            fg._restore(model, snap)
            graph.replay()
            torch.cuda.synchronize()
            assert (out_graph == out_single).all(), (
                f"B=8 graph replay differs from eager: "
                f"{_maxdiff(out_graph, out_single):.3e}"
            )
            print("  B= 8 gate fallback CUDA-graph replay bitwise == eager", flush=True)

    _default_flags()
    print("ok model_gate_and_state_parity", flush=True)


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP: CUDA unavailable")
        return 0
    torch.set_default_device(DEV)
    torch.set_default_dtype(torch.float32)
    test_model_gate_and_state_parity()
    _clear_env()
    print("ALL DECODE BATCH GATE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
