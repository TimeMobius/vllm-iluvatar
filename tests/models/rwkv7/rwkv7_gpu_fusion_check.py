# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""GPU checks for the fused RWKV7 decode kernels and full decode graph.

Covers:
  * A4/B4 LoRA first/second-stage fusion (decode B=1) and folded epilogues
  * fused v = lerp(v_proj, v_first, sigmoid(v_raw))
  * fused kk_pre + T1 recurrent cache + epilogue (raw sigmoid flags, mask)
  * fused LayerNorm + token-shift mix (attention) and residual add + LN +
    shift/mix_k (FFN), including the initial-state mask
  * a tiny bf16 model exercising the whole fused decode path in eager and in
    a CUDA-graph capture (metadata path, has_initial int8 mask), with and
    without the env switches, plus private decode-graph capture.

Run inside the SDK 5.0.0 container with a GPU:

    PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_gpu_fusion_check.py
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.v1.attention.backends.linear_attn import LinearAttentionMetadata

from vllm_iluvatar.models.rwkv7 import triton_ops as ops
from vllm_iluvatar.models.rwkv7.configuration_rwkv7 import RWKV7Config
from vllm_iluvatar.models.rwkv7.model import RWKV7Model

DEV = "cuda"
FUSED_ENV = (
    "RWKV7_USE_FUSED_LORA",
    "RWKV7_USE_FUSED_LN_SHIFT",
    "RWKV7_USE_FUSED_STATE",
    "RWKV7_USE_PACKED_LORA_A_LARGE_BATCH",
)


def _ok(name: str, diff: float, tol: float) -> None:
    print(f"ok {name}: {diff:.3e} (tol {tol:g})", flush=True)
    assert diff <= tol, f"{name}: diff {diff} > {tol}"


def _set_fused(enabled: bool, ln: bool = False) -> None:
    # The B>4 packed LoRA-A path has its own GPU check; keep the legacy
    # fusion checks on the per-branch vendor path so their tolerances and
    # bitwise expectations remain well defined.
    os.environ["RWKV7_USE_PACKED_LORA_A_LARGE_BATCH"] = "0"
    for key in ("RWKV7_USE_FUSED_LORA", "RWKV7_USE_FUSED_STATE"):
        if enabled:
            os.environ.pop(key, None)
        else:
            os.environ[key] = "0"
    if ln:
        os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "1"
    else:
        os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "0"


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16)


def _sigmoid_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.float().sigmoid().to(torch.bfloat16)


def _tanh_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.float().tanh().to(torch.bfloat16)


def test_lora_fusion() -> None:
    torch.manual_seed(0)
    k = 4096
    n = 4096
    ranks = (192, 192, 128, 384)
    xw, xa, xv, xg = [
        torch.randn(1, k, device=DEV, dtype=torch.bfloat16) for _ in range(4)
    ]
    # build weights in a stable order
    weights = []
    for r in ranks:
        weights.append(torch.randn(r, k, device=DEV, dtype=torch.bfloat16) * 0.02)
        weights.append(torch.randn(n, r, device=DEV, dtype=torch.bfloat16) * 0.02)
    w_a, a_a, v_a, g_a = weights[0], weights[2], weights[4], weights[6]
    w_b, a_b, v_b, g_b = weights[1], weights[3], weights[5], weights[7]
    w_bias = torch.randn(n, device=DEV, dtype=torch.bfloat16) * 0.05
    a_bias = torch.randn(n, device=DEV, dtype=torch.bfloat16) * 0.05
    v_bias = torch.randn(n, device=DEV, dtype=torch.bfloat16) * 0.05
    v_proj = torch.randn(1, n, device=DEV, dtype=torch.bfloat16)
    v_first = torch.randn(1, n, device=DEV, dtype=torch.bfloat16)

    # torch reference following the model's bf16 rounding points
    def lin(x, w, b=None):
        if b is None:
            return (x.float() @ w.float().t()).to(torch.bfloat16)
        return (x.float() @ w.float().t() + b.float()).to(torch.bfloat16)

    ref_w = (_sigmoid_bf16(lin(_tanh_bf16(lin(xw, w_a)), w_b, w_bias)).float() * ops.LOG_DECAY_SCALE_T).to(torch.bfloat16)
    ref_a = _sigmoid_bf16(lin(lin(xa, a_a), a_b, a_bias))
    ref_v = torch.lerp(
        v_proj, v_first, _sigmoid_bf16(lin(lin(xv, v_a), v_b, v_bias))
    )
    ref_g = lin(_sigmoid_bf16(lin(xg, g_a)), g_b)
    ref = (ref_w, ref_a, ref_v, ref_g)

    full = ops.rwkv7_lora_decode(
        xw, xa, xv, xg,
        w_a, w_b, w_bias, a_a, a_b, a_bias, v_a, v_b, v_bias, g_a, g_b,
        v_proj, v_first,
    )
    assert full is not None, "fused LoRA path unexpectedly unavailable"
    for name, got, want in zip("wavg", full, ref):
        exact = (got == want).float().mean().item() * 100
        diff = (got.float() - want.float()).abs().max().item()
        print(f"  lora {name}: exact={exact:.2f}% max={diff:.3e}", flush=True)
        _ok(f"lora_{name}", diff, 2e-2)

    # folded v sigmoid+lerp alone
    v_raw = torch.randn(1, n, device=DEV, dtype=torch.bfloat16)
    v_ref = torch.lerp(v_proj, v_first, _sigmoid_bf16(v_raw))
    v_got = ops.rwkv7_v_sigmoid_lerp(v_raw, v_proj, v_first)
    assert v_got is not None
    _ok("v_sigmoid_lerp", (v_got.float() - v_ref.float()).abs().max().item(), 1e-2)


def test_fused_state() -> None:
    torch.manual_seed(1)
    scale = ops.LOG_DECAY_SCALE_T
    for bsz, raw_flags, masked in (
        (1, (False, False), False),
        (2, (True, True), True),
        (4, (True, True), True),
        (8, (False, False), True),
        (16, (True, True), True),
    ):
        h, d, vd = 64, 64, 64
        slots = bsz + 3
        cache = torch.randn(slots, h, d, vd, device=DEV, dtype=torch.float32)
        cache_ref = cache.clone()
        slot_ids = torch.randperm(slots, device=DEV)[:bsz].to(torch.int64)
        has_initial = None
        if masked:
            has_initial = torch.tensor(
                [1 if i % 2 == 0 else 0 for i in range(bsz)],
                device=DEV, dtype=torch.int8,
            )
        w_raw = torch.randn(bsz, h, d, device=DEV, dtype=torch.bfloat16)
        a_raw = torch.randn(bsz, h, d, device=DEV, dtype=torch.bfloat16)
        k_raw = torch.randn(bsz, h, d, device=DEV, dtype=torch.bfloat16)
        k_k = (torch.randn(h, d, device=DEV) * 0.1).to(torch.bfloat16)
        k_a = (torch.randn(h, d, device=DEV) * 0.1).to(torch.bfloat16)
        v = torch.randn(bsz, h, vd, device=DEV, dtype=torch.bfloat16)
        r = torch.randn(bsz, h, d, device=DEV, dtype=torch.bfloat16)
        g = torch.randn(bsz, h * vd, device=DEV, dtype=torch.bfloat16)
        r_k = torch.randn(h, d, device=DEV)
        nw = torch.randn(h * vd, device=DEV) * 0.1 + 1.0
        nb = torch.randn(h * vd, device=DEV) * 0.05
        eps = 64 * 1e-5
        raw_w, raw_a = raw_flags
        w_act = (_sigmoid_bf16(w_raw).float() * scale).to(torch.bfloat16) if raw_w else w_raw
        a_act = _sigmoid_bf16(a_raw) if raw_a else a_raw
        kk_pre = ops.rwkv7_kk_pre(k_raw, k_k, a_act, k_a)
        assert kk_pre is not None
        k_ref, kk_ref = kk_pre
        rec = ops.rwkv7_recurrent_t1_cache(
            cache_ref, slot_ids, w_act, kk_ref, a_act, k_ref, v, r,
            has_initial=has_initial,
        )
        assert rec is not None
        ep = ops.rwkv7_epilogue(rec, r, k_ref, v, r_k, nw, nb, g, eps, torch.bfloat16)
        out = ops.rwkv7_decode_t1_epilogue_cache(
            cache, slot_ids, w_raw, k_raw, a_raw, k_k, k_a, v, r, g,
            r_k, nw, nb, eps, has_initial=has_initial,
            sigmoid_w=raw_w, sigmoid_a=raw_a,
        )
        assert out is not None and ep is not None
        _ok(
            f"state_out B={bsz} raw={raw_flags} mask={masked}",
            (out.float() - ep.float()).abs().max().item(),
            1e-5,
        )
        _ok(
            f"state_cache B={bsz} raw={raw_flags} mask={masked}",
            (cache - cache_ref).abs().max().item(),
            1e-6,
        )


def test_ln_shift() -> None:
    os.environ["RWKV7_USE_FUSED_LN_SHIFT"] = "1"
    torch.manual_seed(2)
    h = 4096
    slots = 32
    w = (torch.randn(h, device=DEV) * 0.1 + 1.0).to(torch.bfloat16)
    bias = (torch.randn(h, device=DEV) * 0.05).to(torch.bfloat16)
    eps = 1e-5
    ln = torch.nn.LayerNorm(h, eps=eps, elementwise_affine=True, bias=True).to(
        DEV
    ).to(torch.bfloat16)
    with torch.no_grad():
        ln.weight.copy_(w)
        ln.bias.copy_(bias)
    for bsz in (1, 4, 16):
        hidden = torch.randn(bsz, h, device=DEV, dtype=torch.bfloat16)
        cache = torch.randn(slots, h, device=DEV, dtype=torch.bfloat16)
        cache_ref = cache.clone()
        slot_ids = torch.randperm(slots, device=DEV)[:bsz].to(torch.int64)
        xs = [torch.randn(h, device=DEV, dtype=torch.bfloat16) for _ in range(6)]
        xr, xw, xk, xv, xa, xg = xs
        with torch.no_grad():
            normed = ln(hidden)
            ref = ops.rwkv7_decode_shift_mix6(
                cache_ref, slot_ids, normed, xr, xw, xk, xv, xa, xg
            )
            got = ops.rwkv7_decode_ln_shift_mix6(
                hidden, w, bias, eps, cache, slot_ids,
                xr, xw, xk, xv, xa, xg,
            )
        assert got is not None and ref is not None
        diff = max((a.float() - b.float()).abs().max().item() for a, b in zip(got, ref))
        _ok(f"ln_shift_mix6 B={bsz} out", diff, 5e-2)
        _ok(
            f"ln_shift_mix6 B={bsz} cache",
            (cache.float() - cache_ref.float()).abs().max().item(),
            5e-2,
        )
        # add + LN + shift_mix_k
        attn_out = torch.randn(bsz, h, device=DEV, dtype=torch.bfloat16)
        cache = torch.randn(slots, h, device=DEV, dtype=torch.bfloat16)
        cache_ref = cache.clone()
        with torch.no_grad():
            hm_ref = hidden + attn_out
            ffn_in = ln(hm_ref)
            mixed_ref = ops.rwkv7_decode_shift_mix_k(
                cache_ref, slot_ids, ffn_in, xk
            )
            fused = ops.rwkv7_decode_add_ln_shift_mix_k(
                hidden, attn_out, w, bias, eps, cache, slot_ids, xk
            )
        assert fused is not None and mixed_ref is not None
        hm_got, mixed_got = fused
        _ok(
            f"add_ln_shift_k B={bsz} hidden",
            (hm_got.float() - hm_ref.float()).abs().max().item(),
            1e-4,
        )
        _ok(
            f"add_ln_shift_k B={bsz} mixed",
            (mixed_got.float() - mixed_ref.float()).abs().max().item(),
            5e-2,
        )
        _ok(
            f"add_ln_shift_k B={bsz} cache",
            (cache.float() - cache_ref.float()).abs().max().item(),
            5e-2,
        )

        # has_initial mask (int8) vs masked reference
        hi = torch.tensor(
            [1 if i % 2 == 0 else 0 for i in range(bsz)],
            device=DEV, dtype=torch.int8,
        )
        cache = torch.randn(slots, h, device=DEV, dtype=torch.bfloat16)
        cache_ref = cache.clone()
        with torch.no_grad():
            masked = cache_ref.index_select(0, slot_ids).clone()
            masked = torch.where(
                hi[:, None] != 0, masked, torch.zeros_like(masked)
            )
            cache_ref.index_copy_(0, slot_ids, masked)
            normed = ln(hidden)
            ref = ops.rwkv7_decode_shift_mix6(
                cache_ref, slot_ids, normed, xr, xw, xk, xv, xa, xg,
                has_initial=hi,
            )
            got = ops.rwkv7_decode_ln_shift_mix6(
                hidden, w, bias, eps, cache, slot_ids,
                xr, xw, xk, xv, xa, xg, has_initial=hi,
            )
        assert got is not None and ref is not None
        diff = max((a.float() - b.float()).abs().max().item() for a, b in zip(got, ref))
        _ok(f"ln_shift_mix6 B={bsz} masked out", diff, 5e-2)
        _ok(
            f"ln_shift_mix6 B={bsz} masked cache",
            (cache.float() - cache_ref.float()).abs().max().item(),
            5e-2,
        )


def _build_bf16_model():
    cfg = RWKV7Config(
        hidden_size=512,
        num_hidden_layers=2,
        head_dim=64,
        num_heads=8,
        decay_low_rank_dim=64,
        a_low_rank_dim=64,
        v_low_rank_dim=32,
        gate_low_rank_dim=96,
        intermediate_size=1024,
        vocab_size=256,
        value_dim=[512, 512],
        max_position_embeddings=256,
        norm_first=True,
        norm_bias=True,
    )
    vc = VllmConfig()
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(vc):
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method="tcp://127.0.0.1:29572",
                backend="nccl",
            )
            initialize_model_parallel(tensor_model_parallel_size=1)
            model = RWKV7Model(
                vllm_config=SimpleNamespace(
                    model_config=SimpleNamespace(
                        hf_config=cfg, dtype=torch.bfloat16
                    ),
                    cache_config=None,
                    quant_config=None,
                ),
                prefix="model",
            )
    finally:
        torch.set_default_dtype(old_dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight") or ".g_norm.weight" in name:
                param.fill_(1.0)
            elif param.dim() >= 2:
                param.normal_(0, 0.02)
            else:
                param.normal_(0, 0.05)
    model.eval()
    return model, vc, cfg


def _bind_bf16_caches(model, slots: int = 32, seed: int = 3) -> None:
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for layer in model.layers:
        layer.kv_cache = (
            torch.randn(slots, 512, generator=gen, device=DEV, dtype=torch.float32).to(torch.bfloat16),
            torch.randn(slots, 8, 64, 64, generator=gen, device=DEV, dtype=torch.float32),
            torch.randn(slots, 512, generator=gen, device=DEV, dtype=torch.float32).to(torch.bfloat16),
        )


def _make_meta(ids: torch.Tensor, slots: list[int], seq_len: int = 8):
    bsz = ids.numel()
    return LinearAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=bsz,
        num_decode_tokens=bsz,
        query_start_loc=torch.arange(bsz + 1, dtype=torch.int32, device=DEV),
        seq_lens=torch.full((bsz,), seq_len, dtype=torch.int32, device=DEV),
        state_indices_tensor=torch.tensor(slots, dtype=torch.int32, device=DEV),
    )


def _run_decode(model, vc, ids, slots, capture_graph=False, single=False, seq_len=8):
    meta = _make_meta(ids, slots, seq_len=seq_len)
    md = {layer.prefix: meta for layer in model.layers}
    pos = torch.arange(ids.numel(), device=DEV)

    def fn():
        with set_forward_context(md, vc, num_tokens=ids.numel()):
            with torch.no_grad():
                out = model(input_ids=ids, positions=pos)
        return out

    if single:
        out = fn()
        torch.cuda.synchronize()
        return out.clone()
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    if not capture_graph:
        return fn().clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    torch.cuda.synchronize()
    return graph, out


def _snapshot(model):
    return [tuple(t.clone() for t in layer.kv_cache) for layer in model.layers]


def _restore(model, snap):
    for layer, src in zip(model.layers, snap):
        for dst, s in zip(layer.kv_cache, src):
            dst.copy_(s)


def _clear_lora_cache(model):
    for layer in model.layers:
        for name in ("_fused_lora_a", "_packed_lora_a"):
            try:
                delattr(layer.attn, name)
            except AttributeError:
                pass


def test_decode_paths() -> None:
    model, vc, _ = _build_bf16_model()
    model._decode_graph_disabled = True
    for bsz in (1, 2, 4, 8, 16):
        ids = torch.randint(0, 256, (bsz,), device=DEV)
        slots = list(range(4, 4 + bsz))
        _bind_bf16_caches(model, seed=7 + bsz)
        snap = _snapshot(model)

        _set_fused(False)
        _clear_lora_cache(model)
        _restore(model, snap)
        out_off = _run_decode(model, vc, ids, slots)
        state_off = _snapshot(model)

        _set_fused(True)
        _clear_lora_cache(model)
        _restore(model, snap)
        out_on = _run_decode(model, vc, ids, slots)
        state_on = _snapshot(model)
        diff = (out_off.float() - out_on.float()).abs().max().item()
        exact = (out_off == out_on).float().mean().item() * 100
        state_diff = max(
            (a.float() - b.float()).abs().max().item()
            for fa, fb in zip(state_off, state_on)
            for a, b in zip(fa, fb)
        )
        print(
            f"  bf16 decode B={bsz} fused vs off: exact={exact:.2f}% "
            f"out={diff:.3e} state={state_diff:.3e}",
            flush=True,
        )
        _ok(f"bf16_decode_out B={bsz}", diff, 2e-2)
        _ok(f"bf16_decode_state B={bsz}", state_diff, 2e-2)

        # Eager reference for the graph replay checks.
        _set_fused(True)
        _clear_lora_cache(model)
        _restore(model, snap)
        out_eager = _run_decode(model, vc, ids, slots, single=True)

        # CUDA-graph capture of the metadata path (mimics vLLM full-decode
        # graph) with the fused kernels active; replay must equal eager.
        _restore(model, snap)
        graph, out_graph = _run_decode(
            model, vc, ids, slots, capture_graph=True
        )
        _restore(model, snap)
        graph.replay()
        torch.cuda.synchronize()
        d_graph = (out_eager.float() - out_graph.float()).abs().max().item()
        print(
            f"  bf16 metadata-graph capture B={bsz}: replay vs eager "
            f"{d_graph:.3e}",
            flush=True,
        )
        _ok(f"bf16_capture B={bsz}", d_graph, 1e-2)

        # Private decode graph path (model.forward captures internally and
        # replays once from the restored request state).
        _restore(model, snap)
        model._decode_graphs.clear()
        model._decode_graph_disabled = False
        _set_fused(True)
        _clear_lora_cache(model)
        out_priv = _run_decode(model, vc, ids, slots, single=True)
        _ok(
            f"bf16_private_graph B={bsz}",
            (out_priv.float() - out_eager.float()).abs().max().item(),
            1e-2,
        )
        model._decode_graph_disabled = True

    # Fresh one-token prompt (seq_len == 1): every lane has has_initial=0, so
    # the state rows must be treated as zero.  Compare fused vs off.
    ids = torch.randint(0, 256, (1,), device=DEV)
    slots = [5]
    _bind_bf16_caches(model, seed=31)
    snap = _snapshot(model)
    _set_fused(False)
    _clear_lora_cache(model)
    _restore(model, snap)
    out_off = _run_decode(model, vc, ids, slots, seq_len=1)
    _set_fused(True)
    _clear_lora_cache(model)
    _restore(model, snap)
    out_on = _run_decode(model, vc, ids, slots, seq_len=1)
    d_fresh = (out_off.float() - out_on.float()).abs().max().item()
    print(f"  bf16 fresh-token (seq_len=1, mask=0) fused vs off: {d_fresh:.3e}", flush=True)
    _ok("bf16_fresh_token", d_fresh, 2e-2)

    # LN+shift fusion enabled (opt-in): fused vs off on a small batch.
    ids = torch.randint(0, 256, (2,), device=DEV)
    slots = [2, 6]
    _bind_bf16_caches(model, seed=41)
    snap = _snapshot(model)
    _set_fused(False)
    _clear_lora_cache(model)
    _restore(model, snap)
    out_off = _run_decode(model, vc, ids, slots)
    _set_fused(True, ln=True)
    _clear_lora_cache(model)
    _restore(model, snap)
    out_ln = _run_decode(model, vc, ids, slots)
    d_ln = (out_off.float() - out_ln.float()).abs().max().item()
    print(f"  bf16 LN+shift enabled B=2: fused vs off {d_ln:.3e}", flush=True)
    _ok("bf16_ln_shift", d_ln, 5e-2)
    _set_fused(True)


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP: CUDA unavailable")
        return 0
    torch.set_default_device(DEV)
    torch.set_default_dtype(torch.float32)
    test_lora_fusion()
    test_fused_state()
    test_ln_shift()
    test_decode_paths()
    print("ALL GPU FUSION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
