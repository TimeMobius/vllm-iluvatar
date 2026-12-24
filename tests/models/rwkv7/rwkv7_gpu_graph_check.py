# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""GPU checks for RWKV7 packed varlen prefill and private decode CUDA graph.

Uses a tiny synthetic RWKV7 (H=1, K=V=64, 2 layers, FP32) so the check runs
quickly on any GPU and exercises the same Triton kernels and graph code paths
as XiaoKe-5.  Run in the SDK 5.0.0 container:

    PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_gpu_graph_check.py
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
from vllm.forward_context import set_forward_context
from vllm.v1.attention.backends.linear_attn import LinearAttentionMetadata

from vllm_iluvatar.models.rwkv7.configuration_rwkv7 import RWKV7Config
from vllm_iluvatar.models.rwkv7.model import RWKV7Model


def _build_model():
    cfg = RWKV7Config(
        hidden_size=64,
        num_hidden_layers=2,
        head_dim=64,
        num_heads=1,
        decay_low_rank_dim=8,
        a_low_rank_dim=8,
        v_low_rank_dim=4,
        gate_low_rank_dim=16,
        intermediate_size=128,
        vocab_size=256,
        value_dim=[64, 64],
        max_position_embeddings=256,
        norm_first=True,
        norm_bias=True,
    )
    vc = VllmConfig()
    with set_current_vllm_config(vc):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method="tcp://127.0.0.1:29571",
            backend="nccl",
        )
        initialize_model_parallel(tensor_model_parallel_size=1)
        model = RWKV7Model(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=cfg, dtype=torch.float32),
                cache_config=None,
                quant_config=None,
            ),
            prefix="model",
        )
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


def _new_meta(
    num_seqs: int,
    lens: list[int],
    state_slots: list[int],
    seq_lens: list[int] | None = None,
):
    cu = [0]
    for length in lens:
        cu.append(cu[-1] + length)
    return LinearAttentionMetadata(
        num_prefills=num_seqs,
        num_prefill_tokens=sum(lens),
        num_decodes=0,
        num_decode_tokens=0,
        query_start_loc=torch.tensor(cu, dtype=torch.int32, device="cuda"),
        seq_lens=torch.tensor(
            lens if seq_lens is None else seq_lens,
            dtype=torch.int32,
            device="cuda",
        ),
        state_indices_tensor=torch.tensor(
            state_slots, dtype=torch.int32, device="cuda"
        ),
    )


def _bind_caches(model, slots: int = 8):
    H, K, V = 1, 64, 64
    for layer in model.layers:
        layer.kv_cache = (
            torch.zeros(slots, 64, device="cuda", dtype=torch.float32),
            torch.zeros(slots, H, K, V, device="cuda", dtype=torch.float32),
            torch.zeros(slots, 64, device="cuda", dtype=torch.float32),
        )


def _random_states(model, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for layer in model.layers:
        kv = layer.kv_cache
        kv[0].copy_(torch.randn(kv[0].shape, generator=gen, device="cuda"))
        kv[1].copy_(torch.randn(kv[1].shape, generator=gen, device="cuda"))
        kv[2].copy_(torch.randn(kv[2].shape, generator=gen, device="cuda"))


def _run_prefill(model, vc, ids, meta):
    md = {layer.prefix: meta for layer in model.layers}
    with set_forward_context(md, vc, num_tokens=ids.numel()):
        with torch.no_grad():
            return model(input_ids=ids, positions=torch.arange(ids.numel(), device="cuda"))


def _run_decode(model, vc, ids, slots):
    meta = LinearAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=ids.numel(),
        num_decode_tokens=ids.numel(),
        query_start_loc=torch.arange(
            ids.numel() + 1, dtype=torch.int32, device="cuda"
        ),
        seq_lens=torch.full((ids.numel(),), 8, dtype=torch.int32, device="cuda"),
        state_indices_tensor=torch.tensor(
            slots, dtype=torch.int32, device="cuda"
        ),
    )
    md = {layer.prefix: meta for layer in model.layers}
    with set_forward_context(md, vc, num_tokens=ids.numel()):
        with torch.no_grad():
            return model(input_ids=ids, positions=torch.arange(ids.numel(), device="cuda"))


def _check_varlen_prefill(model, vc):
    ids = torch.randint(0, 256, (12,), device="cuda")
    for label, seq_lens in (("fresh", None), ("initial", [5 + 3, 7 + 5])):
        meta = _new_meta(2, [5, 7], [2, 5], seq_lens=seq_lens)
        _bind_caches(model)
        _random_states(model, 11)
        os.environ["RWKV7_USE_VARLEN_PREFILL"] = "0"
        out_fallback = _run_prefill(model, vc, ids, meta).clone()
        state_fallback = [
            tuple(t.clone() for t in layer.kv_cache) for layer in model.layers
        ]
        _bind_caches(model)
        _random_states(model, 11)
        os.environ["RWKV7_USE_VARLEN_PREFILL"] = "1"
        out_varlen = _run_prefill(model, vc, ids, meta).clone()
        out_diff = (out_fallback - out_varlen).abs().max().item()
        state_diff = max(
            (a - b).abs().max().item()
            for fa, fb in zip(
                state_fallback, (layer.kv_cache for layer in model.layers)
            )
            for a, b in zip(fa, fb)
        )
        print(
            f"ok varlen prefill ({label}) vs per-seq fallback: "
            f"out={out_diff:.3e} state={state_diff:.3e}"
        )
        assert out_diff < 1e-4 and state_diff < 1e-4




def _check_prefill_graph(model, vc):
    """Private prefill CUDA graph: single/multi request, padded buckets,
    fresh and continuation (has_initial) prefills."""

    def _clone_states():
        return [tuple(t.clone() for t in layer.kv_cache) for layer in model.layers]

    def _max_state_diff(ref):
        return max(
            (a - b).abs().max().item()
            for fa, fb in zip(ref, (layer.kv_cache for layer in model.layers))
            for a, b in zip(fa, fb)
        )

    os.environ["RWKV7_USE_VARLEN_PREFILL"] = "1"
    cases = [
        ("single fresh T=12", 12, _new_meta(1, [12], [2], seq_lens=None), 1),
        ("single continuation T=5", 5, _new_meta(1, [5], [4], seq_lens=[9]), 1),
        (
            "packed fresh 5+7",
            12,
            _new_meta(2, [5, 7], [2, 5], seq_lens=None),
            2,
        ),
        (
            "packed continuation 5+7",
            12,
            _new_meta(2, [5, 7], [2, 5], seq_lens=[8, 12]),
            2,
        ),
    ]
    # Bind caches once: captured graphs hold pointers to these tensors, just
    # like MambaBase.bind_kv_cache() does for the real model.
    _bind_caches(model)
    model._prefill_graph_max_seqs = max(2, model._prefill_graph_max_seqs)
    for label, total, meta, num_prefills in cases:
        ids = torch.randint(0, 256, (total,), device="cuda")
        model._prefill_graph_disabled = True
        _random_states(model, 31 + num_prefills)
        out_eager = _run_prefill(model, vc, ids, meta).clone()
        state_eager = _clone_states()

        _random_states(model, 31 + num_prefills)
        model._prefill_graph_disabled = False
        out_graph = _run_prefill(model, vc, ids, meta).clone()
        out_diff = (out_eager - out_graph).abs().max().item()
        state_diff = _max_state_diff(state_eager)
        bucket = next(
            b for b in model._prefill_graph_sizes if b >= total
        )
        cached = (num_prefills, bucket) in model._prefill_graphs
        print(
            f"ok prefill graph ({label}): out={out_diff:.3e} "
            f"state={state_diff:.3e} bucket={bucket} cached={cached}"
        )
        assert cached, f"prefill graph for {label} was not captured"
        assert out_diff <= 1e-4 and state_diff <= 1e-4


def _check_decode_graph(model, vc):
    # Capture graphs for batch 1 and 2, then compare against eager with the
    # same initial states and a fresh slot mapping.
    for num, slots in ((1, [3]), (2, [1, 6]), (2, [4, 7])):
        ids = torch.randint(0, 256, (num,), device="cuda")
        _bind_caches(model)
        _random_states(model, 21 + num)
        model._decode_graph_disabled = True
        model._decode_graphs.clear()
        out_eager = _run_decode(model, vc, ids, slots).clone()
        state_eager = [
            tuple(t.clone() for t in layer.kv_cache) for layer in model.layers
        ]
        _bind_caches(model)
        _random_states(model, 21 + num)
        model._decode_graph_disabled = False
        out_graph = _run_decode(model, vc, ids, slots).clone()
        out_diff = (out_eager - out_graph).abs().max().item()
        state_diff = max(
            (a - b).abs().max().item()
            for fa, fb in zip(state_eager, (layer.kv_cache for layer in model.layers))
            for a, b in zip(fa, fb)
        )
        print(
            f"ok decode graph B={num} slots={slots}: out={out_diff:.3e} "
            f"state={state_diff:.3e} cached={list(model._decode_graphs)}"
        )
        assert out_diff <= 1e-4 and state_diff <= 1e-4




def _check_fast_prefill_gemm():
    """The optional torch.matmul fast path must match the vLLM linear layer
    and fall back for small batches and biased layers."""
    from vllm_iluvatar.models.rwkv7.model import _dispatch_linear

    torch.manual_seed(9)
    layer = torch.nn.Linear(128, 256, bias=False).cuda().to(torch.bfloat16)
    x = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    fast = _dispatch_linear(layer, x, True, 8)
    ref = _dispatch_linear(layer, x, False, 8)
    diff = (fast.float() - ref.float()).abs().max().item()
    assert diff <= 1e-2, diff
    # Below min_rows the regular layer path is used.
    small = x[:4]
    got = _dispatch_linear(layer, small, True, 8)
    ref_small = layer(small)
    assert (got.float() - ref_small.float()).abs().max().item() <= 1e-2
    # Bias is never skipped: the helper must fall back.
    layer_b = torch.nn.Linear(128, 256, bias=True).cuda().to(torch.bfloat16)
    got_b = _dispatch_linear(layer_b, x, True, 8)
    ref_b = layer_b(x)
    assert (got_b.float() - ref_b.float()).abs().max().item() <= 1e-2
    print("ok fast prefill GEMM dispatch")


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP: CUDA unavailable")
        return 0
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.float32)
    model, vc, _ = _build_model()
    _check_varlen_prefill(model, vc)
    _check_fast_prefill_gemm()
    _check_prefill_graph(model, vc)
    _check_decode_graph(model, vc)
    print("ALL GPU GRAPH/VARLEN CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
