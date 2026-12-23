"""Bitwise checks for the B>4 decode LoRA activation/epilogue kernels.

Verifies the two fused elementwise kernels against the eager PyTorch ops and
checks a random 13B decode step at B=8 is bitwise identical with
``RWKV7_USE_FUSED_LORA_LARGE_BATCH`` unset (default on) and set to 0.
The packed LoRA-A GEMM path is disabled here so this remains a check of the
bitwise activation/epilogue fusion; see ``rwkv7_gpu_lora_packed_check.py``.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import torch

from vllm_iluvatar.models.rwkv7 import triton_ops as tops

DEV = "cuda"
MODEL = "/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
SCALE = -0.6065306597126334


def _check_kernels() -> None:
    torch.manual_seed(0)
    for n in (1, 7, 192, 4096):
        w = (torch.randn(n, device=DEV) * 2).to(torch.bfloat16)
        g = (torch.randn(n + 13, device=DEV) * 2).to(torch.bfloat16)
        act = tops.rwkv7_lora_act_wg(w, g)
        assert act is not None
        assert torch.equal(act[0], torch.tanh(w))
        assert torch.equal(act[1], torch.sigmoid(g))
        w_raw = (torch.randn(n, device=DEV) * 2).to(torch.bfloat16)
        a_raw = (torch.randn(n, device=DEV) * 2).to(torch.bfloat16)
        v_raw = (torch.randn(n, device=DEV) * 2).to(torch.bfloat16)
        v_proj = (torch.randn(n, device=DEV) * 2).to(torch.bfloat16)
        v_first = (torch.randn(n, device=DEV) * 2).to(torch.bfloat16)
        ep = tops.rwkv7_lora_epilogue_wav(w_raw, a_raw, v_raw, v_proj, v_first)
        assert ep is not None
        assert torch.equal(ep[0], SCALE * torch.sigmoid(w_raw))
        assert torch.equal(ep[1], torch.sigmoid(a_raw))
        assert torch.equal(ep[2], torch.lerp(v_proj, v_first, torch.sigmoid(v_raw)))
    print("ok LoRA large-batch kernels bitwise", flush=True)


def _check_model() -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_iluvatar.models.rwkv7.configuration_rwkv7 import RWKV7Config
    from vllm_iluvatar.models.rwkv7.model import RWKV7Model

    cfg = RWKV7Config.from_pretrained(MODEL)
    torch.set_default_device(DEV)
    torch.set_default_dtype(torch.bfloat16)
    os.environ["RWKV7_USE_PACKED_LORA_A_LARGE_BATCH"] = "0"
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0,
            distributed_init_method="tcp://127.0.0.1:29591", backend="nccl",
        )
        initialize_model_parallel(tensor_model_parallel_size=1)
        model = RWKV7Model(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=cfg, dtype=torch.bfloat16),
                cache_config=None, quant_config=None),
            prefix="model")
        with torch.no_grad():
            for name, prm in model.named_parameters():
                if "norm" in name and name.endswith("weight"):
                    prm.fill_(1.0)
                elif prm.dim() >= 2:
                    prm.normal_(0, 0.02)
                else:
                    prm.normal_(0, 0.05)
        num_heads, head_dim = cfg.num_heads, cfg.head_dim
        value_dim = cfg.value_dim[0] // num_heads
        hidden = cfg.hidden_size
        gen = torch.Generator(device=DEV).manual_seed(0)
        originals = []
        for layer in model.layers:
            kv = (
                torch.randn(8, hidden, generator=gen, device=DEV, dtype=torch.float32).to(torch.bfloat16),
                torch.randn(8, num_heads, head_dim, value_dim, generator=gen, device=DEV, dtype=torch.float32),
                torch.randn(8, hidden, generator=gen, device=DEV, dtype=torch.float32).to(torch.bfloat16),
            )
            layer.kv_cache = kv
            originals.append(tuple(t.clone() for t in kv))
        model._decode_graph_disabled = True
        B = 8
        ids = torch.randint(0, cfg.vocab_size, (B,), device=DEV)
        slot = torch.arange(B, dtype=torch.long, device=DEV)

        def run():
            for layer, orig in zip(model.layers, originals):
                for dst, src in zip(layer.kv_cache, orig):
                    dst.copy_(src)
            with torch.no_grad():
                h = model.embed_tokens(ids)
                vf = None
                for layer in model.layers:
                    h, vf = layer.forward_decode_indices(h, vf, slot)
                out = model.norm(h).clone()
            states = [tuple(t.clone() for t in layer.kv_cache) for layer in model.layers]
            return out, states

        os.environ.pop("RWKV7_USE_FUSED_LORA_LARGE_BATCH", None)
        out_on, st_on = run()
        os.environ["RWKV7_USE_FUSED_LORA_LARGE_BATCH"] = "0"
        out_off, st_off = run()
        os.environ.pop("RWKV7_USE_FUSED_LORA_LARGE_BATCH", None)
        assert torch.equal(out_on, out_off), "B=8 output differs"
        for la, lb in zip(st_on, st_off):
            for a, b in zip(la, lb):
                assert torch.equal(a, b), "B=8 state differs"
    print("ok LoRA large-batch model B=8 bitwise", flush=True)


def main() -> None:
    _check_kernels()
    _check_model()
    print("ALL LORA LARGE-BATCH CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
