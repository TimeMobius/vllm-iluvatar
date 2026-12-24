"""Model-level bitwise + CUDA graph check for decode residual fusion (13B).

Verifies that the cross-layer FFN residual-add fusion
(``RWKV7_USE_FUSED_RESIDUAL=1``, opt-in; default off) reproduces the
unfused path
bit-for-bit: outputs and all state caches for batch sizes 1/2/4/8/16 in eager
and CUDA graph capture/replay, with and without the initial-state mask.

The test is written to keep peak GPU memory low: the state caches are
regenerated from a fixed seed instead of being cloned, and only one reference
state snapshot is kept alive at a time.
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
from vllm_iluvatar.models.rwkv7.configuration_rwkv7 import RWKV7Config
from vllm_iluvatar.models.rwkv7.model import RWKV7Model

MODEL = "/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
SLOTS = 16
BATCHES = [int(x) for x in os.getenv("BATCHES", "1,2,4,8,16").split(",")]
STATE_SEED = 0


def main() -> None:
    os.environ.pop("RWKV7_USE_FUSED_LN_SHIFT", None)
    os.environ.pop("RWKV7_USE_FUSED_RESIDUAL", None)
    cfg = RWKV7Config.from_pretrained(MODEL)
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method="tcp://127.0.0.1:29598",
            backend="nccl",
        )
        initialize_model_parallel(tensor_model_parallel_size=1)
        model = RWKV7Model(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=cfg, dtype=torch.bfloat16),
                cache_config=None,
                quant_config=None,
            ),
            prefix="model",
        )
        with torch.no_grad():
            for name, prm in model.named_parameters():
                if "norm" in name and name.endswith("weight"):
                    prm.fill_(1.0)
                elif prm.dim() >= 2:
                    prm.normal_(0, 0.02)
                else:
                    prm.normal_(0, 0.05)
        H, K, V, hid = (
            cfg.num_heads,
            cfg.head_dim,
            cfg.value_dim[0] // cfg.num_heads,
            cfg.hidden_size,
        )

        def init_state():
            g = torch.Generator(device="cuda").manual_seed(STATE_SEED)
            for layer in model.layers:
                layer.kv_cache = (
                    torch.randn(
                        SLOTS, hid, generator=g, device="cuda", dtype=torch.float32
                    ).to(torch.bfloat16),
                    torch.randn(
                        SLOTS, H, K, V, generator=g, device="cuda", dtype=torch.float32
                    ),
                    torch.randn(
                        SLOTS, hid, generator=g, device="cuda", dtype=torch.float32
                    ).to(torch.bfloat16),
                )
            torch.cuda.synchronize()

        def snapshot():
            return [
                tuple(t.clone() for t in layer.kv_cache) for layer in model.layers
            ]

        def compare_states(a, b):
            mism = 0
            for la, lb in zip(a, b):
                for x, y in zip(la, lb):
                    mism += int((x != y).sum())
            return mism

        def legacy_body(ids, slot, has_initial=None):
            h = model.embed_tokens(ids)
            vf = None
            for layer in model.layers:
                h, vf = layer.forward_decode_indices(
                    h, vf, slot, has_initial=has_initial
                )
            return model.norm(h)

        def chain_body(ids, slot, has_initial=None):
            return model._forward_decode_residual_chain(
                model.embed_tokens(ids), slot, has_initial=has_initial
            )

        all_ok = True
        for B in BATCHES:
            ids = torch.randint(0, cfg.vocab_size, (B,), device="cuda")
            slot = torch.arange(B, dtype=torch.long, device="cuda")
            has_init = None
            if B == 4:
                has_init = torch.tensor(
                    [1, 0, 1, 0], device="cuda", dtype=torch.int8
                )

            init_state()
            os.environ.pop("RWKV7_USE_FUSED_RESIDUAL", None)
            with torch.no_grad():
                h = model.embed_tokens(ids)
                ready_default = model._decode_residual_chain_ready(h, slot)
            os.environ["RWKV7_USE_FUSED_RESIDUAL"] = "0"
            with torch.no_grad():
                h = model.embed_tokens(ids)
                ready_off = model._decode_residual_chain_ready(h, slot)
                out_off = legacy_body(ids, slot, has_init).clone()
                torch.cuda.synchronize()
                st_off = snapshot()

            init_state()
            os.environ["RWKV7_USE_FUSED_RESIDUAL"] = "1"
            with torch.no_grad():
                h = model.embed_tokens(ids)
                ready_on = model._decode_residual_chain_ready(h, slot)
                out_on = chain_body(ids, slot, has_init).clone()
                torch.cuda.synchronize()
            do = int((out_on != out_off).sum())
            ds = compare_states(snapshot(), st_off)
            print(
                f"B={B:2d} eager fusion on vs off: out_mism {do}/{out_on.numel()} "
                f"state_mism {ds} ready(default/off/on)="
                f"{ready_default}/{ready_off}/{ready_on}",
                flush=True,
            )
            all_ok = (
                all_ok
                and do == 0
                and ds == 0
                and not ready_default
                and not ready_off
                and ready_on
            )
            if has_init is not None:
                # The graph body runs unmasked; build unmasked references.
                del st_off
                init_state()
                os.environ["RWKV7_USE_FUSED_RESIDUAL"] = "0"
                with torch.no_grad():
                    out_off_g = legacy_body(ids, slot).clone()
                    torch.cuda.synchronize()
                    st_graph = snapshot()
                init_state()
                os.environ["RWKV7_USE_FUSED_RESIDUAL"] = "1"
                with torch.no_grad():
                    out_on_g = chain_body(ids, slot).clone()
                    torch.cuda.synchronize()
                do2 = int((out_on_g != out_off_g).sum())
                ds2 = compare_states(snapshot(), st_graph)
                print(
                    f"  B={B:2d} unmasked eager fusion on vs off: "
                    f"out_mism {do2}/{out_on_g.numel()} state_mism {ds2}",
                    flush=True,
                )
                all_ok = all_ok and do2 == 0 and ds2 == 0
            else:
                out_on_g, out_off_g, st_graph = out_on, out_off, st_off
            for mode, ref_out in (("on", out_on_g), ("off", out_off_g)):
                if mode == "off":
                    os.environ["RWKV7_USE_FUSED_RESIDUAL"] = "0"
                else:
                    os.environ["RWKV7_USE_FUSED_RESIDUAL"] = "1"
                init_state()
                gr = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(gr):
                    out_g = model._decode_graph_body(ids, slot)
                gr.replay()
                torch.cuda.synchronize()
                dg = int((out_g != ref_out).sum())
                dsg = compare_states(snapshot(), st_graph)
                print(
                    f"  graph {mode}: out_mism {dg}/{out_g.numel()} "
                    f"state_mism {dsg}",
                    flush=True,
                )
                all_ok = all_ok and dg == 0 and dsg == 0
                del gr, out_g
            os.environ.pop("RWKV7_USE_FUSED_RESIDUAL", None)
            del st_graph
            torch.cuda.empty_cache()
        print(
            "RESIDUAL CHAIN BITWISE PASS" if all_ok else "RESIDUAL CHAIN FAIL",
            flush=True,
        )
        assert all_ok


if __name__ == "__main__":
    main()
