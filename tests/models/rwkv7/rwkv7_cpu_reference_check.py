# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""CPU reference check for the out-of-tree RWKV7 model.

Compares ``vllm_iluvatar.models.rwkv7`` against the HuggingFace reference
``modeling_rwkv7.py`` shipped with the XiaoKe checkpoints.  No GPU is needed:
vLLM's linear layers are initialised with a one-rank Gloo group and the model
is driven with synthetic ``LinearAttentionMetadata`` objects.

The script covers:
  * single-sequence prefill and decode vs HF;
  * packed prefill over two requests vs two independent HF runs;
  * batched decode over two requests;
  * a continuation prefill that consumes saved state (chunked prefill);
  * a brand-new one-token request classified as "decode" whose slot contains
    stale state (must start from zero);
  * checkpoint name/shape coverage for XiaoKe-5 3B / 13B.

Run from the plugin repository root (inside the SDK 5.0.0 image):

    PYTHONPATH=. python3 tests/models/rwkv7/rwkv7_cpu_reference_check.py

The script exits 0 on success and prints ``SKIP`` when the local models are
not mounted.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from types import SimpleNamespace

import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)

from vllm_iluvatar.models.rwkv7.configuration_rwkv7 import RWKV7Config
from vllm_iluvatar.models.rwkv7.model import RWKV7ForCausalLM, RWKV7Model

MODEL_3B = os.environ.get(
    "RWKV7_REFERENCE_MODEL", "/hikscale/models/XiaoKe/Xiaoke-5-3B-2611"
)
MODEL_13B = os.environ.get(
    "RWKV7_SHAPE_MODEL", "/hikscale/models/XiaoKe/Xiaoke-5-13B-2608"
)


def _assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    diff = (actual - expected).abs().max().item()
    assert diff <= 1e-5, f"{name}: max abs diff {diff} > 1e-5"
    print(f"ok {name}: max abs diff {diff:.3e}")


class _TinyPair:
    """A tiny HF + plugin model with identical weights."""

    def __init__(self) -> None:
        model_dir = MODEL_3B
        # The architecture code and HF modeling code are the same for 3B/13B.
        sys.path.insert(0, model_dir)
        import modeling_rwkv7 as hfmod  # noqa: PLC0415

        kwargs = dict(
            hidden_size=128,
            num_hidden_layers=2,
            head_dim=32,
            num_heads=4,
            decay_low_rank_dim=16,
            a_low_rank_dim=16,
            v_low_rank_dim=8,
            gate_low_rank_dim=32,
            intermediate_size=256,
            vocab_size=256,
            value_dim=[128, 128],
            max_position_embeddings=128,
            norm_first=True,
            norm_bias=True,
        )
        self.torch = torch
        self.hfmod = hfmod
        self.hf = hfmod.RWKV7ForCausalLM(hfmod.RWKV7Config(**kwargs))
        self.cfg = RWKV7Config(**kwargs)
        self.vllm = RWKV7Model(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_config=self.cfg, dtype=torch.float32
                ),
                cache_config=None,
                quant_config=None,
            ),
            prefix="model",
        )
        missing, unexpected = self.vllm.load_state_dict(
            self.hf.model.state_dict(), strict=False
        )
        assert not missing and not unexpected, (missing, unexpected)
        self.vllm.eval()
        self.hf.eval()
        self.n_blocks = 2
        self.hidden = 128
        self.heads = 4
        self.head_dim = 32

    def bind_random_cache(self, slots: int = 2) -> None:
        for block in self.vllm.layers:
            block.kv_cache = (
                torch.randn(slots, self.hidden),
                torch.randn(slots, self.heads, self.head_dim, self.head_dim),
                torch.randn(slots, self.hidden),
            )

    def hf_prefill(self, ids: torch.Tensor, state=None):
        if state is None:
            state = self.hf.model._init_state(
                1, torch.float32, torch.device("cpu")
            )
        hidden = self.hf.model.embed_tokens(ids)
        v_first = None
        for idx, layer in enumerate(self.hf.model.layers):
            hidden, state, v_first = layer(hidden, state, idx, v_first)
        return self.hf.model.norm(hidden), state

    def hf_decode(self, ids: torch.Tensor, state):
        hidden = self.hf.model.embed_tokens(ids)
        v_first = None
        for idx, layer in enumerate(self.hf.model.layers):
            hidden, state, v_first = layer(hidden, state, idx, v_first)
        return self.hf.model.norm(hidden), state

    def run_vllm(
        self,
        ids: torch.Tensor,
        meta: SimpleNamespace,
        *,
        v_first: torch.Tensor | None = None,
    ):
        hidden = self.vllm.embed_tokens(ids.reshape(-1))
        for layer in self.vllm.layers:
            hidden, v_first = layer(hidden, v_first, meta)
        return self.vllm.norm(hidden), v_first


def _check_small_model() -> None:
    torch.manual_seed(7)
    pair = _TinyPair()
    with torch.no_grad():
        # ---- single-sequence prefill + decode ----
        pair.bind_random_cache()
        ids = torch.randint(0, 256, (1, 12))
        meta = SimpleNamespace(
            num_decodes=0,
            num_prefills=1,
            num_decode_tokens=0,
            num_prefill_tokens=12,
            query_start_loc=torch.tensor([0, 12]),
            seq_lens=torch.tensor([12]),
            state_indices_tensor=torch.tensor([0]),
        )
        out_vllm, _ = pair.run_vllm(ids[0], meta)
        out_hf, state_hf = pair.hf_prefill(ids)
        _assert_close("prefill hidden", out_vllm, out_hf[0])
        _assert_close(
            "prefill attn shift", pair.vllm.layers[0].kv_cache[0][0],
            state_hf[0][0].squeeze(0),
        )
        _assert_close(
            "prefill recurrent state", pair.vllm.layers[0].kv_cache[1][0],
            state_hf[1][0].squeeze(0),
        )
        _assert_close(
            "prefill ffn shift", pair.vllm.layers[0].kv_cache[2][0],
            state_hf[2][0].squeeze(0),
        )

        next_id = torch.randint(0, 256, (1, 1))
        meta_d = SimpleNamespace(
            num_decodes=1,
            num_prefills=0,
            num_decode_tokens=1,
            num_prefill_tokens=0,
            query_start_loc=torch.tensor([0, 1]),
            seq_lens=torch.tensor([13]),
            state_indices_tensor=torch.tensor([0]),
        )
        out_d_vllm, _ = pair.run_vllm(next_id[0], meta_d)
        out_d_hf, state_hf = pair.hf_decode(next_id, state_hf)
        _assert_close("decode hidden", out_d_vllm, out_d_hf[0])

        # ---- packed prefill over two requests ----
        pair.bind_random_cache()
        ids2 = torch.randint(0, 256, (2, 7))
        hidden2 = torch.cat([pair.vllm.embed_tokens(ids2[0]), pair.vllm.embed_tokens(ids2[1])])
        vf2 = None
        meta2 = SimpleNamespace(
            num_decodes=0,
            num_prefills=2,
            num_decode_tokens=0,
            num_prefill_tokens=14,
            query_start_loc=torch.tensor([0, 7, 14]),
            seq_lens=torch.tensor([7, 7]),
            state_indices_tensor=torch.tensor([0, 1]),
        )
        for layer in pair.vllm.layers:
            hidden2, vf2 = layer(hidden2, vf2, meta2)
        out2_vllm = pair.vllm.norm(hidden2)
        outs_hf = []
        states_hf = []
        for j in range(2):
            out_j, st_j = pair.hf_prefill(ids2[j : j + 1])
            outs_hf.append(out_j[0])
            states_hf.append(st_j)
        _assert_close("packed prefill", out2_vllm, torch.cat(outs_hf, dim=0))
        for layer_idx in range(pair.n_blocks):
            for j in range(2):
                _assert_close(
                    f"packed recurrent state L{layer_idx} R{j}",
                    pair.vllm.layers[layer_idx].kv_cache[1][j],
                    states_hf[j][1][layer_idx].squeeze(0),
                )

        # ---- batched decode over the two requests ----
        next2 = torch.randint(0, 256, (2, 1))
        hidden_d = torch.stack(
            [pair.vllm.embed_tokens(next2[0])[0], pair.vllm.embed_tokens(next2[1])[0]]
        )
        meta_d2 = SimpleNamespace(
            num_decodes=2,
            num_prefills=0,
            num_decode_tokens=2,
            num_prefill_tokens=0,
            query_start_loc=torch.tensor([0, 1, 2]),
            seq_lens=torch.tensor([8, 8]),
            state_indices_tensor=torch.tensor([0, 1]),
        )
        vf_d = None
        for layer in pair.vllm.layers:
            hidden_d, vf_d = layer(hidden_d, vf_d, meta_d2)
        out_d2_vllm = pair.vllm.norm(hidden_d)
        outs_d_hf = []
        for j in range(2):
            out_j, states_hf[j] = pair.hf_decode(next2[j : j + 1], states_hf[j])
            outs_d_hf.append(out_j[0])
        _assert_close(
            "batched decode", out_d2_vllm, torch.cat(outs_d_hf, dim=0)
        )

        # ---- continuation prefill sharing a stored state slot ----
        more = torch.randint(0, 256, (5,))
        hidden_c = pair.vllm.embed_tokens(more)
        meta_c = SimpleNamespace(
            num_decodes=0,
            num_prefills=1,
            num_decode_tokens=0,
            num_prefill_tokens=5,
            query_start_loc=torch.tensor([0, 5]),
            seq_lens=torch.tensor([13]),
            state_indices_tensor=torch.tensor([1]),
        )
        vf_c = None
        for layer in pair.vllm.layers:
            hidden_c, vf_c = layer(hidden_c, vf_c, meta_c)
        out_c_vllm = pair.vllm.norm(hidden_c)
        out_c_hf, _ = pair.hf_decode(more.unsqueeze(0), states_hf[1])
        _assert_close("continuation prefill", out_c_vllm, out_c_hf[0])

        # ---- brand-new one-token request classified as decode ----
        # The slot contains random stale state; the result must equal a fresh
        # HF run with zero state.
        pair.bind_random_cache()
        fresh = torch.randint(0, 256, (1, 1))
        meta_f = SimpleNamespace(
            num_decodes=1,
            num_prefills=0,
            num_decode_tokens=1,
            num_prefill_tokens=0,
            query_start_loc=torch.tensor([0, 1]),
            seq_lens=torch.tensor([1]),
            state_indices_tensor=torch.tensor([0]),
        )
        out_f_vllm, _ = pair.run_vllm(fresh[0], meta_f)
        out_f_hf, _ = pair.hf_prefill(fresh)
        _assert_close("fresh single-token decode", out_f_vllm, out_f_hf[0])

        # ---- MambaSpec + bind_kv_cache layout for the three states ----
        block = pair.vllm.layers[0]
        spec = block.get_kv_cache_spec(
            SimpleNamespace(
                cache_config=SimpleNamespace(
                    mamba_block_size=16,
                    mamba_page_size_padded=None,
                    mamba_cache_mode="align",
                    use_kda_recoverssm=False,
                ),
                speculative_config=None,
                num_speculative_tokens=0,
            )
        )
        assert spec.shapes == (
            (pair.hidden,),
            (pair.heads, pair.head_dim, pair.head_dim),
            (pair.hidden,),
        ), spec.shapes
        assert spec.dtypes == (torch.float32, torch.float32, torch.float32)
        assert spec.block_size == 16 and spec.mamba_cache_mode == "align"
        raw = torch.zeros(4, 1, 1, spec.page_size_bytes, dtype=torch.int8)
        block.bind_kv_cache(raw)
        assert tuple(block.kv_cache[0].shape) == (4, pair.hidden)
        assert tuple(block.kv_cache[1].shape) == (
            4, pair.heads, pair.head_dim, pair.head_dim
        )
        assert tuple(block.kv_cache[2].shape) == (4, pair.hidden)
        block.kv_cache[0][2].fill_(1.5)
        block.kv_cache[1][2].fill_(2.5)
        block.kv_cache[2][2].fill_(3.5)
        assert float(block.kv_cache[0][2][0]) == 1.5
        assert float(block.kv_cache[1][2][0, 0, 0]) == 2.5
        assert float(block.kv_cache[2][2][0]) == 3.5
        assert float(block.kv_cache[0][1].abs().max()) == 0.0
        print("ok MambaSpec/bind_kv_cache three-state layout")


def _check_checkpoint_coverage() -> None:
    """Name/shape coverage for the real 3B and 13B checkpoints (meta device)."""
    for model_dir in (MODEL_3B, MODEL_13B):
        if not os.path.isdir(model_dir):
            print(f"skip shape check (missing {model_dir})")
            continue
        index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        cfg = RWKV7Config.from_pretrained(model_dir)
        with set_current_vllm_config(VllmConfig()):
            vllm_config = SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_config=cfg, dtype=torch.bfloat16
                ),
                cache_config=SimpleNamespace(mamba_cache_mode="align"),
                quant_config=None,
                parallel_config=SimpleNamespace(
                    pipeline_parallel_size=1, tensor_parallel_size=1
                ),
                speculative_config=None,
                lora_config=None,
                scheduler_config=None,
                compilation_config=SimpleNamespace(
                    cudagraph_mode=CUDAGraphMode.NONE
                ),
            )
            with torch.device("meta"):
                model = RWKV7ForCausalLM(vllm_config=vllm_config)
        state = model.state_dict()
        expected = set(index["weight_map"])
        assert set(state) == expected, (
            sorted(expected - set(state))[:5],
            sorted(set(state) - expected)[:5],
        )
        shapes: dict[str, tuple[int, ...]] = {}
        for filename in sorted(set(index["weight_map"].values())):
            path = os.path.join(model_dir, filename)
            with open(path, "rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(header_len))
            for name, info in header.items():
                if name != "__metadata__":
                    shapes[name] = tuple(info["shape"])
        mismatches = [
            (name, tuple(state[name].shape), shapes[name])
            for name in expected
            if tuple(state[name].shape) != shapes[name]
        ]
        assert not mismatches, mismatches[:5]
        print(f"ok checkpoint coverage: {os.path.basename(model_dir)} ({len(state)} tensors)")


def main() -> int:
    if not os.path.isdir(MODEL_3B):
        print(f"SKIP: reference model not found: {MODEL_3B}")
        return 0
    torch.manual_seed(7)
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method="tcp://127.0.0.1:29531",
            backend="gloo",
        )
        initialize_model_parallel(tensor_model_parallel_size=1)
        _check_small_model()
        _check_checkpoint_coverage()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
