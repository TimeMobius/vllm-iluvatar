# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""CPU tests for full-decode CUDA graph state-index staging."""

from types import SimpleNamespace

import torch

from vllm_iluvatar.models.rwkv7.attention_backend import (
    RWKV7LinearAttentionMetadataBuilder,
)


def _builder(full_cudagraph: bool = True):
    b = object.__new__(RWKV7LinearAttentionMetadataBuilder)
    b._full_cudagraph = full_cudagraph
    b._decode_state_indices = torch.zeros(4, dtype=torch.int32)
    return b


def _meta(values, num_prefills=0):
    return SimpleNamespace(
        num_prefills=num_prefills,
        state_indices_tensor=torch.tensor(values, dtype=torch.int32),
    )


def test_stages_decode_indices_into_persistent_buffer():
    b = _builder()
    m1 = b._stage_decode_state_indices(_meta([3, 1]))
    ptr = b._decode_state_indices.data_ptr()
    assert m1.state_indices_tensor.data_ptr() == ptr
    assert m1.state_indices_tensor.tolist() == [3, 1]

    # Runtime refresh mutates the same memory read by a captured graph.
    m2 = b._stage_decode_state_indices(_meta([2, 0, 1]))
    assert m2.state_indices_tensor.data_ptr() == ptr
    # m1 is a length-2 slice of the same buffer; the first two rows refresh.
    assert m1.state_indices_tensor.tolist() == [2, 0]
    assert b._decode_state_indices[:3].tolist() == [2, 0, 1]


def test_no_staging_for_eager_or_mixed_batches():
    b = _builder(full_cudagraph=False)
    m = _meta([3, 1])
    out = b._stage_decode_state_indices(m)
    assert out is m
    assert out.state_indices_tensor.data_ptr() != b._decode_state_indices.data_ptr()

    b2 = _builder()
    mixed = _meta([3, 1], num_prefills=1)
    out2 = b2._stage_decode_state_indices(mixed)
    assert out2 is mixed
    assert out2.state_indices_tensor.data_ptr() != b2._decode_state_indices.data_ptr()
