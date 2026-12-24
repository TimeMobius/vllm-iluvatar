# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""RWKV7 (XiaoKe) model family for the Iluvatar vLLM plugin.

The package contains the plugin-side architecture implementation.  It is
registered through the normal out-of-tree model registry; no community vLLM
source file is modified.
"""

from vllm_iluvatar.models.rwkv7.configuration_rwkv7 import RWKV7Config

__all__ = ["RWKV7Config"]
