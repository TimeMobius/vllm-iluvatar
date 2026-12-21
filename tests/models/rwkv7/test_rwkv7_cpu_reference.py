# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Run the CPU reference check in a fresh process.

The check initialises vLLM's distributed state and therefore runs in a
subprocess to keep the pytest process untouched.  It needs the checkpoint's
HuggingFace ``modeling_rwkv7.py`` (mounted under ``/hikscale`` on node06) and
does not require a GPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REFERENCE_MODEL = Path(
    os.environ.get("RWKV7_REFERENCE_MODEL", "/hikscale/models/XiaoKe/Xiaoke-5-3B-2611")
)
SCRIPT = Path(__file__).with_name("rwkv7_cpu_reference_check.py")


@pytest.mark.skipif(
    not (REFERENCE_MODEL / "modeling_rwkv7.py").is_file(),
    reason=f"XiaoKe reference model not available at {REFERENCE_MODEL}",
)
def test_rwkv7_cpu_reference_check() -> None:
    env = os.environ.copy()
    repo_root = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root), env.get("PYTHONPATH", "")]
    )
    subprocess.run(
        [sys.executable, str(SCRIPT)],
        check=True,
        env=env,
        cwd=repo_root,
    )
