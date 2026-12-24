# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Tests and usage notes for the RWKV7 chat frontend.

Covered components
------------------
* ``vllm_iluvatar.tokenizers.rwkv.RWKVTokenizer`` (``--tokenizer-mode rwkv``)
* ``vllm_iluvatar.renderers.rwkv.RWKVRenderer`` (same mode; stop tokens)
* ``vllm_iluvatar.reasoning.rwkv_reasoning_parser.RWKVReasoningParser``
  (``--reasoning-parser rwkv``)
* ``vllm_iluvatar.tool_parsers.rwkv_tool_parser.RWKVToolParser``
  (``--tool-call-parser rwkv``; XML invokes and legacy JSON payloads)
* ``vllm_iluvatar.models.rwkv7.frontend.register_rwkv7_frontend`` plus the
  general-plugins patch ``patch_rwkv7_frontend``.

Running the tests (inside the ``ilu-dev`` container)
----------------------------------------------------
::

    docker exec -it ilu-dev bash
    export PYTHONPATH=/mnt/data/Codes/vllm-iluvatar
    export LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/ixformer:/host-corex/lib:/usr/local/corex/lib64:/usr/local/openmpi/lib:/usr/local/lib
    python3 -m pytest tests/models/rwkv7/test_frontend.py -q

The checkpoint parity tests use ``Xiaoke-5-3B-2611`` / ``Xiaoke-5-13B-2608``
(override with ``RWKV7_REFERENCE_MODEL`` / ``RWKV7_SHAPE_MODEL``) and are
skipped when the model directories are not mounted.  The synthetic-tokenizer,
renderer, reasoning and tool-parser tests need no checkpoint and no GPU.

Manual end-to-end service smoke test (GPU 4, port 8102; stop the server afterwards)
-----------------------------------------------------------------------------------
::

    CUDA_VISIBLE_DEVICES=4 python3 -m vllm.entrypoints.openai.api_server \\
      --model /hikscale/models/XiaoKe/Xiaoke-5-3B-2611 \\
      --served-model-name xiaoke-5-3b \\
      --tokenizer-mode rwkv --reasoning-parser rwkv --tool-call-parser rwkv \\
      --enable-auto-tool-choice --enforce-eager --mamba-cache-mode none \\
      --no-enable-prefix-caching --max-model-len 2048 \\
      --host 127.0.0.1 --port 8102

    curl http://127.0.0.1:8102/v1/chat/completions -H 'Content-Type: application/json' \\
      -d '{"model":"xiaoke-5-3b","messages":[{"role":"user","content":"用一句话介绍你自己"}],"max_tokens":48,"temperature":0}'

**No** ``--trust-remote-code`` is required: the model config is registered by
the plugin's platform entry point and the tokenizer/renderer/parsers by the
general-plugins entry point.  ``tests/models/rwkv7`` deliberately keeps the
service command here as documentation; the automated checks below stay
GPU-free.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vllm_iluvatar.models.rwkv7.frontend import register_rwkv7_frontend
from vllm_iluvatar.reasoning.rwkv_reasoning_parser import RWKVReasoningParser
from vllm_iluvatar.renderers.rwkv import RWKVRenderer
from vllm_iluvatar.tokenizers.rwkv import RWKVTokenizer
from vllm_iluvatar.tool_parsers.rwkv_tool_parser import RWKVToolParser

MODEL_3B = Path(
    os.environ.get("RWKV7_REFERENCE_MODEL", "/hikscale/models/XiaoKe/Xiaoke-5-3B-2611")
)
MODEL_13B = Path(
    os.environ.get("RWKV7_SHAPE_MODEL", "/hikscale/models/XiaoKe/Xiaoke-5-13B-2608")
)

_IM_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}"
    "{{ '<|im_start|>System: ' + message['content'] + '<|im_end|>\\n' }}"
    "{%- elif message['role'] == 'user' -%}"
    "{{ '<|im_start|>User: ' + message['content'] + '<|im_end|>\\n' }}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{ '<|im_start|>Assistant: ' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{ '<|im_start|>Assistant: <think>\\n\\n</think>\\n\\n' }}"
    "{%- endif -%}"
)

_OLD_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}Assistant:{% endif %}"
)
_NEW_TEMPLATE = (
    "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>Assistant: <think>\n{% endif %}"
)

_SPECIAL_TOKENS = (
    ("<|im_start|>", 65530),
    ("<|im_end|>", 65531),
    ("<|endoftext|>", 65532),
    ("<think>", 65533),
    ("<tool_call>", 65534),
    ("</think>", 65535),
)


# ---------------------------------------------------------------------------
# Synthetic checkpoint directory helpers (no real model required)
# ---------------------------------------------------------------------------


def _write_synthetic_vocab(path: Path) -> None:
    """Vocab covering every ASCII character plus the RWKV control tokens."""
    single_chars = list(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        " :<>|\n/-_.!?,()[]{}"
    )
    tokens = list(dict.fromkeys([*single_chars, "ab"]))
    lines = [
        f"{token_id} {token!r} {len(token.encode('utf-8'))}"
        for token_id, token in enumerate(tokens, start=1)
    ]
    lines += [
        f"{token_id} {token!r} {len(token.encode('utf-8'))}"
        for token, token_id in _SPECIAL_TOKENS
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_synthetic_model_dir(
    path: Path,
    *,
    config_template: str | None = _OLD_TEMPLATE,
    jinja_template: str | None = None,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    vocab_path = path / "rwkv_vocab_v20260603.txt"
    _write_synthetic_vocab(vocab_path)

    tokenizer_config: dict[str, Any] = {
        "tokenizer_class": "RwkvTokenizer",
        "add_bos_token": False,
        "bos_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
        "unk_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "additional_special_tokens": ["<|im_start|>", "<think>", "<tool_call>"],
        "added_tokens_decoder": {
            str(token_id): {"content": token, "special": True}
            for token, token_id in _SPECIAL_TOKENS[:5]
        },
    }
    if config_template is not None:
        tokenizer_config["chat_template"] = config_template
    (path / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config), encoding="utf-8"
    )
    if jinja_template is not None:
        (path / "chat_template.jinja").write_text(jinja_template, encoding="utf-8")
    return vocab_path


@dataclass
class _MockHFConfig:
    model_type: str = "rwkv7"


@dataclass
class _MockModelConfig:
    runner_type: str = "generate"
    model: str = "synthetic-rwkv7"
    tokenizer: str = "synthetic-rwkv7"
    trust_remote_code: bool = False
    max_model_len: int = 128
    tokenizer_revision: str | None = None
    tokenizer_mode: str = "rwkv"
    hf_config: Any = field(default_factory=_MockHFConfig)
    encoder_config: Any = None
    multimodal_config: Any = None
    allowed_local_media_path: Any = None
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    renderer_num_workers: int = 1


@dataclass
class _MockParallelConfig:
    _api_process_rank: int = 0
    _api_process_count: int = 1


@dataclass
class _MockVllmConfig:
    model_config: _MockModelConfig
    parallel_config: _MockParallelConfig = field(default_factory=_MockParallelConfig)


# ---------------------------------------------------------------------------
# Registration / general-plugin wiring
# ---------------------------------------------------------------------------


def test_register_frontend_is_idempotent_and_visible() -> None:
    from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

    first = register_rwkv7_frontend()
    second = register_rwkv7_frontend()
    assert all(first.values()), first
    assert all(second.values()), second

    assert "rwkv" in TokenizerRegistry.tokenizers
    assert TokenizerRegistry.load_tokenizer_cls("rwkv") is RWKVTokenizer
    assert "rwkv" in RENDERER_REGISTRY.renderers
    assert RENDERER_REGISTRY.load_renderer_cls("rwkv") is RWKVRenderer
    assert "rwkv" in ReasoningParserManager.list_registered()
    assert ReasoningParserManager.get_reasoning_parser("rwkv") is RWKVReasoningParser
    assert "rwkv" in ToolParserManager.list_registered()
    assert ToolParserManager.get_tool_parser("rwkv") is RWKVToolParser

    # The vLLM 0.27.1 generation-config shim must be installed exactly once.
    from vllm.v1.engine.input_processor import InputProcessor

    assert getattr(InputProcessor.__init__, "_rwkv7_frontend_wrapped", False)


def _general_entry_point_available() -> bool:
    try:
        from importlib.metadata import entry_points

        return any(
            entry_point.name == "iluvatar"
            for entry_point in entry_points(group="vllm.general_plugins")
        )
    except Exception:
        return False


@pytest.mark.skipif(
    not _general_entry_point_available(),
    reason="vllm_iluvatar general-plugins entry point is not installed",
)
def test_general_plugin_registers_frontend_in_fresh_process() -> None:
    """``vllm.plugins.load_general_plugins()`` must register the ``rwkv`` frontend."""
    code = textwrap.dedent(
        """
        from vllm.platforms import current_platform
        current_platform  # activate the platform plugin first (vLLM 0.31+)
        from vllm.plugins import load_general_plugins
        load_general_plugins()

        from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers.registry import TokenizerRegistry
        from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

        assert "rwkv" in TokenizerRegistry.tokenizers
        assert "rwkv" in RENDERER_REGISTRY.renderers
        assert ReasoningParserManager.get_reasoning_parser("rwkv").__name__ == "RWKVReasoningParser"
        assert ToolParserManager.get_tool_parser("rwkv").__name__ == "RWKVToolParser"
        print("RWKV_FRONTEND_GENERAL_OK")
        """
    )
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    # Reuse the source tree only when it has an in-place extension build;
    # otherwise let the subprocess import the installed wheel (the entry point
    # it is checking belongs to the installed package).
    if any((repo_root / "vllm_iluvatar").glob("_C*.so")):
        env["PYTHONPATH"] = os.pathsep.join(
            [str(repo_root), env.get("PYTHONPATH", "")]
        )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=repo_root,
        timeout=300,
    )
    assert result.returncode == 0, textwrap.shorten(
        result.stdout[-2000:] + result.stderr[-4000:], width=6000
    )
    assert "RWKV_FRONTEND_GENERAL_OK" in result.stdout


# ---------------------------------------------------------------------------
# Tokenizer: synthetic template-priority / fallback tests
# ---------------------------------------------------------------------------


def test_tokenizer_loads_special_tokens_and_template_from_config(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_synthetic_model_dir(
        model_dir,
        config_template=_OLD_TEMPLATE,
        jinja_template=_NEW_TEMPLATE,
    )

    tokenizer = RWKVTokenizer.from_pretrained(str(model_dir))

    # tokenizer_config.json's embedded template wins over chat_template.jinja
    # (same priority as the checkpoint HF tokenizer and the Ascend reference).
    assert tokenizer.get_chat_template() == _OLD_TEMPLATE
    for token, token_id in _SPECIAL_TOKENS:
        assert tokenizer.convert_tokens_to_ids(token) == token_id
    assert tokenizer.encode("a<think>b") == [1, 65533, 2]
    assert tokenizer.encode("a<|im_start|>b") == [1, 65530, 2]
    assert tokenizer.bos_token_id == 65532
    assert tokenizer.eos_token_id == 65531
    assert tokenizer.pad_token_id == 65532
    assert tokenizer.name_or_path == str(model_dir)

    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "ab"}],
        add_generation_prompt=True,
    )
    assert rendered == "user: ab\nAssistant:"


def test_tokenizer_explicit_template_beats_embedded_and_jinja(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_synthetic_model_dir(
        model_dir,
        config_template=_OLD_TEMPLATE,
        jinja_template=_NEW_TEMPLATE,
    )

    tokenizer = RWKVTokenizer.from_pretrained(
        str(model_dir), chat_template=str(model_dir / "chat_template.jinja")
    )
    assert tokenizer.get_chat_template() == _NEW_TEMPLATE
    assert tokenizer.apply_chat_template(
        [{"role": "user", "content": "ab"}], add_generation_prompt=True
    ) == "[user]ab<|im_start|>Assistant: <think>\n"

    # A raw template string passed to apply_chat_template() also wins.
    assert tokenizer.apply_chat_template(
        [{"role": "user", "content": "ab"}],
        chat_template="{% for m in messages %}{{ m['content'] }}|{% endfor %}",
    ) == "ab|"


def test_tokenizer_reads_standalone_jinja_when_config_has_no_template(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "model"
    _write_synthetic_model_dir(
        model_dir,
        config_template=None,
        jinja_template=_NEW_TEMPLATE,
    )

    tokenizer = RWKVTokenizer.from_pretrained(str(model_dir))

    assert tokenizer.get_chat_template() == _NEW_TEMPLATE
    assert tokenizer.apply_chat_template(
        [{"role": "user", "content": "ab"}], add_generation_prompt=True
    ) == "[user]ab<|im_start|>Assistant: <think>\n"


def test_tokenizer_jinja_failure_falls_back_to_role_prefix(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_synthetic_model_dir(model_dir, config_template="{% if not_a_var %}{{ nope }}")

    tokenizer = RWKVTokenizer.from_pretrained(str(model_dir))
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "ab"}], add_generation_prompt=True
    )

    assert "User: ab" in rendered
    assert rendered.endswith("Assistant:")


# ---------------------------------------------------------------------------
# Tokenizer: parity against the checkpoint's trust-remote-code RwkvTokenizer
# ---------------------------------------------------------------------------


def _as_input_ids(value: Any) -> list[int]:
    if hasattr(value, "keys") and "input_ids" in value:
        return list(value["input_ids"])
    return list(value)


_PARITY_PROMPTS = (
    "Hello, world!",
    "你好，世界！",
    "User: hi\n\nAssistant:",
    "<|im_start|>User: x\n",
    "a<|im_end|>b",
    "<think>abc</think>def",
    "<|endoftext|>",
    "<tool_call>{\"name\": \"x\", \"arguments\": {\"a\": 1}}</tool_call>",
    "  leading and trailing  ",
    "emoji 🙂 test",
    "\n\n\n",
    "<|im_start|>System: hi<|im_end|>\n",
)

_PARITY_MESSAGES = [
    {"role": "system", "content": "you are helpful"},
    {"role": "user", "content": "hi"},
]

_PARITY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


@pytest.mark.parametrize("model_dir", [MODEL_3B, MODEL_13B], ids=["3B", "13B"])
def test_tokenizer_matches_checkpoint_rwkv_tokenizer(model_dir: Path) -> None:
    if not (model_dir / "rwkv_vocab_v20260603.txt").is_file():
        pytest.skip(f"checkpoint not available at {model_dir}")

    from transformers import AutoTokenizer

    from vllm.tokenizers import get_tokenizer

    register_rwkv7_frontend()
    ours = get_tokenizer(str(model_dir), tokenizer_mode="rwkv")
    ref = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    assert isinstance(ours, RWKVTokenizer)

    # Special tokens / ids / properties must match the HF checkpoint tokenizer.
    assert list(ours.all_special_ids) == list(ref.all_special_ids)
    assert list(ours.all_special_tokens) == list(ref.all_special_tokens)
    assert ours.bos_token_id == ref.bos_token_id
    assert ours.eos_token_id == ref.eos_token_id
    assert ours.pad_token_id == ref.pad_token_id

    model_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    assert ours.vocab_size == model_config["vocab_size"]
    assert ours.max_token_id == model_config["vocab_size"] - 1

    for prompt in _PARITY_PROMPTS:
        ours_ids = ours.encode(prompt)
        ref_ids = ref.encode(prompt)
        assert ours_ids == ref_ids, repr(prompt)
        assert ours.decode(ours_ids) == ref.decode(ref_ids), repr(prompt)

    # Default template: the plugin follows the Ascend reference and prefers
    # tokenizer_config.json's embedded template.  For XiaoKe-5-13B-2608 that is
    # the older template while chat_template.jinja ships a newer one (for
    # 3B-2611 the two files are identical).  transformers 5's AutoTokenizer
    # prefers the standalone .jinja file, so compare default rendering against
    # the checkpoint tokenizer *with the embedded template passed explicitly*.
    tokenizer_config = json.loads(
        (model_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    embedded_template = tokenizer_config["chat_template"]
    assert ours.get_chat_template() == embedded_template
    jinja_path = model_dir / "chat_template.jinja"
    jinja_text = (
        jinja_path.read_text(encoding="utf-8") if jinja_path.is_file() else None
    )
    if jinja_text is not None and ref.chat_template != embedded_template:
        assert ref.chat_template == jinja_text

    for add_generation_prompt in (True, False):
        for enable_thinking in (None, True, False):
            kwargs: dict[str, Any] = {
                "add_generation_prompt": add_generation_prompt,
                "tokenize": False,
            }
            if enable_thinking is not None:
                kwargs["enable_thinking"] = enable_thinking
            ours_rendered = ours.apply_chat_template(_PARITY_MESSAGES, **kwargs)
            ref_rendered = ref.apply_chat_template(
                _PARITY_MESSAGES, chat_template=embedded_template, **kwargs
            )
            assert ours_rendered == ref_rendered, kwargs
            # Tokenised output (encode of the rendered string) matches too.
            ref_ids = _as_input_ids(
                ref.apply_chat_template(
                    _PARITY_MESSAGES,
                    chat_template=embedded_template,
                    **{**kwargs, "tokenize": True},
                )
            )
            assert ours.encode(ours_rendered) == ref_ids, kwargs

    # Explicit standalone jinja file: selected through from_pretrained's
    # chat_template= path argument and must match the checkpoint's explicit
    # chat_template=... rendering, including tool schemas.
    if jinja_text is not None:
        ours_jinja = RWKVTokenizer.from_pretrained(
            str(model_dir), chat_template=str(jinja_path)
        )
        assert ours_jinja.get_chat_template() == jinja_text
        kwargs = {
            "add_generation_prompt": True,
            "tokenize": False,
            "enable_thinking": True,
        }
        assert ours_jinja.apply_chat_template(
            _PARITY_MESSAGES, **kwargs
        ) == ref.apply_chat_template(
            _PARITY_MESSAGES, chat_template=jinja_text, **kwargs
        )
        assert ours_jinja.apply_chat_template(
            _PARITY_MESSAGES[:1], tools=_PARITY_TOOLS, **kwargs
        ) == ref.apply_chat_template(
            _PARITY_MESSAGES[:1],
            tools=_PARITY_TOOLS,
            chat_template=jinja_text,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------


def _make_renderer(tmp_path: Path) -> tuple[RWKVRenderer, RWKVTokenizer]:
    model_dir = tmp_path / "model"
    _write_synthetic_model_dir(
        model_dir,
        config_template=None,
        jinja_template=_IM_TEMPLATE,
    )
    tokenizer = RWKVTokenizer.from_pretrained(str(model_dir))
    config = _MockVllmConfig(
        _MockModelConfig(model=str(model_dir), tokenizer=str(model_dir))
    )
    return RWKVRenderer(config, tokenizer), tokenizer


def test_renderer_declares_chatml_stop_tokens(tmp_path: Path) -> None:
    renderer, _ = _make_renderer(tmp_path)

    assert RWKVRenderer._DEFAULT_STOP_TOKENS == ("<|im_end|>", "<|endoftext|>")
    assert renderer.get_eos_token_id() == 65531
    assert renderer.get_generation_config_fields({"eos_token_id": 2})[
        "eos_token_id"
    ] == [65531, 65532]
    assert RWKVRenderer(config=renderer.config, tokenizer=None).get_eos_token_id() is None
    renderer.shutdown()


def test_renderer_renders_chat_messages(tmp_path: Path) -> None:
    from vllm.renderers.params import ChatParams, TokenizeParams

    renderer, _ = _make_renderer(tmp_path)

    conversation, prompt = renderer.render_messages(
        [
            {"role": "system", "content": "hi"},
            {"role": "user", "content": "hi"},
        ],
        ChatParams(chat_template_kwargs={"add_generation_prompt": True}),
    )
    assert [message["role"] for message in conversation] == ["system", "user"]
    assert prompt["prompt"] == (
        "<|im_start|>System: hi<|im_end|>\n"
        "<|im_start|>User: hi<|im_end|>\n"
        "<|im_start|>Assistant: <think>\n\n</think>\n\n"
    )

    # Async rendering follows the same path.
    _, async_prompt = asyncio.run(
        renderer.render_messages_async(
            [{"role": "user", "content": "hi"}],
            ChatParams(chat_template_kwargs={"add_generation_prompt": True}),
        )
    )
    assert async_prompt["prompt"].startswith("<|im_start|>User: hi<|im_end|>\n")

    # Prompt tokenisation (with the bounded prompt cache) is consistent.
    tok_params = TokenizeParams(max_total_tokens=128, add_special_tokens=False)
    first = renderer.tokenize_prompts([prompt], tok_params)[0]["prompt_token_ids"]
    second = renderer.tokenize_prompts([prompt], tok_params)[0]["prompt_token_ids"]
    assert first == second
    assert first[0] == 65530  # <|im_start|>
    assert 65531 in first  # <|im_end|>
    assert 65533 in first  # <think>
    renderer.shutdown()


def test_renderer_normalizes_tool_history_before_template(tmp_path: Path) -> None:
    class _CaptureTokenizer:
        eos_token_id = None

        def __init__(self) -> None:
            self.messages: Any = None

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            del kwargs
            self.messages = messages
            return "prompt"

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            del kwargs
            return [ord(char) for char in text]

    tokenizer = _CaptureTokenizer()
    config = _MockVllmConfig(_MockModelConfig())
    renderer = RWKVRenderer(config, tokenizer)  # type: ignore[arg-type]
    from vllm.renderers.params import ChatParams

    conversation, prompt = renderer.render_messages(
        [
            {"role": "user", "content": "北京天气怎么样"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_weather",
                        "type": "function",
                        "function": {
                            "name": "search_web",
                            "arguments": '{"query": "北京天气"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_weather",
                "content": "今天白天有雷阵雨，夜晚有小雨。",
            },
        ],
        ChatParams(chat_template_kwargs={"add_generation_prompt": True}),
    )
    assert prompt["prompt"] == "prompt"
    assert tokenizer.messages == conversation
    assert conversation[1]["tool_calls"][0]["function"]["arguments"] == {
        "query": "北京天气"
    }
    assert conversation[2]["name"] == "search_web"
    renderer.shutdown()


def test_renderer_from_config_helper(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    _write_synthetic_model_dir(model_dir, config_template=None, jinja_template=_IM_TEMPLATE)
    config = _MockVllmConfig(
        _MockModelConfig(model=str(model_dir), tokenizer=str(model_dir))
    )

    renderer = RWKVRenderer.from_config(
        config,  # type: ignore[arg-type]
        {"tokenizer_name": str(model_dir), "tokenizer_mode": "rwkv"},
    )

    assert isinstance(renderer, RWKVRenderer)
    assert isinstance(renderer.tokenizer, RWKVTokenizer)
    assert renderer.get_eos_token_id() == 65531
    renderer.shutdown()


# ---------------------------------------------------------------------------
# Reasoning parser
# ---------------------------------------------------------------------------


class _ByteTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        return bytes(token_ids).decode("utf-8")

    def get_vocab(self) -> dict[str, int]:
        return {}


def _stream_reasoning(
    parser: RWKVReasoningParser,
    tokenizer: _ByteTokenizer,
    deltas: list[str],
) -> tuple[str | None, str | None]:
    reasoning = ""
    content = ""
    previous_text = ""
    previous_ids: list[int] = []
    for delta in deltas:
        delta_ids = tokenizer.encode(delta)
        current_text = previous_text + delta
        current_ids = previous_ids + delta_ids
        message = parser.extract_reasoning_streaming(
            previous_text,
            current_text,
            delta,
            previous_ids,
            current_ids,
            delta_ids,
        )
        if message is not None:
            reasoning += message.reasoning or ""
            content += message.content or ""
        previous_text = current_text
        previous_ids = current_ids
    return reasoning or None, content or None


def test_reasoning_parser_extracts_and_streams_think_blocks() -> None:
    tokenizer = _ByteTokenizer()
    parser = RWKVReasoningParser(tokenizer)

    assert parser.reasoning_start_str == "<think>"
    assert parser.reasoning_end_str == "</think>"
    assert parser.extract_reasoning("<think>abc</think>def", None) == (
        "abc",
        "def",
    )
    assert parser.extract_reasoning("plain answer", None) == (None, "plain answer")
    assert parser.extract_reasoning("<think>only thought</think>", None) == (
        "only thought",
        None,
    )

    # Incremental streaming across token boundaries.
    assert _stream_reasoning(
        parser, tokenizer, ["<think>", "abc", "</think>", "def"]
    ) == ("abc", "def")
    assert _stream_reasoning(
        parser, tokenizer, ["<think>ab", "c</", "think>", "de", "f"]
    ) == ("abc", "def")
    # Partial markers must not leak into content/reasoning.
    assert _stream_reasoning(
        parser, tokenizer, ["<think", ">abc</think>def"]
    ) == ("abc", "def")

    # Thinking enabled allows an implicit open block (no <think> in output).
    enabled = RWKVReasoningParser(
        tokenizer, chat_template_kwargs={"enable_thinking": True}
    )
    assert enabled.extract_reasoning("implicit thought", None) == (
        "implicit thought",
        None,
    )

    ids = tokenizer.encode("<think>abc</think>def")
    assert parser.is_reasoning_end(ids) is True
    assert parser.is_reasoning_end(tokenizer.encode("<think>abc")) is False
    assert tokenizer.decode(parser.extract_content_ids(ids)) == "def"
    assert parser.count_reasoning_tokens(ids) == 3


# ---------------------------------------------------------------------------
# Tool parser
# ---------------------------------------------------------------------------


def _tool(name: str, properties: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        function=SimpleNamespace(
            name=name,
            parameters={"type": "object", "properties": properties},
        )
    )


def _request(*tools: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(tools=list(tools), tool_choice="auto")


def test_tool_parser_parses_xml_with_typed_arguments() -> None:
    parser = RWKVToolParser(None)  # type: ignore[arg-type]
    request = _request(
        _tool(
            "typed",
            {
                "count": {"type": "integer"},
                "ratio": {"type": "number"},
                "enabled": {"type": "boolean"},
                "items": {"type": "array"},
                "payload": {"type": "object"},
                "missing": {"type": "null"},
            },
        )
    )

    result = parser.extract_tool_calls(
        '<tool_call><invoke name="typed">'
        '<parameter name="count">7</parameter>'
        '<parameter name="ratio">2.0</parameter>'
        '<parameter name="enabled">yes</parameter>'
        '<parameter name="items">["a", 2]</parameter>'
        '<parameter name="payload">{"ok": true}</parameter>'
        '<parameter name="missing">null</parameter>'
        "</invoke></tool_call>",
        request,  # type: ignore[arg-type]
    )

    assert result.tools_called is True
    assert result.tool_calls[0].function.name == "typed"
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "count": 7,
        "ratio": 2,
        "enabled": True,
        "items": ["a", 2],
        "payload": {"ok": True},
        "missing": None,
    }


def test_tool_parser_parses_multiple_invokes_and_content() -> None:
    parser = RWKVToolParser(None)  # type: ignore[arg-type]
    request = _request(
        _tool("search", {"query": {"type": "string"}}),
        _tool("save", {"value": {"type": "string"}}),
    )

    result = parser.extract_tool_calls(
        "before <tool_call>"
        '<invoke name="search"><parameter name="query">hello</parameter></invoke>'
        '<invoke name="save"><parameter name="value">world</parameter></invoke>'
        "</tool_call>after",
        request,  # type: ignore[arg-type]
    )

    assert result.tools_called is True
    assert result.content == "before "
    assert [call.function.name for call in result.tool_calls] == ["search", "save"]
    assert parser.prev_tool_call_arr[0] == {
        "name": "search",
        "arguments": '{"query": "hello"}',
    }


def test_tool_parser_parses_legacy_json_payloads() -> None:
    parser = RWKVToolParser(None)  # type: ignore[arg-type]
    request = _request(_tool("get_weather", {"city": {"type": "string"}}))

    # Classic {"name": ..., "arguments": {...}} form.
    result = parser.extract_tool_calls(
        'before <tool_call>{"name": "get_weather", '
        '"arguments": {"city": "Beijing", "days": 2}}</tool_call> after',
        request,  # type: ignore[arg-type]
    )
    assert result.tools_called is True
    assert result.content == "before "
    assert result.tool_calls[0].function.name == "get_weather"
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "city": "Beijing",
        "days": 2,
    }

    # OpenAI-style {"type": "function", "function": {...}} with string args.
    result = parser.extract_tool_calls(
        '<tool_call>{"type": "function", "function": '
        '{"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}}'
        "</tool_call>",
        request,  # type: ignore[arg-type]
    )
    assert result.tools_called is True
    assert result.tool_calls[0].function.name == "get_weather"
    assert result.tool_calls[0].function.arguments == '{"city": "Paris"}'

    # A JSON list yields one tool call per entry.
    result = parser.extract_tool_calls(
        '<tool_call>[{"name": "a", "arguments": {"x": 1}}, '
        '{"name": "b", "arguments": {}}]</tool_call>',
        request,  # type: ignore[arg-type]
    )
    assert [(c.function.name, c.function.arguments) for c in result.tool_calls] == [
        ("a", '{"x": 1}'),
        ("b", "{}"),
    ]


def test_tool_parser_ignores_malformed_xml() -> None:
    parser = RWKVToolParser(None)  # type: ignore[arg-type]
    request = _request()
    malformed = '<tool_call><invoke name="search"><parameter name="query">hello'

    result = parser.extract_tool_calls(malformed, request)  # type: ignore[arg-type]

    assert result.tools_called is False
    assert result.tool_calls == []
    assert result.content == malformed


def test_tool_parser_streams_xml_and_json_once() -> None:
    parser = RWKVToolParser(None)  # type: ignore[arg-type]
    request = _request(_tool("search", {"query": {"type": "string"}}))
    first_text = (
        '<tool_call><invoke name="search">'
        '<parameter name="query">hello</parameter></invoke>'
    )

    first_delta = parser.extract_tool_calls_streaming(
        "", first_text, first_text, [], [], [], request  # type: ignore[arg-type]
    )
    assert first_delta is not None
    assert first_delta.tool_calls[0].function.name == "search"
    assert parser.prev_tool_call_arr[0]["name"] == "search"
    assert parser.streamed_args_for_tool[0] == '{"query": "hello"}'

    assert (
        parser.extract_tool_calls_streaming(
            first_text, first_text, "", [], [], [], request  # type: ignore[arg-type]
        )
        is None
    )

    second_text = (
        first_text
        + '<invoke name="search"><parameter name="query">again</parameter></invoke>'
    )
    second_delta = parser.extract_tool_calls_streaming(
        first_text, second_text, "", [], [], [], request  # type: ignore[arg-type]
    )
    assert second_delta is not None
    assert len(second_delta.tool_calls) == 1
    assert second_delta.tool_calls[0].index == 1

    # A fresh stream resets parser state.
    reset_delta = parser.extract_tool_calls_streaming(
        "", "new response", "new response", [], [], [], request  # type: ignore[arg-type]
    )
    assert reset_delta is not None
    assert reset_delta.content == "new response"
    assert parser.prev_tool_call_arr == []
    assert parser.streamed_args_for_tool == []

    # JSON payload: emitted once the closing </tool_call> arrives.
    json_parser = RWKVToolParser(None)  # type: ignore[arg-type]
    json_text = (
        '<tool_call>{"name": "search", "arguments": {"query": "hi"}}</tool_call>'
    )
    json_delta = json_parser.extract_tool_calls_streaming(
        "", json_text, json_text, [], [], [], request  # type: ignore[arg-type]
    )
    assert json_delta is not None
    assert json_delta.tool_calls[0].function.name == "search"
    assert json_delta.tool_calls[0].function.arguments == '{"query": "hi"}'


def test_tool_parser_streaming_holds_partial_tool_marker() -> None:
    parser = RWKVToolParser(None)  # type: ignore[arg-type]
    request = _request()

    content_delta = parser.extract_tool_calls_streaming(
        "", "before <tool", "before <tool", [], [], [], request  # type: ignore[arg-type]
    )
    assert content_delta is not None
    assert content_delta.content == "before "
    assert (
        parser.extract_tool_calls_streaming(
            "before <tool",
            "before <tool_call>",
            "_call>",
            [],
            [],
            [],
            request,  # type: ignore[arg-type]
        )
        is None
    )


def test_tool_parser_adjust_request_keeps_special_markers() -> None:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
        ChatCompletionToolsParam,
        FunctionDefinition,
    )

    chat_tool = ChatCompletionToolsParam(
        type="function",
        function=FunctionDefinition(
            name="search",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
        ),
    )
    auto_request = ChatCompletionRequest(
        model="rwkv-test",
        messages=[],
        tools=[chat_tool],
        tool_choice="auto",
    )
    assert auto_request.skip_special_tokens is True
    parser = RWKVToolParser(None)  # type: ignore[arg-type]
    assert parser.adjust_request(auto_request).skip_special_tokens is False

    required_request = ChatCompletionRequest(
        model="rwkv-test",
        messages=[],
        tools=[chat_tool],
        tool_choice="required",
    )
    adjusted = parser.adjust_request(required_request)
    # Native XML output must not be forced through JSON guided decoding.
    assert adjusted.skip_special_tokens is False
    assert adjusted.structured_outputs is None
    assert parser.supports_required_and_named is False
