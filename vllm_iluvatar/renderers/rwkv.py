# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from vllm-ascend (XiaoKe fork) ``vllm_ascend/renderers/rwkv.py``
# (Apache-2.0), itself aligned with an upstream vLLM ``vllm/renderers/rwkv.py``.
"""Renderer for RWKV chat models in the Iluvatar vLLM plugin.

Aligned with the upstream vLLM ``vllm/renderers/rwkv.py`` so that the
generation EOS set is rebuilt from ChatML control tokens (``<|im_end|>`` /
``<|endoftext|>``) instead of legacy ``"\\n\\n"`` / empty-string stops.

Changes for vllm_iluvatar (vLLM 0.27.1):

* ``parse_chat_messages`` / ``parse_chat_messages_async`` and the chat types
  are imported from ``vllm.entrypoints.chat_utils`` / ``vllm.renderers.base``
  instead of the newer ``vllm.renderers.chat_utils`` layout.
* Keep ``get_generation_config_fields`` as a forward-compatible hook; vLLM
  0.27.1's input processor only calls ``get_eos_token_id`` (see the note on
  that method).
* Add a tiny compat shim in ``patch_rwkv7_frontend.py`` so 0.27.1 also folds
  the renderer's full EOS list into the per-request generation config.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.entrypoints.chat_utils import (
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.inputs import TextPrompt, TokensPrompt
from vllm.renderers.base import BaseRenderer
from vllm.renderers.inputs import DictPrompt
from vllm.renderers.inputs.preprocess import parse_dec_only_prompt
from vllm.renderers.params import ChatParams, TokenizeParams
from vllm.tokenizers import cached_get_tokenizer

from vllm_iluvatar.tokenizers.rwkv import RWKVTokenizer

if TYPE_CHECKING:
    from vllm.entrypoints.chat_utils import (
        ChatCompletionMessageParam,
        ConversationMessage,
    )


class RWKVRenderer(BaseRenderer[RWKVTokenizer]):
    _DEFAULT_STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")
    # Bounded memo of rendered-prompt -> token ids.  Rendering and tokenisation
    # are pure functions of the prompt text, so a hit returns exactly what a
    # fresh render+tokenise would, while chat traffic that repeats a prompt
    # (fixed system prompt, retries, benchmark waves) skips both steps.
    _PROMPT_TOKEN_CACHE_SIZE = 256

    def __init__(self, config: VllmConfig, tokenizer: RWKVTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        self._prompt_token_cache: OrderedDict[str, list[int]] = OrderedDict()

    def _tokenize_prompt(self, prompt: TextPrompt, params: TokenizeParams) -> TokensPrompt:
        cache = self._prompt_token_cache
        if not self._prompt_token_cache_eligible(prompt, params):
            return super()._tokenize_prompt(prompt, params)
        text = prompt["prompt"]
        cached = cache.get(text)
        if cached is not None:
            cache.move_to_end(text)
            return self._build_tokens_prompt(cached, prompt)
        tokenized = super()._tokenize_prompt(prompt, params)
        cache[text] = list(tokenized["prompt_token_ids"])
        if len(cache) > self._PROMPT_TOKEN_CACHE_SIZE:
            cache.popitem(last=False)
        return tokenized

    def _prompt_token_cache_eligible(
        self,
        prompt: TextPrompt | TokensPrompt,
        params: TokenizeParams,
    ) -> bool:
        """Only the plain, untruncated text -> token ids mapping is memoised."""
        if "prompt_token_ids" in prompt or "prompt_embeds" in prompt:
            return False
        if prompt.get("multi_modal_data") or prompt.get("multi_modal_uuids"):
            return False
        if self._wants_offsets(prompt, params):
            return False
        encode_kwargs = params.get_encode_kwargs()
        return (
            encode_kwargs.get("truncation") is False
            and encode_kwargs.get("max_length") is None
            and encode_kwargs.get("add_special_tokens", True) is True
        )

    async def _tokenize_singleton_prompt_async(self, prompt, params):
        # The RWKV tokenizer is a pure-Python trie that needs microseconds per
        # prompt; the shared thread-pool round trip costs more than the encode
        # itself, so keep the work on the loop instead of offloading it.
        return self._tokenize_singleton_prompt(prompt, params)

    async def _detokenize_prompt_async(self, prompt):
        return self._detokenize_prompt(prompt)

    @staticmethod
    def _fill_tool_message_names(conversation: list[ConversationMessage]) -> None:
        tool_call_names: dict[str, str] = {}
        for message in conversation:
            if message["role"] == "assistant":
                tool_calls = message.get("tool_calls")
                if not isinstance(tool_calls, list):
                    continue

                for tool_call in tool_calls:
                    if not isinstance(tool_call, dict):
                        continue
                    tool_call_id = tool_call.get("id")
                    function = tool_call.get("function")
                    if (
                        isinstance(tool_call_id, str)
                        and isinstance(function, dict)
                        and isinstance(function.get("name"), str)
                    ):
                        tool_call_names[tool_call_id] = function["name"]
            elif message["role"] == "tool" and not message.get("name"):
                tool_call_id = message.get("tool_call_id")
                if isinstance(tool_call_id, str) and tool_call_id in tool_call_names:
                    message["name"] = tool_call_names[tool_call_id]

    @classmethod
    def from_config(
        cls,
        config: VllmConfig,
        tokenizer_kwargs: dict[str, Any],
    ) -> "RWKVRenderer":
        model_config = config.model_config
        if model_config.skip_tokenizer_init:
            tokenizer = None
        else:
            tokenizer = cached_get_tokenizer(
                tokenizer_cls=RWKVTokenizer,
                **tokenizer_kwargs,
            )

        return cls(config, tokenizer)

    def get_generation_config_fields(
        self,
        generation_config_fields: dict[str, Any],
    ) -> dict[str, Any]:
        tokenizer = self.tokenizer
        if tokenizer is None:
            return generation_config_fields

        stop_token_ids: list[int] = []
        for token in self._DEFAULT_STOP_TOKENS:
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and token_id >= 0 and token_id not in stop_token_ids:
                stop_token_ids.append(token_id)

        if not stop_token_ids:
            return generation_config_fields

        updated_generation_config = dict(generation_config_fields)
        updated_generation_config["eos_token_id"] = stop_token_ids
        return updated_generation_config

    def get_eos_token_id(self) -> int | None:
        """Pick the first ``_DEFAULT_STOP_TOKENS`` id as the primary EOS.

        ``update_from_generation_config`` adds this single id to
        ``_all_stop_token_ids`` and then folds the model's
        ``generation_config["eos_token_id"]`` in (after discarding the
        renderer's id). By picking the first ChatML control token here we
        guarantee both ``<|im_end|>`` and ``<|endoftext|>`` end up as
        generation stops regardless of which one the model's
        ``generation_config.json`` declares.

        vLLM 0.27.1 note: ``InputProcessor`` calls only this method and folds
        the checkpoint's ``generation_config.json`` into the sampling params,
        so without help only ``<|im_end|>`` becomes a stop token.  The
        ``patch_rwkv7_frontend`` wiring adds a narrow compat shim that calls
        ``get_generation_config_fields`` and stores the returned list on the
        input processor, restoring the both-stops behaviour on 0.27.1.
        """
        tokenizer = self.tokenizer
        if tokenizer is None:
            return None

        for token in self._DEFAULT_STOP_TOKENS:
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and token_id >= 0:
                return token_id

        return tokenizer.eos_token_id

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tokenizer = self.get_tokenizer()
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        self._fill_tool_message_names(conversation)

        prompt_raw = tokenizer.apply_chat_template(
            conversation,
            **params.get_apply_chat_template_kwargs(),
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tokenizer = self.get_tokenizer()
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        self._fill_tool_message_names(conversation)

        prompt_raw = tokenizer.apply_chat_template(
            conversation,
            **params.get_apply_chat_template_kwargs(),
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
