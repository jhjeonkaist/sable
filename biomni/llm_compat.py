"""OpenAI-compatible chat model that keeps the server's reasoning text.

llama.cpp's llama-server, vLLM and SGLang return a reasoning model's thinking in
``message.reasoning_content`` (some servers use ``message.reasoning``).
``langchain_openai.ChatOpenAI`` drops that field. This subclass copies it into
``AIMessage.additional_kwargs["reasoning_content"]`` and changes nothing else.
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI


class ChatOpenAIWithReasoning(ChatOpenAI):
    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        try:
            data = response if isinstance(response, dict) else response.model_dump()
            for gen, choice in zip(result.generations, data.get("choices") or [], strict=False):
                message = choice.get("message") or {}
                reasoning = message.get("reasoning_content") or message.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    gen.message.additional_kwargs["reasoning_content"] = reasoning
        except Exception:
            pass
        return result
