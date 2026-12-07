"""OpenAI-compatible chat model that keeps the server's reasoning text.

llama.cpp's llama-server, vLLM and SGLang return a reasoning model's thinking in
``message.reasoning_content`` (some servers use ``message.reasoning``).
``langchain_openai.ChatOpenAI`` drops that field. This subclass copies it into
``AIMessage.additional_kwargs["reasoning_content"]``.

With ``echo_reasoning=True`` it also sends that text back with each assistant message that
carries it. Some reasoning models served with function calling expect the reasoning of an
earlier tool-call turn to come back in the next request (and may reject the request
otherwise); servers that do not know the field usually ignore it. Default off.
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI


class ChatOpenAIWithReasoning(ChatOpenAI):
    echo_reasoning: bool = False

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if not self.echo_reasoning or "messages" not in payload:
            return payload
        try:
            messages = self._convert_input(input_).to_messages()
            for m, d in zip(messages, payload["messages"], strict=False):
                reasoning = (getattr(m, "additional_kwargs", None) or {}).get("reasoning_content")
                if m.type == "ai" and isinstance(d, dict) and d.get("role") == "assistant" and reasoning:
                    d["reasoning_content"] = reasoning
        except Exception:
            pass
        return payload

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
