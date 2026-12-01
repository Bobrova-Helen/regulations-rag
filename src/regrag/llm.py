"""Клиент к Qwen через OpenAI-совместимый API (/v1/chat/completions).

Работает с vLLM, Ollama и облаком DashScope. Без внешних зависимостей: только stdlib.

Что делает сверх простого HTTP-запроса:
- отключает режим размышлений Qwen3 (thinking): ответ должен быть коротким и с цитатами,
  а рассуждения только тратят токены и время. Способ зависит от провайдера;
- на всякий случай вырезает блоки <think>...</think> из ответа;
- повторы при временных ошибках и понятные ошибки при постоянных — в http_api.post_json.
"""

from __future__ import annotations

import json
import re

from .config import LLMSettings
from .http_api import ApiError, Usage, post_json

_THINK = re.compile(r"<think>.*?</think>", re.S)


class LLMError(ApiError):
    """Ошибка вызова LLM, которую не исправить повтором (ключ, адрес, модель)."""


__all__ = ["LLMError", "QwenClient", "Usage"]


class QwenClient:
    def __init__(self, settings: LLMSettings, temperature: float = 0.0, max_tokens: int = 512):
        self.s = settings
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.usage = Usage()

    # ---- построение запроса --------------------------------------------------

    def _body(self, messages: list[dict]) -> dict:
        body: dict = {
            "model": self.s.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if not self.s.enable_thinking:
            if self.s.provider == "vllm":
                # vLLM: жёсткий переключатель через шаблон чата Qwen3
                body["chat_template_kwargs"] = {"enable_thinking": False}
            elif self.s.provider == "dashscope":
                # DashScope: параметр верхнего уровня (сверьте с документацией вашего региона)
                body["enable_thinking"] = False
            elif self.s.provider == "ollama":
                # Ollama через /v1: мягкий переключатель Qwen3 в тексте последнего сообщения
                body["messages"] = messages[:-1] + [
                    {**messages[-1], "content": messages[-1]["content"] + "\n/no_think"}
                ]
        return body

    # ---- вызов -------------------------------------------------------------

    def chat(self, messages: list[dict]) -> str:
        data = post_json(f"{self.s.base_url}/chat/completions", self._body(messages),
                         api_key=self.s.api_key, timeout=self.s.timeout, max_retries=self.s.max_retries,
                         who=self.s.provider, usage=self.usage, error_cls=LLMError)
        return self._extract(data)

    @staticmethod
    def _extract(data: dict) -> str:
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            raise LLMError(f"Неожиданный формат ответа: {json.dumps(data, ensure_ascii=False)[:300]}") from e
        return _THINK.sub("", content).strip()

    # ---- совместимость с интерфейсом Generator из answer.py --------------------

    def generate(self, messages: list[dict]) -> str:
        return self.chat(messages)
