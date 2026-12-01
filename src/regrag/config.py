"""Настройки из переменных окружения и файла .env.

Секреты (API-ключи) не хранятся в коде: они лежат в .env, который не попадает в git.
Шаблон со всеми переменными — .env.example в корне проекта.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Пресеты провайдеров Qwen: адрес и модель по умолчанию.
# Любое значение можно переопределить через LLM_BASE_URL и LLM_MODEL.
PROVIDERS: dict[str, dict[str, str]] = {
    # Локальный vLLM: vllm serve Qwen/Qwen3-8B
    "vllm": {"base_url": "http://localhost:8000/v1", "model": "Qwen/Qwen3-8B"},
    # Локальный Ollama: ollama pull qwen3:8b
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "qwen3:8b"},
    # Облако Alibaba Cloud Model Studio (DashScope), международный регион (Сингапур)
    "dashscope": {"base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "model": "qwen3-32b"},
}


def load_dotenv(path: str | Path = ".env") -> None:
    """Минимальный загрузчик .env: строки KEY=VALUE, # — комментарии.

    Уже заданные переменные окружения не перезаписываются: так значения из
    PyCharm или терминала имеют приоритет над файлом.
    """
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class LLMSettings:
    provider: str
    base_url: str
    model: str
    api_key: str
    enable_thinking: bool
    timeout: float
    max_retries: int

    @classmethod
    def from_env(cls) -> "LLMSettings | None":
        """None, если LLM не настроен (LLM_PROVIDER пустой) — тогда работает офлайн-режим."""
        provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        if not provider:
            return None
        if provider not in PROVIDERS:
            raise ValueError(f"Неизвестный LLM_PROVIDER={provider!r}. Допустимо: {', '.join(PROVIDERS)}")
        preset = PROVIDERS[provider]
        api_key = os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or "EMPTY"
        if provider == "dashscope" and api_key == "EMPTY":
            raise ValueError("Для DashScope нужен ключ: задайте LLM_API_KEY или DASHSCOPE_API_KEY в .env")
        return cls(
            provider=provider,
            base_url=os.getenv("LLM_BASE_URL", preset["base_url"]).rstrip("/"),
            model=os.getenv("LLM_MODEL", preset["model"]),
            api_key=api_key,
            enable_thinking=os.getenv("LLM_ENABLE_THINKING", "false").lower() in ("1", "true", "yes"),
            timeout=float(os.getenv("LLM_TIMEOUT", "120")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "3")),
        )


# ---- эмбеддер и реранкер по API ------------------------------------------------

# Эмбеддинги: стандартный OpenAI-совместимый POST {base_url}/embeddings.
EMBED_PROVIDERS: dict[str, dict] = {
    # ollama pull bge-m3
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "bge-m3", "batch_size": 32},
    # vllm serve BAAI/bge-m3 --port 8001   (порт отличается от LLM на 8000)
    "vllm": {"base_url": "http://localhost:8001/v1", "model": "BAAI/bge-m3", "batch_size": 32},
    # облако Alibaba: принимает не больше 10 текстов за запрос
    "dashscope": {"base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                  "model": "text-embedding-v3", "batch_size": 10},
}

# Реранкинг: POST {base_url}/rerank в формате Cohere/Jina
# ({"model", "query", "documents"} -> {"results": [{"index", "relevance_score"}]}).
# Так отвечают vLLM, SGLang, Xinference. У Ollama реранкинга нет.
RERANK_PROVIDERS: dict[str, dict] = {
    # vllm serve BAAI/bge-reranker-v2-m3 --port 8002
    "vllm": {"base_url": "http://localhost:8002/v1", "model": "BAAI/bge-reranker-v2-m3"},
}


@dataclass
class ApiModelSettings:
    """Настройки эмбеддера или реранкера по API."""

    kind: str          # "embed" или "rerank" — для сообщений об ошибках
    provider: str
    base_url: str
    model: str
    api_key: str
    timeout: float
    max_retries: int
    batch_size: int = 32

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model}"

    @classmethod
    def from_env(cls, kind: str) -> "ApiModelSettings | None":
        """kind="embed" читает EMBED_*, kind="rerank" — RERANK_*. None, если *_PROVIDER пустой."""
        prefix = kind.upper()
        presets = EMBED_PROVIDERS if kind == "embed" else RERANK_PROVIDERS
        provider = os.getenv(f"{prefix}_PROVIDER", "").strip().lower()
        if not provider:
            return None
        if provider not in presets:
            raise ValueError(f"Неизвестный {prefix}_PROVIDER={provider!r}. Допустимо: {', '.join(presets)}")
        preset = presets[provider]
        api_key = (os.getenv(f"{prefix}_API_KEY") or os.getenv("LLM_API_KEY")
                   or os.getenv("DASHSCOPE_API_KEY") or "EMPTY")
        if provider == "dashscope" and api_key == "EMPTY":
            raise ValueError(f"Для DashScope нужен ключ: задайте {prefix}_API_KEY или DASHSCOPE_API_KEY в .env")
        return cls(
            kind=kind,
            provider=provider,
            base_url=os.getenv(f"{prefix}_BASE_URL", preset["base_url"]).rstrip("/"),
            model=os.getenv(f"{prefix}_MODEL", preset["model"]),
            api_key=api_key,
            timeout=float(os.getenv(f"{prefix}_TIMEOUT", "60")),
            max_retries=int(os.getenv(f"{prefix}_MAX_RETRIES", "3")),
            batch_size=int(os.getenv(f"{prefix}_BATCH_SIZE", preset.get("batch_size", 32))),
        )
