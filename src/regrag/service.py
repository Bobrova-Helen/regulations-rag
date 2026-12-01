"""Сборка ассистента из настроек — общая точка для CLI и веб-сервиса.

Индекс строится один раз при старте (эмбеддинги корпуса считаются заранее),
дальше каждый вопрос — эмбеддинг запроса, поиск, реранкинг, генерация и проверка цитат.

Какая модель используется на каждом шаге (по убыванию приоритета):
  эмбеддер: флаг --embedder (локально) -> EMBED_PROVIDER (по API) -> EMBEDDER_MODEL (локально) -> TF-IDF
  реранкер: флаг --reranker (локально) -> RERANK_PROVIDER (по API) -> RERANKER_MODEL (локально) -> лексический
  генерация: LLM_PROVIDER (Qwen по API) -> дословная цитата лучшего фрагмента
Режим offline отключает всё, что ходит по API: так тесты и метрики воспроизводимы без серверов.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .answer import Assistant, ExtractiveGenerator, Generator
from .chunking import chunk_documents
from .config import ApiModelSettings, LLMSettings, load_dotenv
from .corpus import DOCUMENTS
from .http_api import Usage
from .llm import QwenClient
from .remote import ApiEmbedder, ApiReranker
from .retrieval import (CrossEncoderReranker, Embedder, HybridIndex, LexicalReranker, Reranker,
                        SentenceTransformerEmbedder, TfidfEmbedder)


@dataclass
class Runtime:
    assistant: Assistant
    llm: QwenClient | None
    mode: str              # "qwen:<provider>/<model>" или "offline"
    embedder: str          # чем считаются эмбеддинги, например "api:ollama/bge-m3" или "tfidf"
    reranker: str          # например "api:vllm/BAAI/bge-reranker-v2-m3" или "lexical"
    n_chunks: int
    usage: dict[str, Usage] = field(default_factory=dict)  # счётчики вызовов по API: llm / embed / rerank

    @property
    def summary(self) -> str:
        return f"генерация: {self.mode}; эмбеддер: {self.embedder}; реранкер: {self.reranker}"


def _pick_embedder(offline: bool, flag: str | None) -> tuple[Embedder, str]:
    if flag:
        return SentenceTransformerEmbedder(flag), f"local:{flag}"
    api = None if offline else ApiModelSettings.from_env("embed")
    if api:
        return ApiEmbedder(api), f"api:{api.label}"
    if not offline and os.getenv("EMBEDDER_MODEL"):
        name = os.environ["EMBEDDER_MODEL"]
        return SentenceTransformerEmbedder(name), f"local:{name}"
    return TfidfEmbedder(), "tfidf"


def _pick_reranker(offline: bool, flag: str | None) -> tuple[Reranker, str]:
    if flag:
        return CrossEncoderReranker(flag), f"local:{flag}"
    api = None if offline else ApiModelSettings.from_env("rerank")
    if api:
        return ApiReranker(api), f"api:{api.label}"
    if not offline and os.getenv("RERANKER_MODEL"):
        name = os.environ["RERANKER_MODEL"]
        return CrossEncoderReranker(name), f"local:{name}"
    return LexicalReranker(), "lexical"


def build_runtime(offline: bool = False, embedder: str | None = None, reranker: str | None = None,
                  min_score: float | None = None) -> Runtime:
    """Читает .env и собирает ассистента. offline=True — без вызовов по API."""
    load_dotenv()
    min_score = min_score if min_score is not None else float(os.getenv("MIN_RERANK_SCORE", "0.25"))

    emb, emb_label = _pick_embedder(offline, embedder)
    rr, rr_label = _pick_reranker(offline, reranker)
    chunks = chunk_documents(DOCUMENTS)
    index = HybridIndex(chunks, embedder=emb, reranker=rr)  # здесь эмбеддер считает весь корпус

    settings = None if offline else LLMSettings.from_env()
    llm = QwenClient(settings) if settings else None
    generator: Generator = llm or ExtractiveGenerator()
    mode = f"qwen:{settings.provider}/{settings.model}" if settings else "offline"

    usage = {name: obj.usage for name, obj in (("llm", llm), ("embed", emb), ("rerank", rr))
             if hasattr(obj, "usage")}
    return Runtime(Assistant(index, generator, min_rerank_score=min_score), llm, mode,
                   emb_label, rr_label, len(chunks), usage)
