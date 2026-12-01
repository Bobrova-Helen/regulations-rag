"""Эмбеддер и реранкер, которые вызывают модели по API.

Реализуют те же интерфейсы, что и локальные версии в retrieval.py (Embedder, Reranker),
поэтому HybridIndex не знает, где считается модель: в процессе или на сервере.

ApiEmbedder  -> POST {base_url}/embeddings   (Ollama, vLLM, DashScope)
ApiReranker  -> POST {base_url}/rerank       (vLLM, SGLang, Xinference; формат Cohere/Jina)
"""

from __future__ import annotations

import numpy as np

from .config import ApiModelSettings
from .http_api import Usage, post_json


class ApiEmbedder:
    def __init__(self, settings: ApiModelSettings):
        self.s = settings
        self.usage = Usage()

    def fit(self, docs: list[str]) -> None:
        pass  # модель уже обучена; эмбеддинги корпуса посчитает HybridIndex через encode

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        # пачками: у провайдеров есть лимит на число текстов в одном запросе
        for i in range(0, len(texts), self.s.batch_size):
            batch = texts[i:i + self.s.batch_size]
            data = post_json(f"{self.s.base_url}/embeddings", {"model": self.s.model, "input": batch},
                             api_key=self.s.api_key, timeout=self.s.timeout,
                             max_retries=self.s.max_retries, who=f"эмбеддер {self.s.label}", usage=self.usage)
            items = data.get("data") if isinstance(data, dict) else None
            if not items or len(items) != len(batch):
                raise ValueError(f"эмбеддер {self.s.label}: ожидалось {len(batch)} векторов, "
                                 f"получено {len(items or [])}")
            # порядок восстанавливаем по полю index: спецификация не обещает исходный порядок
            items = sorted(items, key=lambda d: d.get("index", 0))
            vectors.extend(d["embedding"] for d in items)
        return np.asarray(vectors, dtype=np.float32)


class ApiReranker:
    def __init__(self, settings: ApiModelSettings):
        self.s = settings
        self.usage = Usage()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        data = post_json(f"{self.s.base_url}/rerank",
                         {"model": self.s.model, "query": query, "documents": texts, "top_n": len(texts)},
                         api_key=self.s.api_key, timeout=self.s.timeout,
                         max_retries=self.s.max_retries, who=f"реранкер {self.s.label}", usage=self.usage)
        # Cohere/Jina/vLLM: {"results": [...]}; TEI отвечает просто списком
        results = data.get("results") if isinstance(data, dict) else data
        if not isinstance(results, list):
            raise ValueError(f"реранкер {self.s.label}: неожиданный ответ {str(data)[:200]}")
        scores = [float("-inf")] * len(texts)
        for r in results:
            scores[int(r["index"])] = float(r.get("relevance_score", r.get("score", 0.0)))
        if float("-inf") in scores:
            raise ValueError(f"реранкер {self.s.label}: оценены не все {len(texts)} фрагментов")
        return scores
