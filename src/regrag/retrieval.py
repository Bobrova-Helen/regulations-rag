"""Гибридный поиск: BM25 + dense-векторы, слияние через Reciprocal Rank Fusion, затем реранкинг.

Фильтры применяются ДО ранжирования, а не после, поэтому устаревшие редакции
не занимают места в top-k:
- версия: для каждого doc_id только редакция, действующая на дату `as_of`;
- продукт: фрагменты этого продукта плюс документы с пометкой "all".

Dense-энкодер и реранкер подключаемые. По умолчанию работают где угодно (без GPU и скачиваний):
TF-IDF по символьным n-граммам и лексический реранкер. Для реального качества передайте
`SentenceTransformerEmbedder("BAAI/bge-m3")` и `CrossEncoderReranker("BAAI/bge-reranker-v2-m3")`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .chunking import Chunk

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


# --------------------------------------------------------------------------- разреженный поиск (BM25)

class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.toks = [tokenize(d) for d in docs]
        self.avgdl = sum(map(len, self.toks)) / max(1, len(self.toks))
        df = Counter(t for doc in self.toks for t in set(doc))
        n = len(self.toks)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(doc) for doc in self.toks]

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.toks))
        for i, (tf, doc) in enumerate(zip(self.tf, self.toks)):
            dl = len(doc)
            for t in q:
                f = tf.get(t)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return out


# --------------------------------------------------------------------------- плотные векторы

class Embedder(Protocol):
    def fit(self, docs: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Офлайн-замена dense-энкодера: символьные 3–5-граммы (устойчивы к русским окончаниям)."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    def fit(self, docs: list[str]) -> None:
        self.vec.fit(docs)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vec.transform(texts).toarray()


class SentenceTransformerEmbedder:
    """Настоящий dense-энкодер, например BAAI/bge-m3 или дообученный чекпоинт (см. scripts/finetune_embedder.py)."""

    def __init__(self, model_name_or_path: str = "BAAI/bge-m3"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name_or_path)

    def fit(self, docs: list[str]) -> None:
        pass  # модель уже обучена, подгонять под корпус не нужно

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


# --------------------------------------------------------------------------- реранкинг

class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class LexicalReranker:
    """Офлайн-заменитель: доля слов запроса (по основе из 5 букв), найденных во фрагменте."""

    @staticmethod
    def _stems(text: str) -> set[str]:
        return {t[:5] for t in tokenize(text) if len(t) > 2}

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = self._stems(query)
        if not q:
            return [0.0] * len(texts)
        return [len(q & self._stems(t)) / len(q) for t in texts]


class CrossEncoderReranker:
    """Настоящий реранкер, например BAAI/bge-reranker-v2-m3. Нужен пакет sentence-transformers."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]


# --------------------------------------------------------------------------- индекс

def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


@dataclass
class Hit:
    chunk: Chunk
    fused_score: float
    rerank_score: float


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, reranker: Reranker | None = None):
        self.chunks = chunks
        texts = [c.context for c in chunks]
        self.bm25 = BM25(texts)
        self.embedder = embedder or TfidfEmbedder()
        self.embedder.fit(texts)
        emb = self.embedder.encode(texts)
        self.emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        self.reranker = reranker or LexicalReranker()

    def allowed(self, as_of: str, product: str | None = None) -> list[int]:
        """Фрагменты редакции, действующей на `as_of` (даты ISO сравниваются как строки), с фильтром по продукту."""
        latest: dict[str, str] = {}
        for c in self.chunks:
            if c.effective_from <= as_of and c.effective_from > latest.get(c.doc_id, ""):
                latest[c.doc_id] = c.effective_from
        return [
            i for i, c in enumerate(self.chunks)
            if latest.get(c.doc_id) == c.effective_from
            and (product is None or c.product in (product, "all"))
        ]

    def search(self, query: str, as_of: str, product: str | None = None,
               candidates: int = 20, top_k: int = 5, rerank: bool = True) -> list[Hit]:
        allowed = self.allowed(as_of, product)
        if not allowed:
            return []
        bm = self.bm25.scores(query)
        q = self.embedder.encode([query])[0]
        dense = self.emb @ (q / (np.linalg.norm(q) + 1e-12))
        by_bm = sorted(allowed, key=lambda i: -bm[i])[:candidates]
        by_dense = sorted(allowed, key=lambda i: -dense[i])[:candidates]
        fused = rrf([by_bm, by_dense])
        pool = sorted(fused, key=lambda i: -fused[i])[:candidates]
        if rerank:
            rs = self.reranker.score(query, [self.chunks[i].context for i in pool])
            order = sorted(range(len(pool)), key=lambda j: (-rs[j], -fused[pool[j]]))
            return [Hit(self.chunks[pool[j]], fused[pool[j]], rs[j]) for j in order[:top_k]]
        return [Hit(self.chunks[i], fused[i], 0.0) for i in pool[:top_k]]
