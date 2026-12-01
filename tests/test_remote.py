"""Тесты эмбеддера и реранкера по API на локальном фейковом сервере.

Фейковый /v1/embeddings возвращает векторы из хешированных символьных триграмм
(детерминированно и без модели), /v1/rerank — долю совпавших основ слов, как лексический
реранкер. Этого достаточно, чтобы проверить протокол и сквозной поиск через API.
"""

import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from regrag import http_api
from regrag.chunking import chunk_documents
from regrag.config import ApiModelSettings
from regrag.corpus import DOCUMENTS
from regrag.evaluate import eval_retrieval
from regrag.golden import GOLDEN
from regrag.http_api import ApiError
from regrag.remote import ApiEmbedder, ApiReranker
from regrag.retrieval import HybridIndex, LexicalReranker
from regrag.service import build_runtime

DIM = 512


def fake_vector(text: str) -> list[float]:
    v = np.zeros(DIM)
    t = f" {text.lower()} "
    for i in range(len(t) - 2):
        v[zlib.crc32(t[i:i + 3].encode()) % DIM] += 1.0
    return (v / (np.linalg.norm(v) + 1e-12)).tolist()


class FakeModels:
    def __init__(self):
        self.requests: list[dict] = []
        self.fail: list[int] = []        # коды ошибок, которые вернуть перед успешным ответом
        self.shuffle = False             # вернуть эмбеддинги в обратном порядке (с правильными index)
        self.rerank_format = "cohere"    # "cohere" или "tei"
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append({"path": self.path, "body": body})
                if fake.fail:
                    return self._send(fake.fail.pop(0), {"error": "временная ошибка"})
                if self.path.endswith("/embeddings"):
                    data = [{"object": "embedding", "index": i, "embedding": fake_vector(t)}
                            for i, t in enumerate(body["input"])]
                    if fake.shuffle:
                        data.reverse()
                    return self._send(200, {"data": data, "usage": {"prompt_tokens": 7, "total_tokens": 7}})
                if self.path.endswith("/rerank"):
                    scores = LexicalReranker().score(body["query"], body["documents"])
                    order = sorted(range(len(scores)), key=lambda i: -scores[i])
                    if fake.rerank_format == "tei":
                        return self._send(200, [{"index": i, "score": scores[i]} for i in order])
                    return self._send(200, {"results": [{"index": i, "relevance_score": scores[i]} for i in order]})
                self._send(404, {"error": "нет такого пути"})

            def _send(self, code, payload):
                data = json.dumps(payload, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def count(self, suffix: str) -> int:
        return sum(r["path"].endswith(suffix) for r in self.requests)


@pytest.fixture
def fake():
    f = FakeModels()
    yield f
    f.server.shutdown()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(http_api.time, "sleep", lambda s: None)


def cfg(url: str, kind: str = "embed", **kw) -> ApiModelSettings:
    base = dict(kind=kind, provider="vllm", base_url=url, model="BAAI/bge-m3", api_key="EMPTY",
                timeout=5, max_retries=2, batch_size=32)
    base.update(kw)
    return ApiModelSettings(**base)


# ---- эмбеддер -------------------------------------------------------------------

def test_embedder_request_and_shape(fake):
    v = ApiEmbedder(cfg(fake.url)).encode(["возврат денег", "роуминг"])
    assert v.shape == (2, DIM)
    r = fake.requests[0]
    assert r["path"] == "/v1/embeddings" and r["body"] == {"model": "BAAI/bge-m3", "input": ["возврат денег", "роуминг"]}


def test_embedder_batches(fake):
    texts = [f"текст {i}" for i in range(25)]
    v = ApiEmbedder(cfg(fake.url, batch_size=10)).encode(texts)  # как у DashScope: не больше 10
    assert v.shape[0] == 25 and fake.count("/embeddings") == 3
    assert np.allclose(v[24], fake_vector("текст 24"))


def test_embedder_restores_order_by_index(fake):
    fake.shuffle = True
    v = ApiEmbedder(cfg(fake.url)).encode(["первый", "второй"])
    assert np.allclose(v[0], fake_vector("первый")) and np.allclose(v[1], fake_vector("второй"))


def test_embedder_retries(fake):
    fake.fail = [503]
    assert ApiEmbedder(cfg(fake.url)).encode(["а"]).shape == (1, DIM)
    assert fake.count("/embeddings") == 2


def test_embedder_auth_error_not_retried(fake):
    fake.fail = [401]
    with pytest.raises(ApiError, match="эмбеддер vllm/BAAI/bge-m3: HTTP 401"):
        ApiEmbedder(cfg(fake.url)).encode(["а"])
    assert fake.count("/embeddings") == 1


# ---- реранкер -------------------------------------------------------------------

DOCS = ["Роуминг в Европе.", "Возврат денежных средств на карту.", "Смена тарифа."]


@pytest.mark.parametrize("fmt", ["cohere", "tei"])
def test_reranker_maps_scores_back_to_input_order(fake, fmt):
    fake.rerank_format = fmt
    s = ApiReranker(cfg(fake.url, "rerank", model="BAAI/bge-reranker-v2-m3")).score("возврат денег", DOCS)
    assert len(s) == 3 and s[1] == max(s)  # оценка относится к своему документу, а не к позиции в ответе
    body = fake.requests[0]["body"]
    assert fake.requests[0]["path"] == "/v1/rerank"
    assert body["query"] == "возврат денег" and body["documents"] == DOCS and body["top_n"] == 3


def test_reranker_empty_input_no_call(fake):
    assert ApiReranker(cfg(fake.url, "rerank")).score("вопрос", []) == []
    assert not fake.requests


# ---- сквозной поиск через API -------------------------------------------------

def test_hybrid_index_over_api(fake):
    emb, rr = ApiEmbedder(cfg(fake.url)), ApiReranker(cfg(fake.url, "rerank"))
    idx = HybridIndex(chunk_documents(DOCUMENTS), embedder=emb, reranker=rr)
    r = eval_retrieval(idx, GOLDEN)
    assert r.stale_edition_in_top1 == 0 and r.recall_at[3] >= 0.9
    # корпус кодируется при построении индекса, дальше по одному запросу на вопрос
    assert emb.usage.calls == 1 + r.n and rr.usage.calls == r.n


# ---- выбор моделей в service -----------------------------------------------------

def test_build_runtime_uses_api_from_env(fake, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # не подхватывать .env проекта
    monkeypatch.setenv("LLM_PROVIDER", "")
    monkeypatch.setenv("EMBED_PROVIDER", "ollama")
    monkeypatch.setenv("EMBED_BASE_URL", fake.url)
    monkeypatch.setenv("RERANK_PROVIDER", "vllm")
    monkeypatch.setenv("RERANK_BASE_URL", fake.url)
    rt = build_runtime()
    assert rt.embedder == "api:ollama/bge-m3" and rt.reranker == "api:vllm/BAAI/bge-reranker-v2-m3"
    a = rt.assistant.ask("Как перейти на eSIM?", as_of="2026-09-01")
    assert not a.refused and any("REG-SIM" in s for s in a.sources)
    assert rt.usage["embed"].calls >= 2 and rt.usage["rerank"].calls == 1


def test_offline_ignores_api_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMBED_PROVIDER", "ollama")
    monkeypatch.setenv("EMBED_BASE_URL", "http://127.0.0.1:9/v1")  # недоступный адрес
    rt = build_runtime(offline=True)
    assert (rt.mode, rt.embedder, rt.reranker) == ("offline", "tfidf", "lexical")


def test_unknown_rerank_provider(monkeypatch):
    monkeypatch.setenv("RERANK_PROVIDER", "ollama")
    with pytest.raises(ValueError, match="RERANK_PROVIDER"):
        ApiModelSettings.from_env("rerank")
