"""Веб-сервис на FastAPI: страница с окном для вопроса и JSON API.

Запуск:  regrag serve      (или: uvicorn regrag.api:app --port 8080)
Страница: http://127.0.0.1:8080
Документация API (Swagger): http://127.0.0.1:8080/docs
"""

from __future__ import annotations

import datetime as dt
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from regrag.http_api import ApiError
from regrag.service import Runtime, build_runtime

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, examples=["За какой срок возвращают деньги при ошибочном списании?"])
    as_of: dt.date = Field(default_factory=dt.date.today, description="Дата, на которую нужен ответ")
    product: Literal["mobile", "home_internet"] | None = None


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    mode: str
    retrieval: str
    seconds: float


class Health(BaseModel):
    status: str
    mode: str
    embedder: str
    reranker: str
    chunks: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    # индекс и клиенты моделей создаются один раз при старте сервиса;
    # если эмбеддер по API недоступен, сервис не запустится и покажет причину в консоли
    app.state.rt = build_runtime()
    yield


app = FastAPI(title="RAG-ассистент по регламентам", version="0.3.0", lifespan=lifespan)


def _rt() -> Runtime:
    return app.state.rt


@app.get("/", include_in_schema=False)
def index_page() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health", response_model=Health)
def health() -> Health:
    rt = _rt()
    return Health(status="ok", mode=rt.mode, embedder=rt.embedder, reranker=rt.reranker, chunks=rt.n_chunks)


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    # обычная (не async) функция: FastAPI выполнит её в пуле потоков,
    # поэтому долгий запрос к LLM не блокирует остальные запросы
    rt = _rt()
    t0 = time.perf_counter()
    try:
        a = rt.assistant.ask(req.question, as_of=req.as_of.isoformat(), product=req.product)
    except (ApiError, ValueError) as e:
        # модель по API недоступна или ответила в неожиданном формате
        raise HTTPException(status_code=502, detail=f"Ошибка модели: {e}") from e
    return AskResponse(answer=a.text, refused=a.refused, sources=a.sources, mode=rt.mode,
                       retrieval=f"эмбеддер {rt.embedder}, реранкер {rt.reranker}",
                       seconds=round(time.perf_counter() - t0, 2))
