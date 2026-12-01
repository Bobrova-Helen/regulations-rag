"""Тесты веб-сервиса. Запускаются, если установлены fastapi и httpx (pip install -e ".[dev]")."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from regrag.api import app  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # офлайн-режим: тесты не должны зависеть от настоящей модели
    mp = pytest.MonkeyPatch()
    mp.setenv("LLM_PROVIDER", "")
    mp.chdir(tmp_path_factory.mktemp("noenv"))  # чтобы не подхватить .env из проекта
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_page_has_question_box(client):
    r = client.get("/")
    assert r.status_code == 200 and 'id="question"' in r.text


def test_health(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["mode"] == "offline" and h["chunks"] > 0


def test_ask_returns_answer_with_source(client):
    r = client.post("/api/ask", json={"question": "Как перейти на eSIM?", "as_of": "2026-09-01"})
    data = r.json()
    assert r.status_code == 200 and not data["refused"]
    assert any("REG-SIM" in s for s in data["sources"])


def test_ask_validates_input(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "Как перейти на eSIM?", "product": "tv"}).status_code == 422
