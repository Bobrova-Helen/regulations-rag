"""Тесты клиента Qwen на локальном фейковом сервере: без сети и без настоящей модели.

Сервер имитирует /v1/chat/completions и записывает присланные запросы, чтобы проверить,
что клиент правильно отключает thinking для каждого провайдера, повторяет запросы
при временных ошибках и сразу падает на ошибке авторизации.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from regrag import http_api
from regrag.answer import REFUSAL, Assistant
from regrag.chunking import chunk_documents
from regrag.config import LLMSettings, load_dotenv
from regrag.corpus import DOCUMENTS
from regrag.llm import LLMError, QwenClient
from regrag.retrieval import HybridIndex


class FakeQwen:
    """Сценарий ответов: список (HTTP-код, текст ответа модели). Запросы сохраняются в .requests."""

    def __init__(self):
        self.script: list[tuple[int, str]] = []
        self.requests: list[dict] = []
        self.default = (200, "ок")
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                code, text = fake.script.pop(0) if fake.script else fake.default
                payload = ({"choices": [{"message": {"content": text}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
                           if code == 200 else {"error": text})
                data = json.dumps(payload, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):  # не засорять вывод pytest
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def fake():
    f = FakeQwen()
    yield f
    f.server.shutdown()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    # паузы между повторами в тестах не нужны
    monkeypatch.setattr(http_api.time, "sleep", lambda s: None)


def settings(url: str, provider: str = "vllm", **kw) -> LLMSettings:
    base = dict(provider=provider, base_url=url, model="Qwen/Qwen3-8B", api_key="test-key",
                enable_thinking=False, timeout=5, max_retries=2)
    base.update(kw)
    return LLMSettings(**base)


MSG = [{"role": "user", "content": "привет"}]


# ---- формирование запроса ----------------------------------------------------

def test_vllm_disables_thinking_via_chat_template(fake):
    QwenClient(settings(fake.url, "vllm")).chat(MSG)
    r = fake.requests[0]
    assert r["path"] == "/v1/chat/completions"
    assert r["auth"] == "Bearer test-key"
    assert r["body"]["model"] == "Qwen/Qwen3-8B"
    assert r["body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_dashscope_disables_thinking_top_level(fake):
    QwenClient(settings(fake.url, "dashscope", model="qwen3-32b")).chat(MSG)
    assert fake.requests[0]["body"]["enable_thinking"] is False


def test_ollama_uses_no_think_switch(fake):
    QwenClient(settings(fake.url, "ollama", model="qwen3:8b")).chat(MSG)
    assert fake.requests[0]["body"]["messages"][-1]["content"].endswith("/no_think")
    assert MSG[-1]["content"] == "привет"  # исходные сообщения не изменены


def test_thinking_can_be_enabled(fake):
    QwenClient(settings(fake.url, "vllm", enable_thinking=True)).chat(MSG)
    assert "chat_template_kwargs" not in fake.requests[0]["body"]


# ---- разбор ответа -------------------------------------------------------------

def test_think_block_is_stripped(fake):
    fake.script = [(200, "<think>рассуждаю долго</think>\nГотово")]
    assert QwenClient(settings(fake.url)).chat(MSG) == "Готово"


def test_usage_is_counted(fake):
    c = QwenClient(settings(fake.url))
    c.chat(MSG)
    c.chat(MSG)
    assert (c.usage.calls, c.usage.prompt_tokens, c.usage.completion_tokens) == (2, 20, 10)


# ---- ошибки и повторы ------------------------------------------------------------

def test_retries_on_server_error_then_succeeds(fake):
    fake.script = [(503, "перегружен"), (429, "лимит"), (200, "ответ")]
    assert QwenClient(settings(fake.url, max_retries=2)).chat(MSG) == "ответ"
    assert len(fake.requests) == 3


def test_gives_up_after_max_retries(fake):
    fake.script = [(500, "ошибка")] * 5
    with pytest.raises(LLMError, match="после 3 попыток"):
        QwenClient(settings(fake.url, max_retries=2)).chat(MSG)


def test_auth_error_is_not_retried(fake):
    fake.script = [(401, "неверный ключ")]
    with pytest.raises(LLMError, match="401"):
        QwenClient(settings(fake.url)).chat(MSG)
    assert len(fake.requests) == 1


def test_unreachable_server_raises():
    with pytest.raises(LLMError, match="недоступен"):
        QwenClient(settings("http://127.0.0.1:9/v1", max_retries=0, timeout=1)).chat(MSG)


# ---- связка с ассистентом ----------------------------------------------------------

@pytest.fixture(scope="module")
def index():
    return HybridIndex(chunk_documents(DOCUMENTS))


def test_assistant_with_qwen_grounded_answer(fake, index):
    # нужный пункт гарантированно в top-3 (Recall@3 = 1), поэтому модель ссылается на [1][2][3]
    fake.script = [(200, "Возврат займёт «в течение 5 рабочих дней» [1][2][3].")]
    a = Assistant(index, QwenClient(settings(fake.url))).ask(
        "За какой срок возвращают деньги при ошибочном списании?", as_of="2026-09-01")
    assert not a.refused and a.sources
    prompt = fake.requests[0]["body"]["messages"][-1]["content"]
    assert "Фрагменты:" in prompt and "[1]" in prompt


def test_assistant_retries_then_refuses_on_hallucination(fake, index):
    fake.script = [(200, "«за 1 день» [1]"), (200, "«мгновенно» [1]")]
    a = Assistant(index, QwenClient(settings(fake.url))).ask("Срок возврата денег", as_of="2026-09-01")
    assert a.refused and a.text == REFUSAL
    second = fake.requests[1]["body"]["messages"]
    assert "Проверка цитат не пройдена" in second[-1]["content"]


def test_model_says_no_data(fake, index):
    fake.script = [(200, "НЕТ ДАННЫХ")]
    assert Assistant(index, QwenClient(settings(fake.url))).ask("Срок возврата денег", as_of="2026-09-01").refused


# ---- настройки ------------------------------------------------------------------------

def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    s = LLMSettings.from_env()
    assert s.base_url == "http://localhost:11434/v1" and s.model == "qwen3:8b" and not s.enable_thinking


def test_no_provider_means_offline(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "")
    assert LLMSettings.from_env() is None


def test_dashscope_requires_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "dashscope")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ключ"):
        LLMSettings.from_env()


def test_dotenv_does_not_override_existing(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("A_TEST=из_файла\nB_TEST='b'\n# комментарий\n", encoding="utf-8")
    monkeypatch.setenv("A_TEST", "из_окружения")
    monkeypatch.delenv("B_TEST", raising=False)
    load_dotenv(tmp_path / ".env")
    import os
    assert os.environ["A_TEST"] == "из_окружения" and os.environ["B_TEST"] == "b"
