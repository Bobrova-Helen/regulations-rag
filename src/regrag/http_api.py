"""Общий HTTP-вызов для всех моделей по API: LLM, эмбеддер, реранкер.

Только stdlib (urllib). Повторяет запрос при временных ошибках (408, 409, 429, 5xx, обрыв
соединения, таймаут) с экспоненциальной паузой. При постоянных ошибках (401, 404, неверная
модель) сразу падает с понятным сообщением: повтор их не исправит.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


class ApiError(RuntimeError):
    """Ошибка вызова модели по API, которую не исправить повтором (ключ, адрес, модель)."""


@dataclass
class Usage:
    """Счётчики вызовов, токенов и времени — для оценки стоимости и задержки."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    latencies: list[float] = field(default_factory=list)

    def add(self, data: dict, seconds: float) -> None:
        u = (data.get("usage") or {}) if isinstance(data, dict) else {}
        self.calls += 1
        self.prompt_tokens += int(u.get("prompt_tokens", 0) or u.get("total_tokens", 0) or 0)
        self.completion_tokens += int(u.get("completion_tokens", 0) or 0)
        self.seconds += seconds
        self.latencies.append(seconds)


def post_json(url: str, body: dict, *, api_key: str, timeout: float, max_retries: int,
              who: str, usage: Usage | None = None, error_cls: type[ApiError] = ApiError):
    """POST JSON с повторами. Возвращает разобранный JSON-ответ."""
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, data=payload, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            if e.code not in RETRYABLE:
                raise error_cls(f"{who}: HTTP {e.code} — {detail}") from e
            last_err = error_cls(f"HTTP {e.code} — {detail}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = e
        else:
            if usage is not None:
                usage.add(data, time.perf_counter() - t0)
            return data
        if attempt < max_retries:
            pause = min(2 ** attempt, 20)
            log.warning("%s: попытка %d не удалась (%s), повтор через %d с", who, attempt + 1, last_err, pause)
            time.sleep(pause)
    raise error_cls(f"{who} недоступен после {max_retries + 1} попыток: {last_err}")
