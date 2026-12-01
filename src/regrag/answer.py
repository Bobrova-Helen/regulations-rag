"""Генерация ответа с обязательными цитатами и их проверкой.

Договорённость с генератором: каждое утверждение заканчивается ссылкой [n], а точная
формулировка из источника приводится в «кавычках-ёлочках». Затем проверка убеждается,
что каждая цитата дословно есть в источнике [n]. Если поиск ничего релевантного не нашёл
или проверка не прошла и после повторной попытки, ассистент отказывает, а не отвечает «из головы».
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .retrieval import Hit, HybridIndex

REFUSAL = "В регламентах не найдено подтверждения. Уточните вопрос или обратитесь к старшему специалисту."

SYSTEM_PROMPT = (
    "Ты помощник оператора контакт-центра. Отвечай только по приведённым фрагментам регламентов. "
    "Отвечай кратко, одним-двумя предложениями. "
    "Каждое утверждение заканчивай ссылкой на источник в виде [n] и приводи точную цитату из него "
    "в «кавычках-ёлочках», слово в слово. "
    "Если во фрагментах нет ответа, ответь ровно: НЕТ ДАННЫХ."
)


def build_prompt(question: str, hits: list[Hit]) -> list[dict]:
    """Сообщения для чат-модели: системная инструкция + пронумерованные фрагменты + вопрос."""
    sources = "\n".join(f"[{n}] ({h.chunk.ref}) {h.chunk.text}" for n, h in enumerate(hits, 1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Фрагменты:\n{sources}\n\nВопрос: {question}"},
    ]


class Generator(Protocol):
    """Всё, что умеет превратить сообщения чата в текст ответа: QwenClient или офлайн-заглушка."""

    def generate(self, messages: list[dict]) -> str: ...


class ExtractiveGenerator:
    """Офлайн-генератор для тестов и демо без LLM: дословно цитирует лучший фрагмент."""

    def generate(self, messages: list[dict]) -> str:
        m = re.search(r"^\[1\] \([^)]*\) (.+)$", messages[-1]["content"], re.M)
        return f"Согласно регламенту: «{m.group(1)}» [1]" if m else "НЕТ ДАННЫХ"


_CITE = re.compile(r"\[(\d+)\]")
_QUOTE = re.compile(r"«([^»]+)»")


def _norm(s: str) -> str:
    """Нормализация для сравнения цитат: регистр, ё/е, пробелы, точка в конце."""
    return re.sub(r"\s+", " ", s.lower().replace("ё", "е")).strip(" .")


def check_citations(answer: str, hits: list[Hit]) -> list[str]:
    """Список проблем с цитатами; пустой список — ответ подтверждён источниками."""
    problems = []
    cites = [int(c) for c in _CITE.findall(answer)]
    if not cites:
        problems.append("нет ни одной ссылки [n]")
    for c in cites:
        if not 1 <= c <= len(hits):
            problems.append(f"ссылка [{c}] на несуществующий источник")
    # каждая цитата должна найтись хотя бы в одном из процитированных источников
    cited_texts = [_norm(hits[c - 1].chunk.text) for c in cites if 1 <= c <= len(hits)]
    quotes = _QUOTE.findall(answer)
    if cites and not quotes:
        problems.append("нет ни одной цитаты в «ёлочках»")
    for q in quotes:
        if not any(_norm(q) in t for t in cited_texts):
            problems.append(f"цитата не найдена в источниках: «{q[:60]}»")
    return problems


@dataclass
class Answer:
    text: str
    refused: bool
    sources: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


class Assistant:
    """Связывает поиск, генерацию и проверку цитат в один вызов ask()."""

    def __init__(self, index: HybridIndex, generator: Generator | None = None,
                 min_rerank_score: float = 0.25, top_k: int = 4, max_retries: int = 1):
        self.index, self.generator = index, generator or ExtractiveGenerator()
        self.min_rerank_score, self.top_k, self.max_retries = min_rerank_score, top_k, max_retries

    def ask(self, question: str, as_of: str, product: str | None = None) -> Answer:
        hits = self.index.search(question, as_of=as_of, product=product, top_k=self.top_k)
        # порог реранкера: слабые совпадения не отдаём модели, чтобы не провоцировать выдумку
        hits = [h for h in hits if h.rerank_score >= self.min_rerank_score]
        if not hits:
            return Answer(REFUSAL, refused=True)
        messages = build_prompt(question, hits)
        problems: list[str] = []
        for _ in range(self.max_retries + 1):
            text = self.generator.generate(messages)
            if "НЕТ ДАННЫХ" in text:
                return Answer(REFUSAL, refused=True)
            problems = check_citations(text, hits)
            if not problems:
                used = sorted({int(c) for c in _CITE.findall(text)})
                return Answer(text, refused=False, sources=[hits[c - 1].chunk.ref for c in used])
            # повторная попытка: показываем модели, что именно не прошло проверку
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Проверка цитат не пройдена: " + "; ".join(problems)
                 + ". Исправь ответ: цитируй дословно и только из приведённых фрагментов."},
            ]
        return Answer(REFUSAL, refused=True, problems=problems)
