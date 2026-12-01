"""Оценка поиска и ответов на эталонном наборе.

Поиск:  Recall@k и MRR по вопросам, на которые есть ответ (ожидаемый фрагмент должен быть в top-k).
Ответы: доля вопросов с ответом, прошедшим проверку цитат и ссылающимся на ожидаемый фрагмент;
        доля правильных отказов на вопросах без ответа; доля ложных отказов.
"""

from __future__ import annotations

from dataclasses import dataclass

from .answer import Assistant
from .retrieval import HybridIndex


@dataclass
class RetrievalReport:
    n: int
    recall_at: dict[int, float]
    mrr: float
    stale_edition_in_top1: int   # top-1 из недействующей редакции (должно быть 0)


def eval_retrieval(index: HybridIndex, golden: list[dict], ks=(1, 3, 5), rerank: bool = True) -> RetrievalReport:
    items = [g for g in golden if g["expected"]]
    hits_at = {k: 0 for k in ks}
    rr, stale = 0.0, 0
    for g in items:
        hits = index.search(g["q"], as_of=g["as_of"], product=g["product"], top_k=max(ks), rerank=rerank)
        ids = [h.chunk.chunk_id for h in hits]
        for k in ks:
            hits_at[k] += g["expected"] in ids[:k]
        if g["expected"] in ids:
            rr += 1 / (ids.index(g["expected"]) + 1)
        if hits and hits[0].chunk.doc_id == g["expected"].split("@")[0] and ids[0].split("#")[0] != g["expected"].split("#")[0]:
            stale += 1
    n = len(items)
    return RetrievalReport(n, {k: hits_at[k] / n for k in ks}, rr / n, stale)


@dataclass
class AnswerReport:
    answerable: int
    correct_grounded: float
    false_refusals: float
    unanswerable: int
    correct_refusals: float


def eval_answers(assistant: Assistant, golden: list[dict]) -> AnswerReport:
    ans = [g for g in golden if g["expected"]]
    no = [g for g in golden if not g["expected"]]
    ok = fr = cr = 0
    for g in ans:
        a = assistant.ask(g["q"], as_of=g["as_of"], product=g["product"])
        expected_ref = g["expected"].split("@")[0]
        if a.refused:
            fr += 1
        elif any(s.startswith(expected_ref) and g["expected"].split("#")[1] in s and g["expected"].split("@")[1].split("#")[0] in s
                 for s in a.sources):
            ok += 1
    for g in no:
        cr += assistant.ask(g["q"], as_of=g["as_of"], product=g["product"]).refused
    return AnswerReport(len(ans), ok / len(ans), fr / len(ans), len(no), cr / max(1, len(no)))
