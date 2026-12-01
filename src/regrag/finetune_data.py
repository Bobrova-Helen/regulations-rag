"""Обучающие пары для дообучения эмбеддера: запрос -> нужный фрагмент + трудный негатив.

Здесь запросы генерируются из корпуса простыми шаблонами, чтобы пайплайн работал целиком.
В проде пары берут из реальных вопросов операторов (логи поиска) и пунктов, которыми они
в итоге воспользовались: именно это даёт прирост на домене.

Трудный негатив — тот же пункт из ДРУГОЙ редакции того же документа. Это ровно та путаница,
которую энкодер должен научиться различать. В эталонный набор (golden.py) такие запросы не попадают.
"""

from __future__ import annotations

import json
import random

from .chunking import Chunk


def _pseudo_queries(c: Chunk) -> list[str]:
    section = c.section.split(". ", 1)[-1]
    first_clause = c.text.split(",")[0].split(" выполняется")[0].rstrip(".")
    return [f"{section.lower()}: {first_clause.lower()}?", f"{c.title.lower()} — {section.lower()}"]


def build_pairs(chunks: list[Chunk], seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by_point: dict[tuple[str, str], list[Chunk]] = {}
    for c in chunks:
        by_point.setdefault((c.doc_id, c.point), []).append(c)
    pairs = []
    for c in chunks:
        siblings = [s for s in by_point[(c.doc_id, c.point)] if s.chunk_id != c.chunk_id and s.text != c.text]
        others = [o for o in chunks if o.doc_id != c.doc_id]
        neg = siblings[0] if siblings else rng.choice(others)
        for q in _pseudo_queries(c):
            pairs.append({"anchor": q, "positive": c.context, "negative": neg.context})
    return pairs


def save_jsonl(pairs: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
