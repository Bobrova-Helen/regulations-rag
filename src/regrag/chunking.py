"""Чанкинг по структуре документа: один чанк — один пронумерованный пункт с путём заголовков.

Пункт «1.2» сам по себе («в течение 5 рабочих дней») непонятен. Префикс
«Порядок возврата денежных средств > 1. Основания для возврата» делает его
самодостаточным: это помогает и поиску, и человеку, читающему цитату.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str          # например REG-REFUND@2026-03-01#1.2
    doc_id: str
    title: str
    product: str
    effective_from: str    # дата редакции в формате ISO
    section: str
    point: str
    text: str              # текст пункта — именно он цитируется

    @property
    def context(self) -> str:
        """Текст для индексации: путь заголовков + пункт."""
        return f"{self.title} > {self.section} > п. {self.point}. {self.text}"

    @property
    def ref(self) -> str:
        """Ссылка на источник для человека."""
        return f"{self.doc_id}, ред. от {self.effective_from}, п. {self.point}"


def chunk_documents(documents: list[dict]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        for section, points in doc["sections"]:
            for point, text in points:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc['doc_id']}@{doc['effective_from']}#{point}",
                        doc_id=doc["doc_id"],
                        title=doc["title"],
                        product=doc["product"],
                        effective_from=doc["effective_from"],
                        section=section,
                        point=point,
                        text=text,
                    )
                )
    return chunks
