import pytest

from regrag.answer import REFUSAL, Assistant, check_citations
from regrag.chunking import chunk_documents
from regrag.corpus import DOCUMENTS
from regrag.evaluate import eval_retrieval
from regrag.finetune_data import build_pairs
from regrag.golden import GOLDEN
from regrag.retrieval import BM25, HybridIndex, rrf


@pytest.fixture(scope="module")
def chunks():
    return chunk_documents(DOCUMENTS)


@pytest.fixture(scope="module")
def index(chunks):
    return HybridIndex(chunks)


# ---- чанкинг -----------------------------------------------------------------

def test_one_chunk_per_point_with_heading_path(chunks):
    assert len(chunks) == sum(len(p) for d in DOCUMENTS for _, p in d["sections"])
    c = next(c for c in chunks if c.chunk_id == "REG-REFUND@2026-03-01#1.2")
    assert c.context.startswith("Порядок возврата денежных средств > 1. Основания для возврата > п. 1.2")
    assert c.ref == "REG-REFUND, ред. от 2026-03-01, п. 1.2"


def test_chunk_ids_unique(chunks):
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# ---- компоненты поиска ------------------------------------------------

def test_bm25_prefers_matching_doc():
    s = BM25(["возврат денег на карту", "роуминг за границей"]).scores("возврат на карту")
    assert s[0] > s[1]


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [1, 3, 2]])
    assert max(fused, key=fused.get) == 1


# ---- фильтры ------------------------------------------------------------------

def test_only_edition_in_force(index):
    old = {index.chunks[i].effective_from for i in index.allowed("2025-09-01") if index.chunks[i].doc_id == "REG-REFUND"}
    new = {index.chunks[i].effective_from for i in index.allowed("2026-09-01") if index.chunks[i].doc_id == "REG-REFUND"}
    assert old == {"2025-01-01"} and new == {"2026-03-01"}


def test_product_filter_keeps_all_products_docs(index):
    products = {index.chunks[i].product for i in index.allowed("2026-09-01", product="home_internet")}
    assert products == {"home_internet", "all"}


def test_nothing_before_first_edition(index):
    assert index.search("возврат", as_of="2024-01-01") == []


# ---- качество на эталонном наборе (защита от регрессий) -------------------------------

def test_retrieval_quality_floor(index):
    r = eval_retrieval(index, GOLDEN)
    assert r.stale_edition_in_top1 == 0
    assert r.recall_at[3] >= 0.95
    assert r.mrr >= 0.85


def test_reranker_improves_mrr(index):
    assert eval_retrieval(index, GOLDEN, rerank=True).mrr > eval_retrieval(index, GOLDEN, rerank=False).mrr


def test_answer_uses_edition_in_force(index):
    a = Assistant(index)
    old = a.ask("За какой срок возвращают деньги при ошибочном списании?", as_of="2025-09-01")
    new = a.ask("За какой срок возвращают деньги при ошибочном списании?", as_of="2026-09-01")
    assert old.sources and all("ред. от 2025-01-01" in s for s in old.sources)
    assert new.sources and all("ред. от 2026-03-01" in s for s in new.sources)
    assert "10 рабочих дней" not in new.text  # устаревшее правило не попадает в ответ


# ---- проверка цитат и отказ -------------------------------------------------

def test_citation_check(index):
    hits = index.search("срок возврата при ошибочном списании", as_of="2026-09-01")
    good = f"Срок: «{hits[0].chunk.text}» [1]"
    assert check_citations(good, hits) == []
    assert check_citations("Срок 3 дня.", hits)                                  # нет ссылки
    assert check_citations("«в течение 3 рабочих дней» [1]", hits)               # цитаты нет в источнике
    assert check_citations(f"«{hits[0].chunk.text}» [9]", hits)                  # источник вне диапазона


class _Hallucinating:
    def generate(self, messages):
        return "Возврат за 1 день «в течение 1 рабочего дня» [1]"


def test_refuses_when_citation_check_keeps_failing(index):
    a = Assistant(index, generator=_Hallucinating()).ask("срок возврата денег", as_of="2026-09-01")
    assert a.refused and a.text == REFUSAL and a.problems


def test_refuses_when_nothing_relevant(index):
    a = Assistant(index, min_rerank_score=0.35).ask("Можно ли оплатить счёт криптовалютой?", as_of="2026-09-01")
    assert a.refused


# ---- данные для дообучения ---------------------------------------------------------------

def test_pairs_use_other_edition_as_hard_negative(chunks):
    pairs = build_pairs(chunks)
    p = next(p for p in pairs if "п. 1.2. Возврат по ошибочному списанию" in p["positive"] and "5 рабочих" in p["positive"])
    assert "10 рабочих дней" in p["negative"]
    golden_questions = {g["q"].lower() for g in GOLDEN}
    assert not any(p["anchor"] in golden_questions for p in pairs)  # нет утечки эталонных вопросов в обучение
