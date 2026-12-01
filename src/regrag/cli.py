"""Командная строка.

    regrag serve                          веб-сервис с окном для вопросов (http://127.0.0.1:8080)
    regrag ask "Вопрос" --as-of 2026-09-01
    regrag eval                           метрики на эталонном наборе
    regrag check                          проверить связь с Qwen, эмбеддером и реранкером по API
    regrag pairs data/train_pairs.jsonl   пары для дообучения эмбеддера

Настройки моделей берутся из .env (см. .env.example). Флаг --offline отключает все вызовы по API.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time

from regrag.chunking import chunk_documents
from regrag.config import ApiModelSettings, LLMSettings, load_dotenv
from regrag.corpus import DOCUMENTS
from regrag.evaluate import eval_answers, eval_retrieval
from regrag.finetune_data import build_pairs, save_jsonl
from regrag.golden import GOLDEN
from regrag.http_api import ApiError
from regrag.llm import QwenClient
from regrag.remote import ApiEmbedder, ApiReranker
from regrag.service import build_runtime


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--offline", action="store_true",
                   help="без вызовов по API: TF-IDF, лексический реранкер, дословная цитата вместо LLM")
    p.add_argument("--embedder", help="локальная модель sentence-transformers или путь (важнее EMBED_PROVIDER)")
    p.add_argument("--reranker", help="локальная модель cross-encoder (важнее RERANK_PROVIDER)")
    p.add_argument("--min-score", type=float, help="порог реранкера для отказа (по умолчанию 0.25)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="regrag", description="RAG-ассистент по регламентам")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ask = sub.add_parser("ask", help="задать вопрос")
    p_ask.add_argument("question")
    p_ask.add_argument("--as-of", default=dt.date.today().isoformat(), help="дата ГГГГ-ММ-ДД")
    p_ask.add_argument("--product", choices=["mobile", "home_internet"])
    _add_model_args(p_ask)

    p_eval = sub.add_parser("eval", help="метрики на эталонном наборе")
    _add_model_args(p_eval)

    p_srv = sub.add_parser("serve", help="запустить веб-сервис")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--reload", action="store_true", help="перезапуск при изменении кода")

    sub.add_parser("check", aliases=["check-llm"], help="проверить связь с моделями по API")

    p_pairs = sub.add_parser("pairs", help="пары для дообучения эмбеддера")
    p_pairs.add_argument("out")

    args = ap.parse_args(argv)

    if args.cmd == "pairs":
        pairs = build_pairs(chunk_documents(DOCUMENTS))
        save_jsonl(pairs, args.out)
        print(f"{len(pairs)} пар -> {args.out}")
        return

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("regrag.api:app", host=args.host, port=args.port, reload=args.reload)
        return

    if args.cmd in ("check", "check-llm"):
        sys.exit(_check())

    try:
        _run(args)
    except (ApiError, ValueError) as e:
        sys.exit(f"Ошибка: {e}\nПроверьте, что модели запущены, и настройки в .env (regrag check), "
                 f"или запустите с флагом --offline.")


def _check() -> int:
    """Один пробный вызов к каждой настроенной модели. Возвращает код выхода: 0 — всё работает."""
    load_dotenv()
    failed = 0

    def run(name: str, fn) -> None:
        nonlocal failed
        t0 = time.perf_counter()
        try:
            result = fn()
        except (ApiError, ValueError) as e:
            failed += 1
            print(f"  {name}: ОШИБКА — {e}")
        else:
            print(f"  {name}: работает за {time.perf_counter() - t0:.1f} с — {result}")

    try:
        llm = LLMSettings.from_env()
        emb = ApiModelSettings.from_env("embed")
        rr = ApiModelSettings.from_env("rerank")
    except ValueError as e:
        print(f"Ошибка в .env: {e}")
        return 1

    if llm:
        print(f"LLM: {llm.provider}/{llm.model} ({llm.base_url})")
        client = QwenClient(llm, max_tokens=32)
        run("ответ", lambda: repr(client.chat([{"role": "user", "content": "Ответь одним словом: работает?"}])))
    else:
        print("LLM: не настроен (LLM_PROVIDER пустой) — ответы будут дословными цитатами")

    if emb:
        print(f"Эмбеддер: {emb.label} ({emb.base_url})")
        run("эмбеддинг", lambda: f"размерность {ApiEmbedder(emb).encode(['проверка связи']).shape[1]}")
    else:
        print("Эмбеддер: по API не настроен (EMBED_PROVIDER пустой) — локальная модель или TF-IDF")

    if rr:
        print(f"Реранкер: {rr.label} ({rr.base_url})")

        def rerank_probe() -> str:
            s = ApiReranker(rr).score("возврат денег", ["Возврат денежных средств на карту.", "Роуминг в Европе."])
            ok = "порядок верный" if s[0] > s[1] else "ПОРЯДОК НЕВЕРНЫЙ"
            return f"оценки {s[0]:.3f} и {s[1]:.3f}, {ok}"
        run("реранкинг", rerank_probe)
    else:
        print("Реранкер: по API не настроен (RERANK_PROVIDER пустой) — локальная модель или лексический")
    return 1 if failed else 0


def _run(args: argparse.Namespace) -> None:
    """Команды ask и eval: собрать ассистента и выполнить."""
    rt = build_runtime(offline=args.offline, embedder=args.embedder, reranker=args.reranker, min_score=args.min_score)
    print(f"Модели — {rt.summary}", file=sys.stderr)

    if args.cmd == "ask":
        a = rt.assistant.ask(args.question, as_of=args.as_of, product=args.product)
        print(a.text)
        for s in a.sources:
            print("  источник:", s)
        return

    r = eval_retrieval(rt.assistant.index, GOLDEN)
    print(f"Поиск ({r.n} вопросов): " + ", ".join(f"Recall@{k}={v:.2f}" for k, v in r.recall_at.items())
          + f", MRR={r.mrr:.2f}, устаревшая редакция в top-1: {r.stale_edition_in_top1}")
    a = eval_answers(rt.assistant, GOLDEN)
    print(f"Ответы: верных с подтверждённой цитатой {a.correct_grounded:.0%}, ложных отказов {a.false_refusals:.0%}; "
          f"правильных отказов на {a.unanswerable} вопросах без ответа {a.correct_refusals:.0%}")
    names = {"llm": "LLM", "embed": "Эмбеддер", "rerank": "Реранкер"}
    for key, u in rt.usage.items():
        if not u.calls:
            continue
        lat = sorted(u.latencies)
        p50, p95 = lat[len(lat) // 2], lat[int(0.95 * (len(lat) - 1))]
        tokens = f", токены {u.prompt_tokens}+{u.completion_tokens}" if key == "llm" else ""
        print(f"{names[key]}: вызовов {u.calls}{tokens}, задержка p50={p50:.2f} с, p95={p95:.2f} с")

if __name__ == "__main__":
    main()
