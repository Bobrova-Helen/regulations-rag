"""Дообучение BAAI/bge-m3 на тройках (запрос, нужный фрагмент, трудный негатив).

НЕ запускался в среде, где писался проект (нет GPU и sentence-transformers).
Написан по API Trainer из sentence-transformers v3+; сверьте версии пакетов.

    pip install -e ".[ml]"
    python scripts/finetune_embedder.py --out models/bge-m3-reg --epochs 1
    regrag eval --offline --embedder models/bge-m3-reg      # сравнить Recall@k и MRR с базовой моделью

Ориентир по памяти: bge-m3 (~570M параметров) с батчем 16 и max_seq_length 256 помещается
на GPU 24 ГБ в fp16; при меньшей памяти уменьшите батч или длину последовательности.
"""

from __future__ import annotations

import argparse

from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss

from regrag.chunking import chunk_documents
from regrag.corpus import DOCUMENTS
from regrag.finetune_data import build_pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="BAAI/bge-m3")
    ap.add_argument("--out", default="models/bge-m3-reg")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    pairs = build_pairs(chunk_documents(DOCUMENTS))
    ds = Dataset.from_list(pairs)  # колонки: anchor, positive, negative

    model = SentenceTransformer(args.base)
    model.max_seq_length = 256
    loss = MultipleNegativesRankingLoss(model)  # негативы внутри батча + явный трудный негатив

    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch,
            learning_rate=args.lr,
            warmup_ratio=0.1,
            fp16=True,
            logging_steps=10,
            save_strategy="no",
        ),
        train_dataset=ds,
        loss=loss,
    )
    trainer.train()
    model.save(args.out)
    print("сохранено в", args.out)


if __name__ == "__main__":
    main()
