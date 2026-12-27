"""
Download a lightweight multi-hop slice of HotpotQA (distractor split),
build a unified deduplicated document corpus, create strict disjoint
Train / Validation / Test splits, and build a local BM25S search index.

Usage:
    python setup_dataset.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import bm25s
from datasets import load_dataset

DATA_DIR = Path(__file__).parent / "data"
INDEX_DIR = DATA_DIR / "bm25_index"

SEED = 42
N_TRAIN = 15
N_VAL = 15
N_TEST = 30
TOTAL_QUERIES = N_TRAIN + N_VAL + N_TEST


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Streaming HotpotQA (distractor, validation split) from HuggingFace...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)

    # Pull first 400 validation examples and balance across 'bridge' and 'comparison'
    rng = random.Random(SEED)
    by_type: dict[str, list[dict]] = {}
    for idx, row in enumerate(ds):
        qtype = row.get("type", "bridge")
        by_type.setdefault(qtype, []).append(row)
        if idx >= 399:
            break

    # Sample proportionally (roughly 80% bridge, 20% comparison, matching HotpotQA)
    n_comp = min(len(by_type.get("comparison", [])), TOTAL_QUERIES // 5)
    n_bridge = TOTAL_QUERIES - n_comp

    sampled = (
        rng.sample(by_type["bridge"], n_bridge)
        + rng.sample(by_type["comparison"], n_comp)
    )
    rng.shuffle(sampled)

    # Build deduplicated corpus across all sampled questions
    title_to_doc_id: dict[str, str] = {}
    corpus: list[dict] = []

    def get_or_add_doc(title: str, sentences: list[str]) -> str:
        if title not in title_to_doc_id:
            doc_id = f"doc_{len(corpus) + 1:04d}"
            title_to_doc_id[title] = doc_id
            text = " ".join(s.strip() for s in sentences if s.strip())
            corpus.append({"doc_id": doc_id, "title": title, "text": text})
        return title_to_doc_id[title]

    formatted_tasks: list[dict] = []
    for item in sampled:
        titles = item["context"]["title"]
        sentences_list = item["context"]["sentences"]
        for title, sents in zip(titles, sentences_list):
            get_or_add_doc(title, sents)

        supporting_titles = sorted(set(item["supporting_facts"]["title"]))
        supporting_doc_ids = [
            title_to_doc_id[t] for t in supporting_titles if t in title_to_doc_id
        ]

        formatted_tasks.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answer": item["answer"],
                "type": item["type"],
                "level": item["level"],
                "supporting_doc_ids": supporting_doc_ids,
            }
        )

    # Strict disjoint splits
    train_tasks = formatted_tasks[:N_TRAIN]
    val_tasks = formatted_tasks[N_TRAIN : N_TRAIN + N_VAL]
    test_tasks = formatted_tasks[N_TRAIN + N_VAL :]

    assert len(train_tasks) == N_TRAIN
    assert len(val_tasks) == N_VAL
    assert len(test_tasks) == N_TEST

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(DATA_DIR / "corpus.jsonl", corpus)
    write_jsonl(DATA_DIR / "train.jsonl", train_tasks)
    write_jsonl(DATA_DIR / "val.jsonl", val_tasks)
    write_jsonl(DATA_DIR / "test.jsonl", test_tasks)

    print(f"Saved {len(corpus)} unique documents to {DATA_DIR / 'corpus.jsonl'}")
    print(f"Saved splits: train={len(train_tasks)}, val={len(val_tasks)}, test={len(test_tasks)}")

    # Build BM25S lexical search index
    print("Building BM25S index...")
    doc_texts = [f"{doc['title']}. {doc['text']}" for doc in corpus]
    corpus_tokens = bm25s.tokenize(doc_texts, stopwords="en", show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=False)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    retriever.save(str(INDEX_DIR))
    print(f"Saved BM25S index to {INDEX_DIR}")
    print("Dataset setup complete!")


if __name__ == "__main__":
    main()
