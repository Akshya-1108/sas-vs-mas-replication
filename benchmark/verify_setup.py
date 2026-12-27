"""
Verify the benchmark setup:
1. Confirms train / val / test splits exist and are strictly disjoint.
2. Tests BM25S search_corpus + read_document on a sample training query.
3. Tests the programmatic grader.
4. Checks local Ollama connectivity and lists available models.
"""

from __future__ import annotations

import json
from pathlib import Path

import requests

from grader import grade_answer
from tools import CorpusEnvironment

DATA_DIR = Path(__file__).parent / "data"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    print("=== 1. Checking Data Splits ===")
    train = load_jsonl(DATA_DIR / "train.jsonl")
    val = load_jsonl(DATA_DIR / "val.jsonl")
    test = load_jsonl(DATA_DIR / "test.jsonl")

    train_ids = {x["id"] for x in train}
    val_ids = {x["id"] for x in val}
    test_ids = {x["id"] for x in test}

    assert train_ids.isdisjoint(val_ids), "Train and Val overlap!"
    assert train_ids.isdisjoint(test_ids), "Train and Test overlap!"
    assert val_ids.isdisjoint(test_ids), "Val and Test overlap!"
    print(f"OK: Disjoint splits -> train={len(train)}, val={len(val)}, test={len(test)}")

    print("\n=== 2. Testing BM25S Tools ===")
    env = CorpusEnvironment()
    sample = train[0]
    print(f"Sample Train Q: {sample['question']}")
    hits = env.search_corpus(sample["question"], top_k=3)
    for h in hits:
        print(f"  - [{h['doc_id']}] {h['title']} (score={h['score']})")
    doc = env.read_document(hits[0]["doc_id"])
    print(f"Opened {doc['doc_id']} ({len(doc['text'])} chars)")

    print("\n=== 3. Testing Grader ===")
    gold = sample["answer"]
    print(f"Gold answer: {gold!r}")
    print(f"Exact match check: {grade_answer(gold, gold)}")
    print(f"Wrong answer check: {grade_answer('completely wrong', gold)}")

    print("\n=== 4. Checking Local Ollama Server ===")
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=3)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        if models:
            print(f"OK: Ollama is running. Installed models: {', '.join(models)}")
        else:
            print("Ollama is running, but no models are pulled yet. Try: ollama pull qwen2.5:7b")
    except Exception as e:
        print(f"Could not reach Ollama at http://localhost:11434 ({e})")
        print("Make sure Ollama is installed and running (`ollama serve` or launch the Ollama app).")


if __name__ == "__main__":
    main()
