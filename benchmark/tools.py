"""
Shared search and document-reading tools for both SAS and MAS.
Mirrors the BrowseComp-Plus 2-tool setup (BM25S search + document reader).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import bm25s

DATA_DIR = Path(__file__).parent / "data"
INDEX_DIR = DATA_DIR / "bm25_index"


class CorpusEnvironment:
    """Offline BM25S corpus search and document reader."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        corpus_path = data_dir / "corpus.jsonl"
        index_dir = data_dir / "bm25_index"
        if not corpus_path.exists() or not index_dir.exists():
            raise FileNotFoundError(
                "Corpus or BM25S index not found. Run `python setup_dataset.py` first."
            )

        self.corpus: list[dict[str, str]] = []
        self.docs_by_id: dict[str, dict[str, str]] = {}
        with corpus_path.open("r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                self.corpus.append(doc)
                self.docs_by_id[doc["doc_id"]] = doc

        self.retriever = bm25s.BM25.load(str(index_dir), load_corpus=False)

    def search_corpus(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search the local corpus with BM25S and return top_k snippets."""
        top_k = max(1, min(int(top_k), 10))
        query_tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        results, scores = self.retriever.retrieve(query_tokens, k=top_k, show_progress=False)

        hits = []
        for idx, score in zip(results[0], scores[0]):
            doc = self.corpus[int(idx)]
            snippet = doc["text"][:220].strip()
            if len(doc["text"]) > 220:
                snippet += "..."
            hits.append(
                {
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "score": round(float(score), 4),
                    "snippet": snippet,
                }
            )
        return hits

    def read_document(self, doc_id: str) -> dict[str, Any]:
        """Return the full text of a document by its doc_id."""
        doc = self.docs_by_id.get(doc_id.strip())
        if not doc:
            return {"error": f"Document '{doc_id}' not found."}
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "text": doc["text"],
        }

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Dispatch a tool call by name and return a JSON string result."""
        if name == "search_corpus":
            res = self.search_corpus(
                query=str(arguments.get("query", "")),
                top_k=int(arguments.get("top_k", 5)),
            )
        elif name == "read_document":
            res = self.read_document(doc_id=str(arguments.get("doc_id", "")))
        else:
            res = {"error": f"Unknown tool: {name}"}
        return json.dumps(res, ensure_ascii=False)


# OpenAI / Ollama compatible tool definitions
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_corpus",
            "description": (
                "Search the document corpus using keyword search (BM25). "
                "Use short, focused keyword or named-entity queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords or entity name.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (1-10, default 5).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "Read the full text of a document using its doc_id from search_corpus.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "The document ID (e.g., 'doc_0042').",
                    },
                },
                "required": ["doc_id"],
            },
        },
    },
]
