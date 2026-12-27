"""
Summarize one or more experiment telemetry JSONL files.

Usage:
    .\.venv\Scripts\python.exe scripts\summarize_logs.py logs\sas_val.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import summarize_telemetry_jsonl


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/summarize_logs.py <path_to_log.jsonl> [...]")
        sys.exit(1)

    for arg in sys.argv[1:]:
        path = Path(arg)
        summary = summarize_telemetry_jsonl(path)
        print(f"=== {path} ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
