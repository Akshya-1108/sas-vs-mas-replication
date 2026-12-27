"""
Quick live smoke test for Ollama (`qwen2.5:7b`) + SharedExecutionHarness + CorpusEnvironment.

Run once `ollama pull qwen2.5:7b` finishes:
    .\.venv\Scripts\python.exe scripts\check_ollama.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.tools import TOOL_SCHEMAS, CorpusEnvironment
from harness import BudgetConfig, ModelConfig, OllamaClient, SharedExecutionHarness, TaskSession


def main() -> None:
    env = CorpusEnvironment()
    client = OllamaClient(ModelConfig.ollama_qwen25_7b(shadow_pricing=True))
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=4,
            max_tool_calls=4,
            timeout_seconds=120.0,
            max_cost_usd=0.50,
        ),
        system_label="ollama_smoke_test",
        tool_executor=env.execute_tool,
    )

    def simple_sas(session: TaskSession) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a research assistant. Use search_corpus once to check the corpus, "
                    "then reply concisely with a title you found."
                ),
            },
            {"role": "user", "content": "Search the corpus for 'film' and name one title."},
        ]
        for _ in range(3):
            resp = session.chat_completion(
                context_id="main",
                messages=messages,
                tools=TOOL_SCHEMAS,
            )
            messages.append(resp.to_assistant_message())
            if not resp.tool_calls:
                return resp.content.strip()
            for tc in resp.tool_calls:
                tool_result = session.execute_tool(
                    context_id="main",
                    tool_name=tc.name,
                    arguments=tc.arguments,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result,
                    }
                )
        return "No final answer produced."

    result = harness.run_task(task_id="smoke_001", agent_fn=simple_sas)
    print(json.dumps(result.telemetry.to_dict(include_events=False), indent=2))
    print("\nAnswer:", result.answer)
    if result.error:
        print("Error:", result.error)


if __name__ == "__main__":
    main()
