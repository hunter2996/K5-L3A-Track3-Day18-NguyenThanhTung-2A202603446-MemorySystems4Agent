from __future__ import annotations

import dataclasses
import json
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear in answer."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Offline heuristic quality score in [0.0, 5.0].

    Formula:
    - Recall coverage: 3.5 * recall_points(answer, expected)  -> [0, 3.5]
    - Conciseness/completeness: +1.0 if 10 <= len <= 280 else +0.5 if non-empty -> [0, 1.0]
    - Directness bonus: +0.5 if recall > 0 and not a fallback/unknown reply -> [0, 0.5]
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    recall = recall_points(cleaned, expected)
    score = 3.5 * recall

    if 10 <= len(cleaned) <= 280:
        score += 1.0
    else:
        score += 0.5

    norm_ans = _norm(cleaned)
    is_fallback = "chưa có thông tin" in norm_ans or "không biết" in norm_ans
    if recall > 0.0 and not is_fallback:
        score += 0.5

    return round(max(0.0, min(5.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a conversation suite using the unified protocol."""

    _ = config
    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    initial_sizes = {uid: agent.memory_file_size(uid) for uid in users}

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}::train"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, q_item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall-{q_idx}"
            used_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, q_item["question"])
            answer = result["response"]
            expected = q_item.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    unique_threads = list(dict.fromkeys(used_threads))
    agent_tokens_only = sum(agent.token_usage(t) for t in unique_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(t) for t in unique_threads)
    compactions = sum(agent.compaction_count(t) for t in unique_threads)

    final_sizes = {uid: agent.memory_file_size(uid) for uid in users}
    memory_growth_bytes = sum(final_sizes[uid] - initial_sizes[uid] for uid in users)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-style markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(title: str, dataset: list[dict[str, Any]], base_config) -> str:
    with tempfile.TemporaryDirectory() as tmpdir:
        suite_config = dataclasses.replace(base_config, state_dir=Path(tmpdir), live_mode=False)
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, dataset, suite_config),
            run_agent_benchmark("Advanced", advanced, dataset, suite_config),
        ]
    return f"## {title}\n\n{format_rows(rows)}"


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites offline."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark (10 conversations, 101 turns, 14 recall questions)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)", stress, config))


if __name__ == "__main__":
    main()
