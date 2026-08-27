"""Lightweight evaluation harness for retrieval + generation quality.

Usage:
    python evaluate.py

The script intentionally keeps the first evaluation loop transparent and inexpensive.
Extend the golden set as the product evolves.
"""
import json
from pathlib import Path
from app.rag import answer_question

GOLDEN_SET = Path("data/eval_questions.json")


def main() -> None:
    cases = json.loads(GOLDEN_SET.read_text(encoding="utf-8"))
    total = len(cases)
    answered = 0
    source_covered = 0

    print(f"Evaluating {total} test cases…\n")
    for case in cases:
        result = answer_question(case["question"])
        got_sources = {s["source"] for s in result["sources"]}
        source_ok = bool(got_sources.intersection(set(case["expected_sources"])))
        answered_ok = any(term.lower() in result["answer"].lower() for term in case["answer_contains"])
        answered += int(answered_ok)
        source_covered += int(source_ok)
        print(f"Q: {case['question']}")
        print(f"  answer_signal={answered_ok} source_covered={source_ok} latency_ms={result['latency_ms']}")

    print("\n--- Summary ---")
    print(f"Answer signal rate: {answered / total:.1%}")
    print(f"Source coverage rate: {source_covered / total:.1%}")


if __name__ == "__main__":
    main()
