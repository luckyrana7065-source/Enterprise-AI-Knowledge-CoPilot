import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

LOG_PATH = Path("data/feedback.csv")


def log_feedback(question: str, answer: str, rating: str, latency_ms: float) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["timestamp", "question", "answer", "rating", "latency_ms"],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "question": question,
                "answer": answer.replace("\n", " ")[:1500],
                "rating": rating,
                "latency_ms": round(latency_ms, 1),
            }
        )


def summarize_feedback() -> Dict[str, Any]:
    if not LOG_PATH.exists():
        return {"count": 0, "positive_rate": None, "avg_latency_ms": None}
    rows = list(csv.DictReader(LOG_PATH.open(encoding="utf-8")))
    if not rows:
        return {"count": 0, "positive_rate": None, "avg_latency_ms": None}
    positive = sum(1 for row in rows if row["rating"] == "up")
    latency = [float(row["latency_ms"]) for row in rows if row.get("latency_ms")]
    return {
        "count": len(rows),
        "positive_rate": round(positive / len(rows), 3),
        "avg_latency_ms": round(sum(latency) / len(latency), 1) if latency else None,
    }
