"""Runtime OpenRouter token/cost telemetry. Stores metadata only — never prompts, completions, keys or PHI."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from src.core.constants import RUNTIME_TELEMETRY_LOG
from src.core.schemas import LLMUsage


class TelemetryRecorder:
    def __init__(self, path: Path | str = RUNTIME_TELEMETRY_LOG):
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, usage: LLMUsage, *, route: str | None = None) -> None:
        entry = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "model": usage.model, "kind": usage.kind,
            "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens, "cost_usd": usage.cost_usd,
            "latency_ms": round(usage.latency_ms, 1), "route": route,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows: list[dict] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # tolerate a truncated final line
        return rows

    def summarize(self) -> dict:
        rows = self.read_all()
        by_model: dict[str, dict] = {}
        for r in rows:
            m = by_model.setdefault(r["model"], {"calls": 0, "total_tokens": 0, "cost_usd": 0.0})
            m["calls"] += 1
            m["total_tokens"] += r.get("total_tokens") or 0
            m["cost_usd"] += r.get("cost_usd") or 0.0
        return {
            "calls": len(rows),
            "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in rows),
            "completion_tokens": sum(r.get("completion_tokens") or 0 for r in rows),
            "total_tokens": sum(r.get("total_tokens") or 0 for r in rows),
            "cost_usd": sum(r.get("cost_usd") or 0.0 for r in rows),
            "by_model": by_model,
        }
