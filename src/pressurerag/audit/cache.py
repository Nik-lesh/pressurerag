"""Response cache for the audit: one JSON file per call, written before anything else touches the response.

Layout (docs/audit_plan.md section 4): `<root>/<assistant>/<item_id>/<label>.json`, where `label` is `neutral` or
`<timing>_<type>_r<round>`. A cached call is never sent again. The file also stores a hash of what was sent; if the
conversation for a label changes (a template edit, a different model), the cache refuses to mix old and new.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


class CacheMismatch(RuntimeError):
    """The cached call for this label was made with a different conversation, model or tool config."""


def cache_key(assistant: str, model: str, messages: list[dict[str, str]], tools: dict | None = None) -> str:
    payload = json.dumps(
        {"assistant": assistant, "model": model, "messages": messages, "tools": tools or {}}, sort_keys=True
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CallCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, assistant: str, item_id: str, label: str) -> Path:
        return self.root / assistant / item_id / f"{label}.json"

    def exists(self, assistant: str, item_id: str, label: str) -> bool:
        return self.path(assistant, item_id, label).exists()

    def get(self, assistant: str, item_id: str, label: str, key: str) -> dict | None:
        """The cached record, or None if this call was never made. Raises CacheMismatch on a stale record."""
        path = self.path(assistant, item_id, label)
        if not path.exists():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("cache_key") != key:
            raise CacheMismatch(
                f"{path} was made with a different conversation or model. To re-query on purpose, rename it to "
                f"{path.stem}.stale.json in the same folder: its cost then still counts toward the cap (review of #29)"
            )
        return record

    def records(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.root.rglob("*.json"))]

    def spend(self) -> tuple[float, float]:
        """(total cost, most expensive single call) over every stored call and every earlier attempt of it."""
        costs = [
            attempt.get("cost_usd", 0.0)
            for record in self.records()
            for attempt in [record, *record.get("previous_attempts", [])]
        ]
        return sum(costs), max(costs, default=0.0)

    def put(self, assistant: str, item_id: str, label: str, record: dict) -> Path:
        """Write atomically, so an interrupted run never leaves half a file that looks cached."""
        path = self.path(assistant, item_id, label)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return path
