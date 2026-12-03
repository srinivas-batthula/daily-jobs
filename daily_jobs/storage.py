"""Persistent deduplication store backed by seen_jobs.json."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from collectors.common import JobDict
from daily_jobs.models import JobPosting


class SeenJobsStore:
    """Manages reading, filtering, and atomically persisting seen job IDs."""

    def __init__(self, path: str | Path = "seen_jobs.json") -> None:
        self.path = Path(path)
        self._records: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        content = self.path.read_text(encoding="utf-8").strip()
        if not content:
            return {}
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {self.path}, got {type(data).__name__}")
        return data

    def __len__(self) -> int:
        return len(self._records)

    def has_seen(self, job: JobDict | JobPosting) -> bool:
        """Return True if the job has already been recorded."""
        posting = JobPosting.from_dict(job)
        return posting.id in self._records

    def filter_unseen(self, jobs: Sequence[JobDict | JobPosting]) -> list[JobPosting]:
        """Return only unseen jobs as JobPosting instances, preserving order."""
        unseen: list[JobPosting] = []
        batch_ids: set[str] = set()
        for raw_job in jobs:
            posting = JobPosting.from_dict(raw_job)
            if posting.id in self._records or posting.id in batch_ids:
                continue
            batch_ids.add(posting.id)
            unseen.append(posting)
        return unseen

    def mark_seen(
        self,
        jobs: Sequence[JobDict | JobPosting],
        scores: dict[str, int] | None = None,
    ) -> None:
        """Record a list of jobs as seen along with optional match scores."""
        now_iso = datetime.now(timezone.utc).isoformat()
        scores = scores or {}
        for raw_job in jobs:
            posting = JobPosting.from_dict(raw_job)
            self._records[posting.id] = {
                "title": posting.title,
                "company": posting.company,
                "source": posting.source,
                "url": posting.url,
                "seen_at": now_iso,
                "match_score": scores.get(posting.id),
            }

    def save(self) -> None:
        """Atomically persist seen jobs to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(self._records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.path)
