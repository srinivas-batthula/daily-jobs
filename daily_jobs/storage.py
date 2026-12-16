"""Persistent daily deduplication and source-health store backed by seen_jobs.json."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any

from collectors.common import JobDict, clean_text
from daily_jobs.models import JobPosting

logger = logging.getLogger(__name__)

SOURCE_HEALTH_KEY = "_source_health"


class SeenJobsStore:
    """Compares against previous seen_jobs.json and replaces it with only the current run's new jobs."""

    def __init__(self, path: str | Path = "seen_jobs.json") -> None:
        self.path = Path(path)
        self._source_health: dict[str, dict[str, int]] = {}
        self._records: dict[str, dict[str, Any]] = self._load()
        self._daily_records: dict[str, dict[str, Any]] = {}
        self._dirty: bool = False

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        content = self.path.read_text(encoding="utf-8").strip()
        if not content:
            return {}
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.warning("Corrupted JSON in %s (%s); starting with empty seen store.", self.path, exc)
            return {}
        if not isinstance(data, dict):
            logger.warning("Expected JSON object in %s, got %s; starting empty.", self.path, type(data).__name__)
            return {}

        raw_health = data.pop(SOURCE_HEALTH_KEY, None)
        if isinstance(raw_health, dict):
            parsed_health: dict[str, dict[str, int]] = {}
            for k, v in raw_health.items():
                if not isinstance(v, dict):
                    continue
                metrics: dict[str, int] = {}
                for sk, sv in v.items():
                    try:
                        metrics[str(sk)] = int(sv)
                    except (TypeError, ValueError):
                        metrics[str(sk)] = 0
                parsed_health[str(k)] = metrics
            self._source_health = parsed_health
        return data

    def __len__(self) -> int:
        return len(self._records)

    def get_source_health(self) -> dict[str, dict[str, int]]:
        """Return persisted per-source health metrics."""
        return {k: dict(v) for k, v in self._source_health.items()}

    def update_source_health(
        self,
        raw_counts: dict[str, int],
        stage1_counts: dict[str, int],
        passing_counts: dict[str, int],
    ) -> dict[str, dict[str, int]]:
        """Update per-source counts and consecutive_zeros watchdog state."""
        updated: dict[str, dict[str, int]] = {}
        for source, raw in raw_counts.items():
            prev_zeros = int(self._source_health.get(source, {}).get("consecutive_zeros", 0))
            consecutive_zeros = (prev_zeros + 1) if raw == 0 else 0
            updated[source] = {
                "raw": int(raw),
                "stage1_accepted": int(stage1_counts.get(source, 0)),
                "passing": int(passing_counts.get(source, 0)),
                "consecutive_zeros": consecutive_zeros,
            }
        self._source_health = updated
        self._dirty = True
        return self.get_source_health()

    def has_seen(self, job: JobDict | JobPosting) -> bool:
        """Return True if the job was present in the loaded seen_jobs.json."""
        if isinstance(job, JobPosting):
            return job.id in self._records
        if isinstance(job, dict):
            jid = clean_text(job.get("id"))
            if jid:
                return jid in self._records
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
        """Stage the current run's new jobs (with seen_date) idempotently."""
        if not jobs:
            return

        now_utc = datetime.now(timezone.utc)
        now_iso = now_utc.isoformat()
        seen_date = now_utc.date().isoformat()
        scores = scores or {}

        for raw_job in jobs:
            posting = JobPosting.from_dict(raw_job)
            incoming_score = scores.get(posting.id)
            existing = self._daily_records.get(posting.id)

            if existing is not None:
                resolved_score = incoming_score if incoming_score is not None else existing.get("match_score")
            else:
                resolved_score = incoming_score

            self._daily_records[posting.id] = {
                "title": posting.title,
                "company": posting.company,
                "source": posting.source,
                "url": posting.url,
                "seen_date": seen_date,
                "seen_at": now_iso,
                "match_score": resolved_score,
            }
            self._dirty = True

    def save(self, *, force: bool = False) -> None:
        """Replace seen_jobs.json atomically with only the current run's staged jobs."""
        if not self._dirty and not force:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._daily_records or force:
            self._records = dict(self._daily_records)
            self._daily_records.clear()
        self._dirty = False

        payload: dict[str, Any] = dict(self._records)
        if self._source_health:
            payload[SOURCE_HEALTH_KEY] = self._source_health

        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.path)
