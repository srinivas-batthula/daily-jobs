"""Tests for SeenJobsStore persistence and deduplication."""

import json
from pathlib import Path

from daily_jobs.models import JobPosting
from daily_jobs.storage import SeenJobsStore


def _make_job(job_id: str, url: str = "https://example.com/jobs/1") -> JobPosting:
    return JobPosting(
        id=job_id,
        source="ats:greenhouse:example",
        title="Backend Engineer",
        company="Example",
        location="Hyderabad",
        url=url,
    )


def test_store_initializes_from_empty_json(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    store = SeenJobsStore(seen_file)
    assert len(store) == 0


def test_filter_unseen_deduplicates_within_batch_and_across_saves(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    job1 = _make_job("job-101", "https://example.com/jobs/101")
    job1_dup = _make_job("job-101", "https://example.com/jobs/101")
    job2 = _make_job("job-102", "https://example.com/jobs/102")

    store = SeenJobsStore(seen_file)
    unseen = store.filter_unseen([job1, job1_dup, job2])
    assert [j.id for j in unseen] == ["job-101", "job-102"]

    store.mark_seen(unseen, scores={job1.id: 85, job2.id: 62})
    store.save()

    saved = json.loads(seen_file.read_text(encoding="utf-8"))
    assert set(saved.keys()) == {job1.id, job2.id}
    assert saved[job1.id]["match_score"] == 85

    reloaded = SeenJobsStore(seen_file)
    assert reloaded.filter_unseen([job1, job2]) == []
