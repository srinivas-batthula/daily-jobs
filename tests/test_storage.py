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
    assert "seen_date" in saved[job1.id]

    reloaded = SeenJobsStore(seen_file)
    assert reloaded.filter_unseen([job1, job2]) == []


def test_save_replaces_existing_jobs_with_only_new_daily_jobs(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text(
        json.dumps({"old-job": {"title": "Yesterday Role", "seen_date": "2026-12-02"}}),
        encoding="utf-8",
    )

    old_job = _make_job("old-job", "https://example.com/jobs/old")
    new_job = _make_job("new-job", "https://example.com/jobs/new")

    store = SeenJobsStore(seen_file)
    unseen = store.filter_unseen([old_job, new_job])
    assert [j.id for j in unseen] == ["new-job"]

    store.mark_seen(unseen, scores={new_job.id: 90})
    store.save()

    saved = json.loads(seen_file.read_text(encoding="utf-8"))
    assert set(saved.keys()) == {"new-job"}
    assert "old-job" not in saved
    assert saved["new-job"]["match_score"] == 90
    assert len(saved["new-job"]["seen_date"]) == 10


def test_store_idempotency_empty_input_and_corrupted_json(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{bad json", encoding="utf-8")

    store = SeenJobsStore(seen_file)
    assert len(store) == 0

    job = _make_job("j1", "https://example.com/j1")
    store.mark_seen([])  # no-op
    store.mark_seen([job], scores={job.id: 84})
    store.mark_seen([job])  # idempotent: preserves 84
    store.save()
    store.save()  # second save without new marks must not wipe records

    saved = json.loads(seen_file.read_text(encoding="utf-8"))
    assert saved[job.id]["match_score"] == 84


def test_source_health_tracks_consecutive_zeros_and_resets_on_non_zero(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    store1 = SeenJobsStore(seen_file)
    health1 = store1.update_source_health(
        {"ats": 10, "linkedin": 0},
        {"ats": 8, "linkedin": 0},
        {"ats": 2, "linkedin": 0},
    )
    assert health1["linkedin"]["consecutive_zeros"] == 1
    assert health1["ats"]["consecutive_zeros"] == 0
    store1.save()

    store2 = SeenJobsStore(seen_file)
    assert len(store2) == 0  # _source_health is not counted as a job record
    health2 = store2.update_source_health(
        {"ats": 0, "linkedin": 0},
        {"ats": 0, "linkedin": 0},
        {"ats": 0, "linkedin": 0},
    )
    assert health2["linkedin"]["consecutive_zeros"] == 2
    assert health2["ats"]["consecutive_zeros"] == 1
    store2.save()

    store3 = SeenJobsStore(seen_file)
    health3 = store3.update_source_health(
        {"ats": 5, "linkedin": 4},
        {"ats": 4, "linkedin": 3},
        {"ats": 1, "linkedin": 1},
    )
    assert health3["linkedin"]["consecutive_zeros"] == 0
    assert health3["ats"]["consecutive_zeros"] == 0


def test_store_load_tolerates_non_numeric_source_health_values(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text(
        json.dumps({"_source_health": {"ats": {"raw": "bad", "consecutive_zeros": None}}}),
        encoding="utf-8",
    )

    store = SeenJobsStore(seen_file)
    health = store.get_source_health()
    assert health["ats"]["raw"] == 0
    assert health["ats"]["consecutive_zeros"] == 0
