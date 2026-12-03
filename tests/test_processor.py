"""Tests for two-stage job processor (deterministic pre-filter + Gemini structured judge)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from collectors.common import JobDict
from daily_jobs.processor import BatchEvaluationResponse, JobEvaluation, JobProcessor, detect_spam_reason


def _job(
    job_id: str,
    title: str = "Backend Engineer",
    url: str = "https://boards.greenhouse.io/acme/jobs/1",
    description: str = "Python FastAPI Docker AWS role for 2027 grads.",
) -> JobDict:
    return {
        "id": job_id,
        "title": title,
        "company": "Acme",
        "location": "Hyderabad",
        "source": "ats:greenhouse:acme",
        "url": url,
        "posted_at": "2026-12-03",
        "description": description,
    }


class _FakeModels:
    def __init__(self, payload: BatchEvaluationResponse) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        assert config.response_schema is BatchEvaluationResponse
        assert config.response_mime_type == "application/json"
        return SimpleNamespace(text=self.payload.model_dump_json())


class _FakeClient:
    def __init__(self, payload: BatchEvaluationResponse) -> None:
        self.models = _FakeModels(payload)


def test_detect_spam_reason_catches_scams_and_bait_without_direct_link() -> None:
    assert detect_spam_reason(_job("1", description="Pay after placement program!")) is not None
    assert detect_spam_reason(_job("2", description="Small registration fee of Rs 500")) is not None
    assert detect_spam_reason(_job("3", description="45 days training + internship")) is not None
    assert (
        detect_spam_reason(
            _job(
                "4",
                url="https://t.me/s/jobs/99",
                description="Hiring devs! Comment interested below.",
            )
        )
        is not None
    )
    # Engagement bait WITH a direct external apply URL should pass Stage 1
    assert (
        detect_spam_reason(
            _job(
                "5",
                url="https://careers.acme.com/apply/5",
                description="Comment interested or apply directly!",
            )
        )
        is None
    )


def test_processor_two_stage_filters_and_updates_seen_jobs(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text(json.dumps({"already-seen": {"title": "Old"}}), encoding="utf-8")

    cfg = {
        "target_roles": ["Backend Engineer", "AI Engineer"],
        "locations": ["Hyderabad", "Remote"],
        "scoring": {"min_match_score": 70, "gemini_model": "gemini-2.5-flash"},
    }

    fake_response = BatchEvaluationResponse(
        evaluations=[
            JobEvaluation(
                job_id="good-fit",
                is_legitimate=True,
                scam_reason="",
                match_score=88,
                direct_apply_url="https://boards.greenhouse.io/acme/jobs/good",
                one_line_summary="Strong entry-level FastAPI + RAG match.",
            ),
            JobEvaluation(
                job_id="scam-by-llm",
                is_legitimate=False,
                scam_reason="Unpaid commission-only trap",
                match_score=85,
                direct_apply_url="https://shady.example.com",
                one_line_summary="Commission-only role disguised as backend.",
            ),
            JobEvaluation(
                job_id="low-score",
                is_legitimate=True,
                scam_reason="",
                match_score=55,
                direct_apply_url="https://boards.greenhouse.io/acme/jobs/senior",
                one_line_summary="Requires 6+ years of Java experience.",
            ),
        ]
    )

    fake_client = _FakeClient(fake_response)
    processor = JobProcessor(config=cfg, seen_path=seen_file, client=fake_client, sleep_fn=lambda _: None)

    jobs = [
        _job("already-seen"),
        _job("spam-1", description="Pay after placement guarantee!"),
        _job("good-fit", url="https://boards.greenhouse.io/acme/jobs/good"),
        _job("scam-by-llm", url="https://shady.example.com"),
        _job("low-score", title="Staff Java Engineer", url="https://boards.greenhouse.io/acme/jobs/senior"),
    ]

    accepted = processor.process(jobs, save_seen=True)

    assert len(accepted) == 1
    assert accepted[0]["job_id"] == "good-fit"
    assert accepted[0]["match_score"] == 88
    assert accepted[0]["is_legitimate"] is True
    assert len(fake_client.models.calls) == 1
    # Verify Stage 1 excluded already-seen and spam-1 before calling Gemini
    prompt_sent = fake_client.models.calls[0]["contents"]
    assert "already-seen" not in prompt_sent
    assert "spam-1" not in prompt_sent

    saved_seen = json.loads(seen_file.read_text(encoding="utf-8"))
    assert {"already-seen", "spam-1", "good-fit", "scam-by-llm", "low-score"}.issubset(saved_seen.keys())
    assert saved_seen["good-fit"]["match_score"] == 88
    assert saved_seen["spam-1"]["match_score"] == 0
