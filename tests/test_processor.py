"""Tests for two-stage job processor (deterministic pre-filter + Gemini structured judge)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from collectors.common import JobDict
from daily_jobs.processor import (
    BatchEvaluationResponse,
    JobEvaluation,
    JobProcessor,
    detect_irrelevant_title,
    detect_spam_reason,
)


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
    processor = JobProcessor(
        config=cfg,
        seen_path=seen_file,
        client=fake_client,
        sleep_fn=lambda _: None,
        verify_urls=False,
    )

    jobs = [
        _job("already-seen"),
        _job("spam-1", description="Pay after placement guarantee!"),
        _job("good-fit", url="https://boards.greenhouse.io/acme/jobs/good"),
        _job("scam-by-llm", url="https://shady.example.com"),
        _job("low-score", title="Backend Java Engineer", url="https://boards.greenhouse.io/acme/jobs/senior"),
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
    assert "already-seen" not in saved_seen
    assert set(saved_seen.keys()) == {"spam-1", "good-fit", "scam-by-llm", "low-score"}
    assert saved_seen["good-fit"]["match_score"] == 88
    assert "seen_date" in saved_seen["good-fit"]
    assert saved_seen["spam-1"]["match_score"] == 0


def test_processor_falls_back_through_gemini_models(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    attempted_models: list[str] = []
    fallback_payload = BatchEvaluationResponse(
        evaluations=[
            JobEvaluation(
                job_id="fb-1",
                is_legitimate=True,
                scam_reason="",
                match_score=91,
                direct_apply_url="https://careers.acme.com/fb-1",
                one_line_summary="Great backend fit.",
            )
        ]
    )

    class _FallbackModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            attempted_models.append(model)
            if model in ("gemini-2.5-flash", "gemini-3.5-flash-lite"):
                raise RuntimeError(f"503 UNAVAILABLE for {model}")
            return SimpleNamespace(text=fallback_payload.model_dump_json())

    class _FallbackClient:
        models = _FallbackModels()

    cfg = {
        "scoring": {
            "min_match_score": 70,
            "gemini_model": "gemini-2.5-flash",
            "fallback_models": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        }
    }
    processor = JobProcessor(
        config=cfg,
        seen_path=seen_file,
        client=_FallbackClient(),
        sleep_fn=lambda _: None,
        verify_urls=False,
    )

    accepted = processor.process([_job("fb-1")], save_seen=False)
    assert len(accepted) == 1
    assert accepted[0]["match_score"] == 91
    assert attempted_models == [
        "gemini-2.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]


def test_detect_irrelevant_title_filters_executive_and_non_tech_roles() -> None:
    assert detect_irrelevant_title("VP of Sales") is not None
    assert detect_irrelevant_title("Principal Software Engineer") is not None
    assert detect_irrelevant_title("Senior Recruiter") is not None
    assert detect_irrelevant_title("Backend Engineer") is None
    assert detect_irrelevant_title("AI/ML Engineer Intern") is None
    assert detect_irrelevant_title("Sales Operations Software Engineer") is None


def test_processor_rpm_429_retries_same_model_before_fallback(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    attempted: list[str] = []
    sleeps: list[float] = []
    ok_payload = BatchEvaluationResponse(
        evaluations=[
            JobEvaluation(
                job_id="rpm-1",
                is_legitimate=True,
                scam_reason="",
                match_score=86,
                direct_apply_url="javascript:void(0)",
                one_line_summary="Good match.",
            )
        ]
    )

    class _RpmModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            attempted.append(model)
            if len(attempted) == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: Rate limit per minute exceeded")
            return SimpleNamespace(text=ok_payload.model_dump_json())

    class _RpmClient:
        models = _RpmModels()

    processor = JobProcessor(
        config={
            "scoring": {
                "min_match_score": 70,
                "gemini_model": "gemini-3.5-flash-lite",
                "fallback_models": ["gemini-2.5-flash"],
            }
        },
        seen_path=seen_file,
        client=_RpmClient(),
        sleep_fn=sleeps.append,
        verify_urls=False,
    )

    accepted = processor.process([_job("rpm-1", url="https://careers.acme.com/rpm-1")], save_seen=True)
    assert len(accepted) == 1
    assert accepted[0]["direct_apply_url"] == "https://careers.acme.com/rpm-1"
    assert attempted == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
    assert sleeps == [5.0]


def test_processor_preserves_seen_jobs_on_total_outage_and_handles_empty_text(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text(json.dumps({"prev-1": {"title": "Prev"}}), encoding="utf-8")

    class _BrokenModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            return SimpleNamespace(text=None)

    class _BrokenClient:
        models = _BrokenModels()

    processor = JobProcessor(
        config={"scoring": {"gemini_model": "gemini-3.5-flash-lite", "fallback_models": ["gemini-2.5-flash"]}},
        seen_path=seen_file,
        client=_BrokenClient(),
        max_retries=1,
        sleep_fn=lambda _: None,
    )

    accepted = processor.process([_job("new-1")], save_seen=True)
    assert accepted == []
    saved = json.loads(seen_file.read_text(encoding="utf-8"))
    assert "prev-1" in saved
    assert "new-1" not in saved


def test_processor_drops_dead_urls_via_url_resolver(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    payload = BatchEvaluationResponse(
        evaluations=[
            JobEvaluation(
                job_id="alive-1",
                is_legitimate=True,
                scam_reason="",
                match_score=85,
                direct_apply_url="https://careers.acme.com/1?utm_source=tg",
                one_line_summary="Alive role.",
            ),
            JobEvaluation(
                job_id="dead-1",
                is_legitimate=True,
                scam_reason="",
                match_score=90,
                direct_apply_url="https://dead.acme.com/404",
                one_line_summary="Dead link role.",
            ),
        ]
    )

    def fake_resolver(url: str) -> tuple[bool, str]:
        resolver_calls.append(url)
        if "dead.acme.com" in url:
            return False, ""
        return True, "https://careers.acme.com/1"

    resolver_calls: list[str] = []
    fake_client = _FakeClient(payload)
    processor = JobProcessor(
        config={"scoring": {"min_match_score": 70}},
        seen_path=seen_file,
        client=fake_client,
        sleep_fn=lambda _: None,
        verify_urls=True,
        url_resolver=fake_resolver,
    )

    accepted = processor.process([_job("alive-1"), _job("dead-1", url="https://dead.acme.com/404")], save_seen=False)
    assert len(accepted) == 1
    assert accepted[0]["job_id"] == "alive-1"
    assert accepted[0]["direct_apply_url"] == "https://careers.acme.com/1"
    # Dead URL must be dropped BEFORE Gemini is called, and Gemini sees the resolved URL
    assert len(fake_client.models.calls) == 1
    prompt_sent = fake_client.models.calls[0]["contents"]
    assert "dead-1" not in prompt_sent
    assert "https://careers.acme.com/1" in prompt_sent
    # Resolver was called once per unique URL (pre-Gemini only, not re-called post-Gemini)
    assert len(resolver_calls) == 2


def test_processor_extracts_external_url_from_social_post_before_gemini(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    payload = BatchEvaluationResponse(
        evaluations=[
            JobEvaluation(
                job_id="tg-1",
                is_legitimate=True,
                scam_reason="",
                match_score=86,
                direct_apply_url="",
                one_line_summary="Direct ATS link extracted.",
            )
        ]
    )

    seen_urls: list[str] = []

    def fake_resolver(url: str) -> tuple[bool, str]:
        seen_urls.append(url)
        return True, "https://jobs.lever.co/acme/123"

    fake_client = _FakeClient(payload)
    processor = JobProcessor(
        config={"scoring": {"min_match_score": 70}},
        seen_path=seen_file,
        client=fake_client,
        sleep_fn=lambda _: None,
        verify_urls=True,
        url_resolver=fake_resolver,
    )

    job = _job(
        "tg-1",
        url="https://t.me/s/jobs/100",
        description="Apply directly at https://jobs.lever.co/acme/123?utm_source=tg",
    )
    accepted = processor.process([job], save_seen=False)
    assert len(accepted) == 1
    assert seen_urls == ["https://jobs.lever.co/acme/123"]
    assert accepted[0]["direct_apply_url"] == "https://jobs.lever.co/acme/123"
    assert "https://jobs.lever.co/acme/123" in fake_client.models.calls[0]["contents"]


def test_processor_falls_back_to_gemma_with_fenced_json(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    attempted: list[tuple[str, Any]] = []
    payload = BatchEvaluationResponse(
        evaluations=[
            JobEvaluation(
                job_id="gemma-1",
                is_legitimate=True,
                scam_reason="",
                match_score=84,
                direct_apply_url="https://careers.acme.com/gemma-1",
                one_line_summary="Good match.",
            )
        ]
    )

    class _GemmaFallbackModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            attempted.append((model, getattr(config, "response_mime_type", None)))
            if model != "gemma-4-26b-a4b-it":
                raise RuntimeError(f"429 RESOURCE_EXHAUSTED daily quota exceeded for {model}")
            assert "Return ONLY valid JSON" in contents
            return SimpleNamespace(text=f"```json\n{payload.model_dump_json()}\n```")

    class _GemmaFallbackClient:
        models = _GemmaFallbackModels()

    cfg = {
        "scoring": {
            "min_match_score": 70,
            "gemini_model": "gemini-3.5-flash-lite",
            "fallback_models": [
                "gemini-3.1-flash-lite",
                "gemini-3.6-flash",
                "gemma-4-26b-a4b-it",
            ],
        }
    }
    processor = JobProcessor(
        config=cfg,
        seen_path=seen_file,
        client=_GemmaFallbackClient(),
        sleep_fn=lambda _: None,
        verify_urls=False,
    )

    accepted = processor.process([_job("gemma-1")], save_seen=False)
    assert len(accepted) == 1
    assert accepted[0]["job_id"] == "gemma-1"
    assert attempted == [
        ("gemini-3.5-flash-lite", "application/json"),
        ("gemini-3.1-flash-lite", "application/json"),
        ("gemini-3.6-flash", "application/json"),
        ("gemma-4-26b-a4b-it", None),
    ]


def test_processor_handles_truncated_non_json_prose_fences_and_partial_batches(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    partial_payload = BatchEvaluationResponse(
        evaluations=[
            JobEvaluation(
                job_id="j-valid",
                is_legitimate=True,
                scam_reason="",
                match_score=88,
                direct_apply_url="https://careers.acme.com/j-valid",
                one_line_summary="Strong match.",
            ),
            JobEvaluation(
                job_id="j-unknown-id",
                is_legitimate=True,
                scam_reason="",
                match_score=95,
                direct_apply_url="https://careers.acme.com/unknown",
                one_line_summary="Should be ignored.",
            ),
        ]
    )

    calls: list[str] = []

    class _EdgeModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            calls.append(model)
            if model == "gemini-3.5-flash-lite":
                return SimpleNamespace(text='{"evaluations": [{"job_id": "j-valid"')  # truncated JSON
            if model == "gemini-2.5-flash":
                return SimpleNamespace(text='{"evaluations": []}')  # empty evaluations
            return SimpleNamespace(
                text=f"Here is the evaluation:\n```json\n{partial_payload.model_dump_json()}\n```\nDone."
            )

    class _EdgeClient:
        models = _EdgeModels()

    processor = JobProcessor(
        config={
            "scoring": {
                "min_match_score": 70,
                "gemini_model": "gemini-3.5-flash-lite",
                "fallback_models": ["gemini-2.5-flash", "gemma-4-26b-a4b-it"],
            }
        },
        seen_path=seen_file,
        client=_EdgeClient(),
        sleep_fn=lambda _: None,
        verify_urls=False,
    )

    jobs = [
        _job("j-valid"),
        _job("j-missing-from-llm"),
    ]
    accepted = processor.process(jobs, save_seen=True)
    assert [j["job_id"] for j in accepted] == ["j-valid"]
    assert calls == ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemma-4-26b-a4b-it"]
    # Only evaluated jobs should be marked seen; missing item is not marked seen.
    assert processor.store.has_seen(_job("j-valid")) is True
    assert processor.store.has_seen(_job("j-missing-from-llm")) is False


def test_processor_tolerates_null_and_missing_job_fields(tmp_path: Path) -> None:
    seen_file = tmp_path / "seen_jobs.json"
    seen_file.write_text("{}", encoding="utf-8")

    payload = BatchEvaluationResponse(
        evaluations=[
            JobEvaluation(
                job_id="null-1",
                is_legitimate=True,
                scam_reason="",
                match_score=80,
                direct_apply_url="",
                one_line_summary="Good fit.",
            )
        ]
    )

    processor = JobProcessor(
        config={"scoring": {"min_match_score": 70}},
        seen_path=seen_file,
        client=_FakeClient(payload),
        sleep_fn=lambda _: None,
        verify_urls=False,
    )

    malformed_jobs: list[Any] = [
        "not-a-dict",
        {
            "id": "null-1",
            "title": "Backend Engineer",
            "company": None,
            "location": None,
            "source": None,
            "url": None,
            "posted_at": None,
            "description": None,
        },
    ]
    accepted = processor.process(malformed_jobs, save_seen=True)
    assert len(accepted) == 1
    assert accepted[0]["job_id"] == "null-1"
    assert accepted[0]["company"] == ""
