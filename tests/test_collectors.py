"""Smoke tests for collectors/* using mocked responses and zero network calls."""

from __future__ import annotations

import json
from typing import Any

import httpx

from collectors.ats_boards import collect_ats_boards
from collectors.common import USER_AGENTS, get_random_user_agent
from collectors.linkedin import collect_linkedin
from collectors.startup_sites import collect_startup_sites
from collectors.telegram_public import collect_telegram_public

EXPECTED_KEYS = {
    "id",
    "title",
    "company",
    "location",
    "source",
    "url",
    "posted_at",
    "description",
}


class _FakeDataFrame:
    """Minimal pandas-like DataFrame stub for mocking python-jobspy output."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self.empty = len(rows) == 0

    def to_dict(self, orient: str = "records") -> list[dict[str, Any]]:
        assert orient == "records"
        return self._rows


def test_random_user_agent_comes_from_predefined_list() -> None:
    assert get_random_user_agent() in USER_AGENTS


def test_linkedin_collector_isolates_query_errors_and_normalizes() -> None:
    calls: list[dict[str, Any]] = []
    sleeps: list[float] = []

    def fake_scrape_jobs(**kwargs: Any) -> _FakeDataFrame:
        calls.append(kwargs)
        if kwargs["location"] == "Hyderabad":
            raise RuntimeError("transient network timeout")
        return _FakeDataFrame(
            [
                {
                    "id": "li-1",
                    "title": "Backend Engineer",
                    "company": "Acme Corp",
                    "location": "Bengaluru, India",
                    "job_url": "https://www.linkedin.com/jobs/view/1",
                    "date_posted": "2026-12-03",
                    "description": "Python FastAPI role",
                },
                {
                    "id": "li-bad",
                    "title": float("nan"),
                    "job_url": "",
                },
            ]
        )

    cfg = {
        "target_roles": ["Backend Engineer"],
        "locations": ["Hyderabad", "Bengaluru"],
    }

    jobs = collect_linkedin(
        cfg,
        hours_old=24,
        delay_range=(0.0, 0.0),
        max_retries=1,
        backoff_base=0.0,
        sleep_fn=sleeps.append,
        scrape_fn=fake_scrape_jobs,
    )

    assert len(jobs) == 1
    assert set(jobs[0].keys()) == EXPECTED_KEYS
    assert jobs[0]["source"] == "linkedin"
    assert jobs[0]["title"] == "Backend Engineer"
    assert all(c["hours_old"] == 24 and c["site_name"] == ["linkedin"] for c in calls)
    # 2 attempts for Hyderabad (1 initial + 1 retry), 1 attempt for Bengaluru
    assert len(calls) == 3


def test_linkedin_collector_aborts_early_on_429_and_respects_enabled_flag() -> None:
    disabled_calls: list[dict[str, Any]] = []
    assert (
        collect_linkedin(
            {
                "target_roles": ["Backend Engineer"],
                "locations": ["Hyderabad"],
                "linkedin": {"enabled": False, "max_429_errors": 2},
            },
            scrape_fn=lambda **kw: disabled_calls.append(kw),
        )
        == []
    )
    assert disabled_calls == []

    calls: list[tuple[str, str]] = []
    sleeps: list[float] = []

    def fake_429_scrape(**kwargs: Any) -> _FakeDataFrame:
        role = kwargs["search_term"]
        loc = kwargs["location"]
        calls.append((role, loc))
        if role == "Backend Engineer" and loc == "Hyderabad":
            return _FakeDataFrame(
                [
                    {
                        "id": "li-keep",
                        "title": "Backend Engineer",
                        "company": "KeepCo",
                        "location": "Hyderabad",
                        "job_url": "https://www.linkedin.com/jobs/view/keep",
                    }
                ]
            )
        raise RuntimeError("429 Client Error: Too Many Requests")

    cfg = {
        "target_roles": ["Backend Engineer", "AI Engineer"],
        "locations": ["Hyderabad", "Bengaluru", "Chennai"],
        "linkedin": {"enabled": True, "max_queries": 6, "max_429_errors": 2},
    }

    jobs = collect_linkedin(
        cfg,
        delay_range=(0.0, 0.0),
        max_retries=2,
        backoff_base=10.0,
        sleep_fn=sleeps.append,
        scrape_fn=fake_429_scrape,
    )

    # Query 1 succeeds (1 job), Query 2 & 3 hit 429 (max_429_errors=2) and abort remaining 3 queries immediately
    assert len(jobs) == 1
    assert jobs[0]["title"] == "Backend Engineer"
    assert len(calls) == 3
    assert sleeps == []


def test_linkedin_collector_aborts_on_logged_429_from_jobspy() -> None:
    import logging

    logged_calls: list[tuple[str, str]] = []
    jobspy_logger = logging.getLogger("jobspy.linkedin")

    def fake_logged_429(**kwargs: Any) -> _FakeDataFrame:
        logged_calls.append((kwargs["search_term"], kwargs["location"]))
        jobspy_logger.error("response status code 429 (blocked: use a proxy)")
        return _FakeDataFrame([])

    jobs = collect_linkedin(
        {
            "target_roles": ["Backend Engineer", "AI Engineer"],
            "locations": ["Hyderabad", "Bengaluru"],
            "linkedin": {"enabled": True, "max_429_errors": 2},
        },
        delay_range=(0.0, 0.0),
        sleep_fn=lambda _: None,
        scrape_fn=fake_logged_429,
    )

    assert jobs == []
    assert len(logged_calls) == 2


def test_telegram_public_collector_retries_and_extracts_links() -> None:
    attempts: dict[str, int] = {}

    sample_html = """
    <html><body>
      <div class="tgme_widget_message" data-post="techjobs/42">
        <div class="tgme_widget_message_text">
          Hiring Python Backend Engineer (Hyderabad)
          Apply here: <a href="https://careers.example.com/jobs/42">Apply</a>
        </div>
        <a class="tgme_widget_message_date" href="https://t.me/s/techjobs/42">
          <time datetime="2026-12-03T08:00:00+00:00"></time>
        </a>
      </div>
      <div class="tgme_widget_message" data-post="techjobs/43"></div>
    </body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] in USER_AGENTS
        url_str = str(request.url)
        attempts[url_str] = attempts.get(url_str, 0) + 1
        if "broken_chan" in url_str:
            return httpx.Response(404)
        if attempts[url_str] == 1:
            return httpx.Response(503)
        return httpx.Response(200, text=sample_html)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = {"telegram_channels": ["@techjobs", "broken_chan"]}

    jobs = collect_telegram_public(
        cfg,
        max_retries=2,
        backoff_base=0.0,
        delay_range=(0.0, 0.0),
        sleep_fn=lambda _: None,
        client=client,
    )

    assert len(jobs) == 1
    assert set(jobs[0].keys()) == EXPECTED_KEYS
    assert jobs[0]["source"] == "telegram:techjobs"
    assert jobs[0]["url"] == "https://careers.example.com/jobs/42"
    assert jobs[0]["posted_at"] == "2026-12-03T08:00:00+00:00"
    assert "Apply" in jobs[0]["description"]


def test_ats_boards_collector_filters_locations_across_providers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] in USER_AGENTS
        url_str = str(request.url)
        if "boards/gh/jobs" in url_str:
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 1,
                            "title": "Software Engineer",
                            "location": {"name": "Hyderabad, India"},
                            "absolute_url": "https://boards.greenhouse.io/gh/jobs/1",
                            "updated_at": "2026-12-03T05:00:00Z",
                            "content": "<p>Build APIs</p>",
                        },
                        {
                            "id": 2,
                            "title": "US Only Role",
                            "location": {"name": "San Francisco, CA"},
                            "absolute_url": "https://boards.greenhouse.io/gh/jobs/2",
                        },
                    ]
                },
            )
        if "lever.co" in url_str:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "lev-1",
                        "text": "Full Stack Engineer",
                        "categories": {"location": "Bengaluru"},
                        "hostedUrl": "https://jobs.lever.co/lev/lev-1",
                        "descriptionPlain": "MERN + Python",
                        "createdAt": 1733200000000,
                    }
                ],
            )
        if "ashbyhq.com" in url_str:
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": "ash-1",
                            "title": "AI Engineer",
                            "location": "Anywhere",
                            "isRemote": True,
                            "jobUrl": "https://jobs.ashbyhq.com/ash/ash-1",
                            "descriptionPlain": "RAG + LLMs",
                            "publishedAt": "2026-12-03T06:00:00Z",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = {
        "ats_boards": [
            {"type": "greenhouse", "company_name": "GH Co", "slug": "gh"},
            {"type": "lever", "company_name": "Lever Co", "slug": "lev"},
            {"type": "ashby", "company_name": "Ashby Co", "slug": "ash"},
            {"type": "greenhouse", "company_name": "Missing Co", "slug": "missing"},
        ]
    }

    jobs = collect_ats_boards(
        cfg,
        max_retries=1,
        backoff_base=0.0,
        sleep_fn=lambda _: None,
        client=client,
    )

    assert len(jobs) == 3
    for job in jobs:
        assert set(job.keys()) == EXPECTED_KEYS
    by_title = {j["title"]: j for j in jobs}
    assert set(by_title.keys()) == {
        "Software Engineer",
        "Full Stack Engineer",
        "AI Engineer",
    }
    assert by_title["Software Engineer"]["description"] == "Build APIs"
    assert by_title["AI Engineer"]["location"] == "Anywhere (Remote)"


def test_startup_sites_returns_empty_without_token_and_normalizes_with_token(
    monkeypatch: Any,
) -> None:
    monkeypatch.delenv("APIFY_TOKEN", raising=False)
    cfg = {
        "target_roles": ["AI Engineer"],
        "locations": ["Remote"],
        "startup_sites": {"enabled": True},
    }

    assert collect_startup_sites(cfg, apify_token="") == []
    assert (
        collect_startup_sites(
            {
                "target_roles": ["AI Engineer"],
                "locations": ["Remote"],
                "startup_sites": {"enabled": False},
            },
            apify_token="apify-test-token",
        )
        == []
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] in USER_AGENTS
        assert request.headers["Authorization"] == "Bearer apify-test-token"
        assert "token" not in request.url.params
        body = json.loads(request.content.decode("utf-8"))
        assert body["roles"] == ["AI Engineer"]

        if "wellfound" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "wf-1",
                        "title": "Founding AI Engineer",
                        "company_name": "SeedAI",
                        "location": "Remote",
                        "url": "https://wellfound.com/jobs/wf-1",
                        "posted_at": "2026-12-03",
                        "description": "<p>FastAPI and RAG</p>",
                    }
                ],
            )
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    jobs = collect_startup_sites(
        cfg,
        apify_token="apify-test-token",
        max_retries=1,
        backoff_base=0.0,
        sleep_fn=lambda _: None,
        client=client,
    )

    assert len(jobs) == 1
    assert set(jobs[0].keys()) == EXPECTED_KEYS
    assert jobs[0]["source"] == "startup:wellfound"
    assert jobs[0]["description"] == "FastAPI and RAG"


def test_select_recent_jobs_prefers_24h_and_falls_back_when_under_10() -> None:
    from datetime import datetime, timedelta, timezone

    from collectors.common import normalize_job, select_recent_jobs

    now = datetime(2026, 12, 3, 14, 0, tzinfo=timezone.utc)

    def mk(idx: int, hours_ago: int) -> dict[str, Any]:
        ts = (now - timedelta(hours=hours_ago)).isoformat()
        return normalize_job(
            source="ats:greenhouse:test",
            external_id=f"id-{idx}",
            title=f"Role {idx}",
            company="TestCo",
            location="Hyderabad",
            url=f"https://example.com/{idx}",
            posted_at=ts,
        )

    # Case 1: >= 10 recent (<=24h) jobs -> exclude >24h jobs
    ten_recent = [mk(i, hours_ago=i) for i in range(10)]
    two_old = [mk(100, hours_ago=36), mk(101, hours_ago=72)]
    selected_enough = select_recent_jobs(ten_recent + two_old, now=now)
    assert len(selected_enough) == 10
    assert all(j["title"] not in {"Role 100", "Role 101"} for j in selected_enough)

    # Case 2: < 10 recent (<=24h) jobs -> include >24h jobs sorted newest-first
    two_recent = [mk(1, hours_ago=2), mk(2, hours_ago=10)]
    selected_fallback = select_recent_jobs(two_recent + two_old, now=now)
    assert [j["title"] for j in selected_fallback] == ["Role 1", "Role 2", "Role 100", "Role 101"]


def test_common_timestamp_and_retry_after_edge_cases() -> None:
    from collectors.common import epoch_ms_to_iso, parse_posted_at, request_with_retries

    assert epoch_ms_to_iso(float("nan")) == ""
    assert epoch_ms_to_iso(1e20) == ""
    assert parse_posted_at("99999999999999999999") is None

    slept: list[float] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "86400"})
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    resp = request_with_retries(client, "GET", "https://example.com/api", max_retries=1, sleep_fn=slept.append)
    assert resp.status_code == 200
    assert slept == [60.0]
