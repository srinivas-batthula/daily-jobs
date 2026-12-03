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
            raise RuntimeError("transient rate limit")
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
        if "greenhouse.io" in url_str:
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
    assert [j["title"] for j in jobs] == [
        "Software Engineer",
        "Full Stack Engineer",
        "AI Engineer",
    ]
    assert jobs[0]["description"] == "Build APIs"
    assert jobs[2]["location"] == "Anywhere (Remote)"


def test_startup_sites_returns_empty_without_token_and_normalizes_with_token(
    monkeypatch: Any,
) -> None:
    monkeypatch.delenv("APIFY_TOKEN", raising=False)
    cfg = {"target_roles": ["AI Engineer"], "locations": ["Remote"]}

    assert collect_startup_sites(cfg, apify_token="") == []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] in USER_AGENTS
        assert request.url.params["token"] == "apify-test-token"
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
