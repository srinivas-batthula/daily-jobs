"""Unit tests for Hacker News 'Who is hiring?' and RemoteOK collectors."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

import httpx
import pytest

from collectors.hackernews_hiring import collect_hackernews_hiring
from collectors.remoteok_api import DEFAULT_REMOTEOK_USER_AGENT, collect_remoteok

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


def test_hackernews_hiring_parses_html_preserves_lines_and_skips_deleted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "search_by_date" in url:
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {"objectID": "999001", "title": "Ask HN: Who wants to be hired? (Dec 2026)"},
                        {"objectID": "999002", "title": "Ask HN: Who is hiring? (December 2026)"},
                    ]
                },
            )
        if "/items/999002" in url:
            return httpx.Response(
                200,
                json={
                    "id": 999002,
                    "children": [
                        {
                            "id": 1001,
                            "created_at": "2026-12-02T10:00:00Z",
                            "text": (
                                "Acme AI | Senior Python Engineer | Remote (US/EU) | $180k"
                                "<p>We build &amp; scale data pipelines.<br>"
                                'Apply at <a href="https://acme.example/jobs/1">https://acme.example/jobs/1</a></p>'
                            ),
                        },
                        {
                            "id": 1002,
                            "created_at": "2026-12-01T10:00:00Z",
                            "text": "[deleted]",
                        },
                        {
                            "id": 1003,
                            "created_at": "2026-12-01T10:00:00Z",
                            "text": "[flagged]",
                        },
                        {
                            "id": 1004,
                            "created_at": "2026-12-01T10:00:00Z",
                            "deleted": True,
                            "text": "Should not appear",
                        },
                        {
                            "id": 1005,
                            "created_at": "2026-12-03T12:00:00Z",
                            "text": "Free-form hiring post without pipes.<p>Email jobs@example.org</p>",
                        },
                    ],
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = collect_hackernews_hiring(client=client, backoff_base=0.0, sleep_fn=lambda _: None)

    assert len(jobs) == 2
    for job in jobs:
        assert set(job.keys()) == EXPECTED_KEYS
        assert job["source"] == "hackernews"

    first = jobs[0]
    assert first["company"] == "Acme AI"
    assert first["title"] == "Senior Python Engineer"
    assert first["location"] == "Remote (US/EU)"
    assert first["url"] == "https://acme.example/jobs/1"
    assert "\n" in first["description"]
    assert "We build & scale data pipelines." in first["description"]

    second = jobs[1]
    assert second["company"] == "Unknown"
    assert second["url"] == "https://news.ycombinator.com/item?id=1005"
    assert "Free-form hiring post without pipes.\nEmail jobs@example.org" == second["description"]


def test_hackernews_hiring_filters_by_env_and_params(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "search_by_date" in str(request.url):
            return httpx.Response(
                200,
                json={"hits": [{"objectID": "42", "title": "Ask HN: Who is hiring?"}]},
            )
        return httpx.Response(
            200,
            json={
                "id": 42,
                "children": [
                    {
                        "id": 1,
                        "created_at": "2026-12-04T00:00:00Z",
                        "text": "BetaCo | Backend Engineer | Bengaluru, India<p>Python & FastAPI</p>",
                    },
                    {
                        "id": 2,
                        "created_at": "2026-11-20T00:00:00Z",
                        "text": "OldCo | Backend Engineer | Remote<p>Python</p>",
                    },
                ],
            },
        )

    monkeypatch.setenv("HN_HIRING_KEYWORDS", "python")
    monkeypatch.setenv("HN_HIRING_LOCATIONS", "bengaluru")
    monkeypatch.setenv("HN_HIRING_MAX_AGE_HOURS", "48")

    now = datetime(2026, 12, 4, 1, 0, tzinfo=timezone.utc)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = collect_hackernews_hiring(client=client, now=now, backoff_base=0.0, sleep_fn=lambda _: None)

    assert len(jobs) == 1
    assert jobs[0]["company"] == "BetaCo"


def test_hackernews_hiring_handles_errors_gracefully() -> None:
    def failing_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "unavailable"})

    with httpx.Client(transport=httpx.MockTransport(failing_handler)) as client:
        jobs = collect_hackernews_hiring(
            client=client,
            max_retries=1,
            backoff_base=0.0,
            sleep_fn=lambda _: None,
        )
    assert jobs == []


def test_remoteok_collects_skips_legal_notice_and_uses_custom_ua() -> None:
    seen_user_agents: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_user_agents.append(request.headers.get("User-Agent", ""))
        payload: list[dict[str, Any]] = [
            {"legal": "RemoteOK API Terms", "last_updated": 1700000000},
            {
                "id": "101",
                "position": "Staff Python Engineer",
                "company": "CloudScale",
                "location": "Worldwide",
                "date": "2026-12-03T18:00:00+00:00",
                "tags": ["python", "backend"],
                "description": "<p>Build distributed <b>APIs</b>.</p>",
                "url": "/remote-jobs/101-staff-python-engineer",
                "apply_url": "https://cloudscale.example/apply/101",
            },
            {
                "id": "102",
                "position": "Frontend Engineer",
                "company": "PixelCo",
                "location": "",
                "epoch": 1700000000,
                "tags": ["react"],
                "description": "React & TypeScript",
                "url": "/remote-jobs/102-frontend",
            },
        ]
        return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = collect_remoteok(client=client, backoff_base=0.0, sleep_fn=lambda _: None)

    assert seen_user_agents == [DEFAULT_REMOTEOK_USER_AGENT]
    assert len(jobs) == 2
    for job in jobs:
        assert set(job.keys()) == EXPECTED_KEYS
        assert job["source"] == "remoteok"

    assert jobs[0]["title"] == "Staff Python Engineer"
    assert jobs[0]["url"] == "https://cloudscale.example/apply/101"
    assert jobs[0]["description"] == "Build distributed APIs ." or "Build distributed" in jobs[0]["description"]
    assert jobs[1]["location"] == "Remote"
    assert jobs[1]["url"] == "https://remoteok.com/remote-jobs/102-frontend"


def test_remoteok_filters_and_handles_unexpected_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"legal": "Notice"},
                {
                    "id": "1",
                    "position": "ML Engineer",
                    "company": "AILabs",
                    "date": "2026-12-03T20:00:00Z",
                    "tags": ["python", "ml"],
                    "description": "PyTorch",
                    "apply_url": "https://ailabs.example/1",
                },
                {
                    "id": "2",
                    "position": "Go Engineer",
                    "company": "SysCo",
                    "date": "2026-12-03T20:00:00Z",
                    "tags": ["golang"],
                    "description": "Microservices",
                    "apply_url": "https://sysco.example/2",
                },
            ],
        )

    monkeypatch.setenv("REMOTEOK_TAGS", "python")
    now = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        jobs = collect_remoteok(client=client, max_age_hours=24, now=now, backoff_base=0.0, sleep_fn=lambda _: None)

    assert len(jobs) == 1
    assert jobs[0]["company"] == "AILabs"

    def bad_schema_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "object"})

    with httpx.Client(transport=httpx.MockTransport(bad_schema_handler)) as client:
        assert collect_remoteok(client=client, backoff_base=0.0, sleep_fn=lambda _: None) == []


def test_startup_sites_uses_config_actor_overrides() -> None:
    from collectors.startup_sites import collect_startup_sites

    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, json=[])

    cfg = {
        "target_roles": ["Backend Engineer"],
        "locations": ["Remote"],
        "startup_sites": {
            "enabled": True,
            "actor_overrides": {
                "wellfound": "radeance/wellfound-job-listings-scraper",
            },
        },
    }

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        collect_startup_sites(
            cfg,
            apify_token="apify-test-token",
            sites=["wellfound"],
            max_retries=0,
            client=client,
        )

    assert len(requested_urls) == 1
    assert "radeance~wellfound-job-listings-scraper" in requested_urls[0]


def test_collect_all_with_stats_wires_hackernews_and_remoteok(monkeypatch: pytest.MonkeyPatch) -> None:
    import collectors
    from daily_jobs.config import load_config

    app_cfg = load_config("config.yaml")
    assert app_cfg.startup_sites.enabled is False
    assert app_cfg.hackernews.enabled is True
    assert app_cfg.remoteok.enabled is True

    monkeypatch.setattr(
        collectors,
        "collect_hackernews_hiring",
        lambda **_: [
            {
                "id": "hn-1",
                "title": "Backend Engineer",
                "company": "HNCo",
                "location": "Remote",
                "source": "hackernews",
                "url": "https://news.ycombinator.com/item?id=1",
                "posted_at": "2026-12-04T00:00:00Z",
                "description": "Python",
            }
        ],
    )
    monkeypatch.setattr(
        collectors,
        "collect_remoteok",
        lambda **_: [
            {
                "id": "rok-1",
                "title": "Full Stack Engineer",
                "company": "ROKCo",
                "location": "Remote",
                "source": "remoteok",
                "url": "https://remoteok.com/remote-jobs/1",
                "posted_at": "2026-12-04T00:00:00Z",
                "description": "FastAPI",
            }
        ],
    )

    jobs, raw_counts = collectors.collect_all_with_stats(
        {
            "target_roles": ["Backend Engineer"],
            "locations": ["Remote"],
            "linkedin": {"enabled": False},
            "startup_sites": {"enabled": False},
            "hackernews": {"enabled": True},
            "remoteok": {"enabled": True},
        }
    )

    assert raw_counts["hackernews"] == 1
    assert raw_counts["remoteok"] == 1
    assert len(jobs) == 2
