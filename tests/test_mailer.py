"""Tests for Brevo mailer, subscriber loading, grouping, and rate-limit handling."""

from __future__ import annotations

import json
from typing import Any

import httpx

from mailer import (
    fetch_active_subscribers,
    format_digest_html,
    send_daily_digest,
)


def _sample_jobs() -> list[dict[str, Any]]:
    return [
        {
            "id": "j1",
            "title": "Backend Engineer",
            "company": "Acme",
            "location": "Hyderabad",
            "source": "linkedin",
            "url": "https://linkedin.com/jobs/1",
            "direct_apply_url": "https://careers.acme.com/1",
            "match_score": 90,
            "one_line_summary": "FastAPI + Docker backend role.",
        },
        {
            "id": "j2",
            "title": "AI Engineer",
            "company": "BetaAI",
            "location": "Remote",
            "source": "ats:ashby:beta",
            "url": "https://jobs.ashbyhq.com/beta/2",
            "direct_apply_url": "https://jobs.ashbyhq.com/beta/2",
            "match_score": 82,
            "one_line_summary": "RAG + LangChain role.",
        },
    ]


def test_fetch_subscribers_from_csv_filters_inactive_and_deduplicates() -> None:
    csv_body = (
        "email,status\n"
        "alice@example.com,active\n"
        "ALICE@example.com,active\n"
        "bob@example.com,unsubscribed\n"
        "carol@example.com,subscribed\n"
        "not-an-email,active\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://docs.google.com/spreadsheets/d/e/test/pub?output=csv"
        return httpx.Response(200, text=csv_body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    subs = fetch_active_subscribers(
        csv_url="https://docs.google.com/spreadsheets/d/e/test/pub?output=csv",
        sender_email="radar@example.com",
        client=client,
        sleep_fn=lambda _: None,
    )
    assert subs == ["alice@example.com", "carol@example.com"]


def test_fetch_subscribers_from_brevo_list_and_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "contacts/lists/12/contacts" in str(request.url):
            assert request.headers["api-key"] == "brevo-key"
            return httpx.Response(
                200,
                json={
                    "contacts": [
                        {"email": "dev1@example.com", "emailBlacklisted": False},
                        {"email": "blocked@example.com", "emailBlacklisted": True},
                    ]
                },
            )
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    subs = fetch_active_subscribers(
        csv_url="",
        brevo_api_key="brevo-key",
        brevo_list_id="12",
        sender_email="radar@example.com",
        client=client,
        sleep_fn=lambda _: None,
    )
    assert subs == ["dev1@example.com"]

    fallback = fetch_active_subscribers(
        csv_url="",
        brevo_api_key="",
        brevo_list_id="",
        sender_email="radar@example.com",
        client=client,
        sleep_fn=lambda _: None,
    )
    assert fallback == ["radar@example.com"]


def test_format_digest_html_groups_by_source_and_includes_unsubscribe_note() -> None:
    health = {
        "linkedin": {"raw": 0, "stage1_accepted": 0, "passing": 0, "consecutive_zeros": 2},
        "ats": {"raw": 25, "stage1_accepted": 10, "passing": 1, "consecutive_zeros": 0},
    }
    html_body = format_digest_html(_sample_jobs(), source_health=health)
    assert "LinkedIn (1)" in html_body
    assert "Company ATS Boards (1)" in html_body
    assert "unsubscribe" in html_body.lower()
    assert "https://careers.acme.com/1" in html_body
    assert "Scraper Watchdog Warning" in html_body
    assert "Source Health Summary" in html_body


def test_send_daily_digest_skips_empty_and_sends_individualized_emails() -> None:
    sent_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["api-key"] == "brevo-key"
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(201, json={"messageId": "<msg-1>"})

    client = httpx.Client(transport=httpx.MockTransport(handler))

    assert (
        send_daily_digest(
            [],
            brevo_api_key="brevo-key",
            sender_email="radar@example.com",
            client=client,
        )
        == 0
    )

    count = send_daily_digest(
        _sample_jobs(),
        subscribers=["u1@example.com", "u2@example.com", "u3@example.com"],
        brevo_api_key="brevo-key",
        sender_email="radar@example.com",
        max_daily_emails=2,
        send_delay_seconds=0.0,
        sleep_fn=lambda _: None,
        client=client,
    )
    assert count == 2
    assert len(sent_payloads) == 2
    assert sent_payloads[0]["to"] == [{"email": "u1@example.com"}]
    assert sent_payloads[1]["to"] == [{"email": "u2@example.com"}]
    assert sent_payloads[0]["sender"]["email"] == "radar@example.com"


def test_mailer_handles_utf8_bom_csv_and_none_match_score() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="\ufeffemail,status\nbom@example.com,active\n")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    subs = fetch_active_subscribers(
        csv_url="https://example.com/subs.csv",
        client=client,
        sleep_fn=lambda _: None,
    )
    assert subs == ["bom@example.com"]

    html_body = format_digest_html(
        [{"title": "Dev", "company": "Acme", "source": "ats:lever:acme", "match_score": None, "url": "https://acme.com/1"}]
    )
    assert "0/100" in html_body
