"""Tests for utils.url_resolver (redirect resolution, tracking param stripping, liveness)."""

from __future__ import annotations

import httpx
import pytest

from utils.url_resolver import (
    is_valid_http_url,
    resolve_and_verify_url,
    resolve_urls_batch,
    strip_tracking_params,
)


def test_strip_tracking_params_keeps_essential_job_ids() -> None:
    raw = (
        "https://boards.greenhouse.io/acme/jobs/123"
        "?gh_jid=999&jobId=abc&id=42&token=xyz"
        "&utm_source=linkedin&utm_medium=social&ref=tme&source=bot&gh_src=feed&lever-source=li&fbclid=1&gclid=2"
    )
    cleaned = strip_tracking_params(raw)
    assert cleaned == "https://boards.greenhouse.io/acme/jobs/123?gh_jid=999&jobId=abc&id=42&token=xyz"
    assert strip_tracking_params("javascript:alert(1)") == ""


def test_resolve_and_verify_url_redirects_head_fallback_and_dead_links() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "short.example.com/go" in url:
            return httpx.Response(
                302,
                headers={"Location": "https://careers.acme.com/apply?jobId=77&utm_source=shortener"},
            )
        if "careers.acme.com/apply" in url:
            if request.method == "HEAD":
                return httpx.Response(405)
            return httpx.Response(200, text="Apply now")
        if "antibot.example.com" in url:
            return httpx.Response(403)
        if "ratelimit.example.com" in url:
            return httpx.Response(429)
        if "dead.example.com" in url:
            return httpx.Response(404)
        if "closed.example.com/start" in url:
            return httpx.Response(302, headers={"Location": "https://closed.example.com/job-not-found"})
        if "closed.example.com/job-not-found" in url:
            return httpx.Response(200, text="This job is no longer available")
        if "dnsfail.example.com" in url:
            raise httpx.ConnectError("DNS lookup failed", request=request)
        return httpx.Response(410)

    client = httpx.Client(transport=httpx.MockTransport(handler))

    ok, final = resolve_and_verify_url("https://short.example.com/go", client=client)
    assert ok is True
    assert final == "https://careers.acme.com/apply?jobId=77"

    assert resolve_and_verify_url("https://antibot.example.com/job/1?utm_campaign=x", client=client) == (
        True,
        "https://antibot.example.com/job/1",
    )
    assert resolve_and_verify_url("https://ratelimit.example.com/job/2", client=client) == (
        True,
        "https://ratelimit.example.com/job/2",
    )
    assert resolve_and_verify_url("https://dead.example.com/job/3", client=client) == (False, "")
    assert resolve_and_verify_url("https://closed.example.com/start", client=client) == (False, "")
    assert resolve_and_verify_url("https://dnsfail.example.com/job/4", client=client) == (False, "")


def test_resolve_urls_batch_caches_and_deduplicates() -> None:
    calls: list[str] = []

    def fake_resolver(url: str) -> tuple[bool, str]:
        calls.append(url)
        if "dead" in url:
            return False, ""
        return True, url

    cache: dict[str, tuple[bool, str]] = {}
    batch_1 = resolve_urls_batch(
        [
            "https://careers.acme.com/job/1?utm_source=tg",
            "https://careers.acme.com/job/1?ref=hn",
            "https://dead.acme.com/404",
        ],
        resolver=fake_resolver,
        cache=cache,
        max_workers=4,
    )

    assert len(calls) == 2
    assert batch_1["https://careers.acme.com/job/1?utm_source=tg"] == (
        True,
        "https://careers.acme.com/job/1",
    )
    assert batch_1["https://careers.acme.com/job/1?ref=hn"] == (
        True,
        "https://careers.acme.com/job/1",
    )
    assert batch_1["https://dead.acme.com/404"] == (False, "")

    # Second call with same cleaned URL should hit cache with 0 new resolver calls
    batch_2 = resolve_urls_batch(
        ["https://careers.acme.com/job/1?gclid=999"],
        resolver=fake_resolver,
        cache=cache,
        max_workers=4,
    )
    assert len(calls) == 2
    assert batch_2["https://careers.acme.com/job/1?gclid=999"] == (
        True,
        "https://careers.acme.com/job/1",
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://bit.l\u2026",
        "https://bit.l\u2026/abc",
        "https://example.com/job\u2026",
        "https://example.com/job 1",
        "https://exa mple.com/job",
        "https://example.com/job\x001",
        "https://example.com/job\n1",
        "https://example.com/job\t1",
        "example.com/job",
        "https:///job",
        "https://:80/job",
        "https://bücher.de/job",
        "https://[invalid/job",
        "https://example.com:badport/job",
    ],
)
def test_rejects_truncated_and_malformed_urls(bad_url: str) -> None:
    assert is_valid_http_url(bad_url) is False
    assert strip_tracking_params(bad_url) == ""


def test_resolve_and_verify_url_skips_malformed_without_http_and_catches_client_errors() -> None:
    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        called_urls.append(url)
        if "invalid-url.example.com" in url:
            raise httpx.InvalidURL("Invalid URL")
        if "unicode-err.example.com" in url:
            raise UnicodeError("IDNA encoding failed")
        if "value-err.example.com" in url:
            raise ValueError("Bad URL value")
        return httpx.Response(200)

    client = httpx.Client(transport=httpx.MockTransport(handler))

    assert resolve_and_verify_url("https://bit.l\u2026", client=client) == (False, "")
    assert resolve_and_verify_url("https://bit.l\u2026/abc", client=client) == (False, "")
    assert resolve_and_verify_url("https://example.com/has space", client=client) == (False, "")
    assert called_urls == []

    assert resolve_and_verify_url("https://invalid-url.example.com/job", client=client) == (False, "")
    assert resolve_and_verify_url("https://unicode-err.example.com/job", client=client) == (False, "")
    assert resolve_and_verify_url("https://value-err.example.com/job", client=client) == (False, "")
    assert len(called_urls) == 3


def test_resolve_urls_batch_mixed_valid_and_malformed() -> None:
    def fake_resolver(url: str) -> tuple[bool, str]:
        if "boom-invalid" in url:
            raise httpx.InvalidURL("Invalid URL")
        if "boom-unicode" in url:
            raise UnicodeError("Bad IDNA")
        if "boom-value" in url:
            raise ValueError("Bad value")
        return True, url

    urls = [
        "https://careers.acme.com/job/1?utm_source=x",
        "https://bit.l\u2026",
        "https://bit.l\u2026/abc",
        "https://example.com/has space",
        "https://bücher.de/job",
        "https://[invalid/job",
        "https://boom-invalid.example.com/job",
        "https://boom-unicode.example.com/job",
        "https://boom-value.example.com/job",
        "https://jobs.lever.co/acme/2?ref=feed",
    ]

    results = resolve_urls_batch(urls, resolver=fake_resolver, max_workers=4)

    assert results["https://careers.acme.com/job/1?utm_source=x"] == (
        True,
        "https://careers.acme.com/job/1",
    )
    assert results["https://jobs.lever.co/acme/2?ref=feed"] == (
        True,
        "https://jobs.lever.co/acme/2",
    )
    for bad in [
        "https://bit.l\u2026",
        "https://bit.l\u2026/abc",
        "https://example.com/has space",
        "https://bücher.de/job",
        "https://[invalid/job",
        "https://boom-invalid.example.com/job",
        "https://boom-unicode.example.com/job",
        "https://boom-value.example.com/job",
    ]:
        assert results[bad] == (False, "")
