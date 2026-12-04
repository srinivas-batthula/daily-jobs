"""Tests for utils.url_resolver (redirect resolution, tracking param stripping, liveness)."""

from __future__ import annotations

import httpx

from utils.url_resolver import resolve_and_verify_url, resolve_urls_batch, strip_tracking_params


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
