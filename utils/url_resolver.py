"""Direct career-page URL resolver, tracking-param stripper, and dead-link checker."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
import logging
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from collectors.common import get_random_user_agent

logger = logging.getLogger(__name__)

EXACT_TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "ref",
        "source",
        "gh_src",
        "lever-source",
        "fbclid",
        "gclid",
    }
)

_CLOSED_JOB_PATH_RE = re.compile(
    r"(/job[-_]?not[-_]?found|/job[-_]?closed|/position[-_]?closed|/expired|/404\b)",
    re.IGNORECASE,
)
_CLOSED_JOB_QUERY_RE = re.compile(
    r"(error=not_found|status=closed|job_not_found)",
    re.IGNORECASE,
)


def strip_tracking_params(url: str) -> str:
    """Remove tracking query parameters while preserving essential job IDs and params."""
    text = (url or "").strip()
    if not text:
        return ""

    parts = urlsplit(text)
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        return ""

    kept_params: list[tuple[str, str]] = []
    for key, val in parse_qsl(parts.query, keep_blank_values=True):
        key_lower = key.lower()
        if key_lower.startswith("utm_") or key_lower in EXACT_TRACKING_PARAMS:
            continue
        kept_params.append((key, val))

    cleaned_query = urlencode(kept_params, doseq=True)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, cleaned_query, parts.fragment))


def _looks_like_closed_job_url(url: str) -> bool:
    parts = urlsplit(url)
    return bool(_CLOSED_JOB_PATH_RE.search(parts.path) or _CLOSED_JOB_QUERY_RE.search(parts.query))


def resolve_and_verify_url(
    url: str,
    *,
    client: httpx.Client | None = None,
    timeout_seconds: float = 8.0,
) -> tuple[bool, str]:
    """Resolve redirects, strip tracking params, and verify link liveness.

    Returns (is_alive, cleaned_final_url). Keeps URLs returning 200-299, 403, or 429;
    drops 404/410, generic closed-job redirects, and DNS/connection failures.
    """
    cleaned_input = strip_tracking_params(url)
    if not cleaned_input:
        return False, ""

    headers = {
        "User-Agent": get_random_user_agent(),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)

    try:
        try:
            response = active_client.head(cleaned_input, headers=headers, follow_redirects=True)
            if response.status_code in {403, 405, 400, 501}:
                response = active_client.get(cleaned_input, headers=headers, follow_redirects=True)
        except httpx.RequestError as exc:
            logger.info("Dead/unreachable URL (%s): %s", type(exc).__name__, cleaned_input)
            return False, ""

        status = response.status_code
        final_url = strip_tracking_params(str(response.url)) or cleaned_input

        if status in {404, 410}:
            logger.info("Dropping dead URL (HTTP %d): %s", status, final_url)
            return False, ""

        if _looks_like_closed_job_url(final_url):
            logger.info("Dropping closed-job redirect URL: %s", final_url)
            return False, ""

        if 200 <= status < 300 or status in {403, 429}:
            return True, final_url

        logger.info("Dropping non-alive URL (HTTP %d): %s", status, final_url)
        return False, ""
    finally:
        if owns_client:
            active_client.close()


def resolve_urls_batch(
    urls: Sequence[str],
    *,
    resolver: Callable[[str], tuple[bool, str]] | None = None,
    cache: dict[str, tuple[bool, str]] | None = None,
    max_workers: int = 8,
    timeout_seconds: float = 5.0,
) -> dict[str, tuple[bool, str]]:
    """Resolve and verify a batch of URLs with bounded concurrency and in-run caching.

    Returns a mapping from each input URL string to (is_alive, cleaned_final_url).
    """
    shared_cache = cache if cache is not None else {}
    results: dict[str, tuple[bool, str]] = {}
    pending_by_cleaned: dict[str, list[str]] = {}

    for raw_url in urls:
        key = (raw_url or "").strip()
        cleaned = strip_tracking_params(key)
        if not cleaned:
            results[raw_url] = (False, "")
            continue
        if cleaned in shared_cache:
            results[raw_url] = shared_cache[cleaned]
            continue
        pending_by_cleaned.setdefault(cleaned, []).append(raw_url)

    if not pending_by_cleaned:
        return results

    worker_count = max(1, min(max_workers, len(pending_by_cleaned)))
    owns_client = resolver is None
    shared_client = (
        httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=worker_count, max_keepalive_connections=worker_count),
        )
        if owns_client
        else None
    )

    def _check(cleaned_url: str) -> tuple[str, tuple[bool, str]]:
        if resolver is not None:
            return cleaned_url, resolver(cleaned_url)
        return cleaned_url, resolve_and_verify_url(
            cleaned_url,
            client=shared_client,
            timeout_seconds=timeout_seconds,
        )

    try:
        if worker_count == 1:
            checked = [_check(u) for u in pending_by_cleaned]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                checked = list(pool.map(_check, pending_by_cleaned.keys()))
    finally:
        if shared_client is not None:
            shared_client.close()

    for cleaned_url, outcome in checked:
        shared_cache[cleaned_url] = outcome
        for raw_url in pending_by_cleaned[cleaned_url]:
            results[raw_url] = outcome

    return results
