"""Standalone collector for RemoteOK public JSON job feed."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
import logging
import os
import time
from typing import Any

import httpx

from collectors.common import (
    JobDict,
    classify_http_error,
    clean_text,
    deduplicate_jobs,
    epoch_ms_to_iso,
    normalize_job,
    parse_posted_at,
    request_with_retries,
    strip_html,
)

logger = logging.getLogger(__name__)

REMOTEOK_API_URL = "https://remoteok.com/api"
REMOTEOK_BASE_URL = "https://remoteok.com"
DEFAULT_REMOTEOK_USER_AGENT = "daily-jobs-radar/1.0 (+https://github.com/daily-jobs)"


def _split_csv_env(name: str) -> tuple[str, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _parse_int_env(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
        return value if value > 0 else None
    except ValueError:
        logger.warning("Ignoring invalid integer for %s: %r", name, raw)
        return None


def _is_metadata_notice(item: dict[str, Any]) -> bool:
    """Return True for RemoteOK's leading legal/metadata notice object."""
    if "legal" in item or "last_updated" in item:
        if not clean_text(item.get("position") or item.get("title")):
            return True
    return False


def _resolve_remoteok_url(item: dict[str, Any]) -> str:
    """Extract the direct apply/job URL from a RemoteOK posting."""
    raw_url = clean_text(item.get("apply_url")) or clean_text(item.get("url"))
    if not raw_url:
        return ""
    if raw_url.startswith("/"):
        return f"{REMOTEOK_BASE_URL}{raw_url}"
    return raw_url


def _extract_tags(item: dict[str, Any]) -> list[str]:
    raw_tags = item.get("tags")
    if not isinstance(raw_tags, list):
        return []
    return [clean_text(tag) for tag in raw_tags if clean_text(tag)]


def _parse_remoteok_payload(payload: Any) -> list[tuple[JobDict, list[str]]]:
    """Parse RemoteOK JSON list into (JobDict, tags) pairs, skipping metadata/invalid rows."""
    if not isinstance(payload, list):
        logger.warning("RemoteOK API returned unexpected payload type %s; expected list.", type(payload).__name__)
        return []

    parsed: list[tuple[JobDict, list[str]]] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            continue
        if idx == 0 and _is_metadata_notice(item):
            continue
        if _is_metadata_notice(item):
            continue

        title = clean_text(item.get("position") or item.get("title"))
        url = _resolve_remoteok_url(item)
        if not title or not url:
            continue

        company = clean_text(item.get("company")) or "Unknown"
        location = clean_text(item.get("location")) or "Remote"
        posted_at = clean_text(item.get("date")) or epoch_ms_to_iso(item.get("epoch"))
        description = strip_html(clean_text(item.get("description")))
        external_id = clean_text(item.get("id") or item.get("slug")) or url
        tags = _extract_tags(item)

        job = normalize_job(
            source="remoteok",
            external_id=external_id,
            title=title,
            company=company,
            location=location,
            url=url,
            posted_at=posted_at,
            description=description,
        )
        parsed.append((job, tags))

    return parsed


def _filter_remoteok_jobs(
    items: Sequence[tuple[JobDict, list[str]]],
    *,
    keywords: Sequence[str],
    tags: Sequence[str],
    max_age_hours: int | None,
    max_items: int | None,
    now: datetime | None,
) -> list[JobDict]:
    filtered = list(items)

    if max_age_hours is not None and max_age_hours > 0:
        reference_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        cutoff = reference_now - timedelta(hours=max_age_hours)
        recent_only: list[tuple[JobDict, list[str]]] = []
        for job, job_tags in filtered:
            posted_dt = parse_posted_at(job.get("posted_at", ""))
            if posted_dt is not None and posted_dt >= cutoff:
                recent_only.append((job, job_tags))
        filtered = recent_only

    if tags:
        lowered_tags = {t.lower() for t in tags if t.strip()}
        if lowered_tags:
            filtered = [
                (job, job_tags)
                for job, job_tags in filtered
                if any(t.lower() in lowered_tags for t in job_tags)
            ]

    if keywords:
        lowered_kw = [kw.lower() for kw in keywords if kw.strip()]
        if lowered_kw:
            filtered = [
                (job, job_tags)
                for job, job_tags in filtered
                if any(
                    kw
                    in f"{job['title']} {job['company']} {job['location']} {' '.join(job_tags)} {job['description']}".lower()
                    for kw in lowered_kw
                )
            ]

    unique_jobs = deduplicate_jobs([job for job, _ in filtered])
    if max_items is not None and max_items > 0:
        return unique_jobs[:max_items]
    return unique_jobs


def collect_remoteok(
    *,
    keywords: Sequence[str] | None = None,
    tags: Sequence[str] | None = None,
    max_age_hours: int | None = None,
    max_items: int | None = None,
    user_agent: str = DEFAULT_REMOTEOK_USER_AGENT,
    timeout_seconds: float = 20.0,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    client: httpx.Client | None = None,
    now: datetime | None = None,
) -> list[JobDict]:
    """Fetch and normalize remote job postings from the public RemoteOK JSON API."""
    effective_keywords = tuple(keywords) if keywords is not None else _split_csv_env("REMOTEOK_KEYWORDS")
    effective_tags = tuple(tags) if tags is not None else _split_csv_env("REMOTEOK_TAGS")
    effective_max_age = max_age_hours if max_age_hours is not None else _parse_int_env("REMOTEOK_MAX_AGE_HOURS")
    effective_max_items = max_items if max_items is not None else _parse_int_env("REMOTEOK_MAX_ITEMS")

    custom_ua = clean_text(user_agent) or DEFAULT_REMOTEOK_USER_AGENT
    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)
    try:
        try:
            response = request_with_retries(
                active_client,
                "GET",
                REMOTEOK_API_URL,
                max_retries=max_retries,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
                headers={"User-Agent": custom_ua},
            )
            payload = response.json()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            logger.warning("Failed to fetch RemoteOK API: %s", classify_http_error(exc))
            return []

        parsed = _parse_remoteok_payload(payload)
        filtered = _filter_remoteok_jobs(
            parsed,
            keywords=effective_keywords,
            tags=effective_tags,
            max_age_hours=effective_max_age,
            max_items=effective_max_items,
            now=now,
        )
        logger.info("RemoteOK API yielded %d/%d jobs after filtering", len(filtered), len(parsed))
        return filtered
    finally:
        if owns_client:
            active_client.close()
