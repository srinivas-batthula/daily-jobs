"""Public ATS board collector for Greenhouse, Lever, and Ashby."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
from pathlib import Path
import time
from typing import Any

import httpx

from collectors.common import (
    DEFAULT_ATS_LOCATION_KEYWORDS,
    JobDict,
    classify_http_error,
    clean_text,
    epoch_ms_to_iso,
    load_config_dict,
    matches_location_keywords,
    normalize_job,
    request_with_retries,
    select_recent_jobs,
    strip_html,
)

logger = logging.getLogger(__name__)


def _parse_greenhouse(company: str, slug: str, payload: Any) -> list[JobDict]:
    items = payload.get("jobs", []) if isinstance(payload, dict) else []
    results: list[JobDict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        loc_obj = item.get("location")
        location = clean_text(loc_obj.get("name")) if isinstance(loc_obj, dict) else clean_text(loc_obj)
        title = clean_text(item.get("title"))
        url = clean_text(item.get("absolute_url"))
        if not title or not url:
            continue
        results.append(
            normalize_job(
                source=f"ats:greenhouse:{slug}",
                external_id=clean_text(item.get("id")) or url,
                title=title,
                company=company,
                location=location,
                url=url,
                posted_at=clean_text(item.get("updated_at")),
                description=strip_html(clean_text(item.get("content"))),
            )
        )
    return results


def _parse_lever(company: str, slug: str, payload: Any) -> list[JobDict]:
    items = payload if isinstance(payload, list) else []
    results: list[JobDict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        categories = item.get("categories") if isinstance(item.get("categories"), dict) else {}
        location = clean_text(categories.get("location"))
        if not location and clean_text(item.get("workplaceType")).lower() == "remote":
            location = "Remote"
        title = clean_text(item.get("text"))
        url = clean_text(item.get("hostedUrl"))
        if not title or not url:
            continue
        description = clean_text(item.get("descriptionPlain")) or strip_html(clean_text(item.get("description")))
        results.append(
            normalize_job(
                source=f"ats:lever:{slug}",
                external_id=clean_text(item.get("id")) or url,
                title=title,
                company=company,
                location=location,
                url=url,
                posted_at=epoch_ms_to_iso(item.get("createdAt")),
                description=description,
            )
        )
    return results


def _parse_ashby(company: str, slug: str, payload: Any) -> list[JobDict]:
    items = payload.get("jobs", []) if isinstance(payload, dict) else []
    results: list[JobDict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        location = clean_text(item.get("location"))
        if item.get("isRemote") and "remote" not in location.lower():
            location = f"{location} (Remote)".strip() if location else "Remote"
        title = clean_text(item.get("title"))
        url = clean_text(item.get("jobUrl"))
        if not title or not url:
            continue
        description = clean_text(item.get("descriptionPlain")) or strip_html(clean_text(item.get("descriptionHtml")))
        results.append(
            normalize_job(
                source=f"ats:ashby:{slug}",
                external_id=clean_text(item.get("id")) or url,
                title=title,
                company=company,
                location=location,
                url=url,
                posted_at=clean_text(item.get("publishedAt")),
                description=description,
            )
        )
    return results


_ATS_SPECS: dict[str, tuple[str, Callable[[str, str, Any], list[JobDict]]]] = {
    "greenhouse": (
        "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true",
        _parse_greenhouse,
    ),
    "lever": (
        "https://api.lever.co/v0/postings/{slug}?mode=json",
        _parse_lever,
    ),
    "ashby": (
        "https://api.ashbyhq.com/posting-api/job-board/{slug}",
        _parse_ashby,
    ),
}


def collect_ats_boards(
    config: dict[str, Any] | str | Path = "config.yaml",
    *,
    location_keywords: Sequence[str] = DEFAULT_ATS_LOCATION_KEYWORDS,
    timeout_seconds: float = 20.0,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    client: httpx.Client | None = None,
) -> list[JobDict]:
    """Query Greenhouse, Lever, and Ashby public JSON APIs and filter by target locations."""
    cfg = load_config_dict(config)
    boards = cfg.get("ats_boards", [])
    if not isinstance(boards, list) or not boards:
        logger.info("No ats_boards configured; skipping ATS collector.")
        return []

    collected: list[JobDict] = []
    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)

    try:
        for board in boards:
            if not isinstance(board, dict):
                continue
            board_type = clean_text(board.get("type")).lower()
            company = clean_text(board.get("company_name")) or "Unknown"
            slug = clean_text(board.get("slug")).strip("/")

            if board_type not in _ATS_SPECS or not slug:
                logger.warning("Skipping invalid ATS board config: %r", board)
                continue

            url_template, parser = _ATS_SPECS[board_type]
            url = url_template.format(slug=slug)
            try:
                response = request_with_retries(
                    active_client,
                    "GET",
                    url,
                    max_retries=max_retries,
                    backoff_base=backoff_base,
                    sleep_fn=sleep_fn,
                )
                payload = response.json()
                parsed = parser(company, slug, payload)
            except Exception as exc:
                logger.warning(
                    "Skipping %s board %s (%s): %s",
                    board_type,
                    company,
                    slug,
                    classify_http_error(exc),
                )
                continue

            for job in parsed:
                if matches_location_keywords(job["location"], location_keywords):
                    collected.append(job)
    finally:
        if owns_client:
            active_client.close()

    return select_recent_jobs(collected)
