"""Standalone collector for Hacker News 'Who is hiring?' threads via Algolia HN API."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
import html
import logging
import os
import re
import time
from typing import Any

from bs4 import BeautifulSoup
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
)

logger = logging.getLogger(__name__)

HN_ALGOLIA_SEARCH_URL = (
    "https://hn.algolia.com/api/v1/search_by_date"
    "?tags=story&query=Ask%20HN%20Who%20is%20hiring"
)
HN_ALGOLIA_ITEM_URL = "https://hn.algolia.com/api/v1/items/{object_id}"
HN_ITEM_WEB_URL = "https://news.ycombinator.com/item?id={item_id}"

_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_SKIPPED_TEXTS = {"[deleted]", "[flagged]", "[dead]"}
_LOCATION_HINTS = (
    "remote",
    "hybrid",
    "onsite",
    "on-site",
    "nyc",
    "sf",
    "san francisco",
    "new york",
    "london",
    "berlin",
    "bangalore",
    "bengaluru",
    "hyderabad",
    "india",
    "usa",
    "us",
    "uk",
    "eu",
    "europe",
    "canada",
    "toronto",
    "seattle",
    "austin",
    "boston",
)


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


def _html_to_multiline_text(raw_html: str) -> tuple[str, list[str]]:
    """Strip HTML tags/entities while preserving line breaks and extracting links."""
    if not raw_html:
        return "", []

    soup = BeautifulSoup(raw_html, "html.parser")
    links: list[str] = []
    for anchor in soup.select("a[href]"):
        href = clean_text(anchor.get("href"))
        if href.startswith(("http://", "https://")) and href not in links:
            links.append(href)

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for p_tag in soup.find_all("p"):
        p_tag.insert_before("\n")
        p_tag.append("\n")

    raw_text = html.unescape(soup.get_text())
    lines = [line.strip() for line in raw_text.splitlines()]
    cleaned = _MULTI_BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).strip()

    if not links and cleaned:
        links = _URL_RE.findall(cleaned)
    return cleaned, links


def _pick_job_url(links: Sequence[str], comment_id: str, thread_id: str) -> str:
    """Prefer the first external job/company link, falling back to the HN comment URL."""
    for link in links:
        if "news.ycombinator.com" not in link.lower():
            return link
    if comment_id:
        return HN_ITEM_WEB_URL.format(item_id=comment_id)
    return HN_ITEM_WEB_URL.format(item_id=thread_id)


def _looks_like_location(segment: str) -> bool:
    lower = segment.lower()
    return any(hint in lower for hint in _LOCATION_HINTS)


def _extract_header_fields(first_line: str) -> tuple[str, str, str]:
    """Parse company, title, and location from a typical HN 'Who is hiring?' first line."""
    if "|" in first_line:
        parts = [part.strip() for part in first_line.split("|") if part.strip()]
        company = parts[0][:120] if parts else "Unknown"
        if len(parts) >= 3:
            title = parts[1][:160]
            location_candidates = [p for p in parts[2:] if _looks_like_location(p)]
            location = (location_candidates[0] if location_candidates else parts[2])[:120]
            return company, title, location
        if len(parts) == 2:
            if _looks_like_location(parts[1]):
                return company, first_line[:160], parts[1][:120]
            return company, parts[1][:160], ""
        return company, first_line[:160], ""

    for sep in (" — ", " – ", " - "):
        if sep in first_line:
            left, right = (part.strip() for part in first_line.split(sep, 1))
            if left and right:
                location = "Remote" if "remote" in first_line.lower() else ""
                return left[:120], right[:160], location

    location = "Remote" if "remote" in first_line.lower() else ""
    return "Unknown", first_line[:160], location


def _find_latest_hiring_thread_id(payload: Any) -> str:
    """Locate the newest 'Who is hiring?' story objectID from Algolia search output."""
    if not isinstance(payload, dict):
        return ""
    hits = payload.get("hits")
    if not isinstance(hits, list):
        return ""

    for hit in hits:
        if not isinstance(hit, dict):
            continue
        title = clean_text(hit.get("title")).lower()
        if "who is hiring" not in title:
            continue
        object_id = clean_text(hit.get("objectID") or hit.get("story_id"))
        if object_id:
            return object_id
    return ""


def _parse_hiring_comments(payload: Any, thread_id: str) -> list[JobDict]:
    """Normalize top-level comments from an Algolia HN item payload into JobDict entries."""
    if not isinstance(payload, dict):
        return []
    children = payload.get("children")
    if not isinstance(children, list):
        return []

    jobs: list[JobDict] = []
    for child in children:
        if not isinstance(child, dict):
            continue
        if child.get("deleted") or child.get("dead"):
            continue

        raw_html = clean_text(child.get("text"))
        if not raw_html or raw_html.lower() in _SKIPPED_TEXTS:
            continue

        description, links = _html_to_multiline_text(raw_html)
        if not description or description.lower() in _SKIPPED_TEXTS:
            continue

        non_empty_lines = [line for line in description.splitlines() if line.strip()]
        if not non_empty_lines:
            continue

        comment_id = clean_text(child.get("id"))
        company, title, location = _extract_header_fields(non_empty_lines[0])
        if not title:
            continue

        posted_at = clean_text(child.get("created_at")) or epoch_ms_to_iso(child.get("created_at_i"))
        url = _pick_job_url(links, comment_id, thread_id)

        jobs.append(
            normalize_job(
                source="hackernews",
                external_id=comment_id or url,
                title=title,
                company=company,
                location=location,
                url=url,
                posted_at=posted_at,
                description=description,
            )
        )

    return deduplicate_jobs(jobs)


def _filter_jobs(
    jobs: Sequence[JobDict],
    *,
    keywords: Sequence[str],
    location_keywords: Sequence[str],
    max_age_hours: int | None,
    max_items: int | None,
    now: datetime | None,
) -> list[JobDict]:
    filtered = list(jobs)

    if max_age_hours is not None and max_age_hours > 0:
        reference_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        cutoff = reference_now - timedelta(hours=max_age_hours)
        recent_only: list[JobDict] = []
        for job in filtered:
            posted_dt = parse_posted_at(job.get("posted_at", ""))
            if posted_dt is not None and posted_dt >= cutoff:
                recent_only.append(job)
        filtered = recent_only

    if keywords:
        lowered_kw = [kw.lower() for kw in keywords if kw.strip()]
        if lowered_kw:
            filtered = [
                job
                for job in filtered
                if any(
                    kw in f"{job['title']} {job['company']} {job['location']} {job['description']}".lower()
                    for kw in lowered_kw
                )
            ]

    if location_keywords:
        lowered_loc = [loc.lower() for loc in location_keywords if loc.strip()]
        if lowered_loc:
            filtered = [
                job
                for job in filtered
                if any(
                    loc in f"{job['location']} {job['title']} {job['description']}".lower()
                    for loc in lowered_loc
                )
            ]

    if max_items is not None and max_items > 0:
        return filtered[:max_items]
    return filtered


def collect_hackernews_hiring(
    *,
    keywords: Sequence[str] | None = None,
    location_keywords: Sequence[str] | None = None,
    max_age_hours: int | None = None,
    max_items: int | None = None,
    timeout_seconds: float = 20.0,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    client: httpx.Client | None = None,
    now: datetime | None = None,
) -> list[JobDict]:
    """Fetch and normalize jobs from the latest Hacker News 'Who is hiring?' thread."""
    effective_keywords = tuple(keywords) if keywords is not None else _split_csv_env("HN_HIRING_KEYWORDS")
    effective_locations = (
        tuple(location_keywords)
        if location_keywords is not None
        else _split_csv_env("HN_HIRING_LOCATIONS")
    )
    effective_max_age = max_age_hours if max_age_hours is not None else _parse_int_env("HN_HIRING_MAX_AGE_HOURS")
    effective_max_items = max_items if max_items is not None else _parse_int_env("HN_HIRING_MAX_ITEMS")

    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)
    try:
        try:
            search_resp = request_with_retries(
                active_client,
                "GET",
                HN_ALGOLIA_SEARCH_URL,
                max_retries=max_retries,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
            )
            search_payload = search_resp.json()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            logger.warning("Failed to search Hacker News hiring threads: %s", classify_http_error(exc))
            return []

        thread_id = _find_latest_hiring_thread_id(search_payload)
        if not thread_id:
            logger.warning("No 'Who is hiring?' thread found in Algolia HN search results.")
            return []

        item_url = HN_ALGOLIA_ITEM_URL.format(object_id=thread_id)
        try:
            item_resp = request_with_retries(
                active_client,
                "GET",
                item_url,
                max_retries=max_retries,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
            )
            item_payload = item_resp.json()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            logger.warning(
                "Failed to fetch Hacker News thread %s: %s",
                thread_id,
                classify_http_error(exc),
            )
            return []

        jobs = _parse_hiring_comments(item_payload, thread_id)
        filtered = _filter_jobs(
            jobs,
            keywords=effective_keywords,
            location_keywords=effective_locations,
            max_age_hours=effective_max_age,
            max_items=effective_max_items,
            now=now,
        )
        logger.info(
            "Hacker News hiring thread %s yielded %d/%d jobs after filtering",
            thread_id,
            len(filtered),
            len(jobs),
        )
        return filtered
    finally:
        if owns_client:
            active_client.close()
