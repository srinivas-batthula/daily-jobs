"""LinkedIn guest-listing collector powered by python-jobspy."""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import random
import time
from typing import Any

try:
    from jobspy import scrape_jobs
except ImportError:  # pragma: no cover - optional at import time for unit tests
    scrape_jobs = None  # type: ignore[assignment]

from collectors.common import (
    JobDict,
    clean_text,
    deduplicate_jobs,
    load_config_dict,
    normalize_job,
)

logger = logging.getLogger(__name__)


def _row_to_job(row: dict[str, Any], fallback_location: str) -> JobDict | None:
    title = clean_text(row.get("title"))
    url = clean_text(row.get("job_url") or row.get("job_url_direct"))
    if not title or not url:
        return None

    return normalize_job(
        source="linkedin",
        external_id=clean_text(row.get("id")) or url,
        title=title,
        company=clean_text(row.get("company")) or "Unknown",
        location=clean_text(row.get("location")) or fallback_location,
        url=url,
        posted_at=clean_text(row.get("date_posted")),
        description=clean_text(row.get("description")),
    )


def _scrape_with_retry(
    *,
    role: str,
    location: str,
    results_wanted: int,
    hours_old: int,
    max_retries: int,
    backoff_base: float,
    sleep_fn: Callable[[float], None],
    scrape_fn: Callable[..., Any],
) -> Any:
    attempts = max(1, max_retries + 1)
    for attempt in range(attempts):
        try:
            return scrape_fn(
                site_name=["linkedin"],
                search_term=role,
                location=location,
                results_wanted=results_wanted,
                hours_old=hours_old,
            )
        except Exception as exc:
            if attempt >= attempts - 1:
                raise
            delay = backoff_base * (2**attempt) + random.uniform(0.1, 0.5)
            logger.warning(
                "LinkedIn query retry %d/%d for role=%r location=%r after error: %s",
                attempt + 1,
                attempts - 1,
                role,
                location,
                exc,
            )
            sleep_fn(delay)
    return None


def collect_linkedin(
    config: dict[str, Any] | str | Path = "config.yaml",
    *,
    results_wanted: int = 20,
    hours_old: int = 24,
    delay_range: tuple[float, float] = (2.0, 5.0),
    max_retries: int = 2,
    backoff_base: float = 1.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    scrape_fn: Callable[..., Any] | None = None,
) -> list[JobDict]:
    """Collect logged-out LinkedIn guest listings for roles and locations in config.yaml."""
    active_scrape_fn = scrape_fn or scrape_jobs
    if active_scrape_fn is None:
        logger.error("python-jobspy is not installed; skipping LinkedIn collector.")
        return []

    cfg = load_config_dict(config)
    roles = [clean_text(r) for r in cfg.get("target_roles", []) if clean_text(r)]
    locations = [clean_text(loc) for loc in cfg.get("locations", []) if clean_text(loc)]

    if not roles or not locations:
        logger.info("No target_roles or locations configured; skipping LinkedIn collector.")
        return []

    queries = [(role, location) for role in roles for location in locations]
    collected: list[JobDict] = []

    for index, (role, location) in enumerate(queries):
        if index > 0 and delay_range[1] > 0:
            sleep_fn(random.uniform(max(0.0, delay_range[0]), max(delay_range[0], delay_range[1])))

        try:
            df = _scrape_with_retry(
                role=role,
                location=location,
                results_wanted=results_wanted,
                hours_old=hours_old,
                max_retries=max_retries,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
                scrape_fn=active_scrape_fn,
            )
        except Exception as exc:
            logger.warning("LinkedIn query failed for role=%r location=%r: %s", role, location, exc)
            continue

        if df is None or getattr(df, "empty", True):
            continue

        for row in df.to_dict(orient="records"):
            job = _row_to_job(row, fallback_location=location)
            if job is not None:
                collected.append(job)

    return deduplicate_jobs(collected)
