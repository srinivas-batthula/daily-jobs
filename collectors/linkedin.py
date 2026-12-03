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
    load_config_dict,
    normalize_job,
    select_recent_jobs,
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


class _JobSpy429LogHandler(logging.Handler):
    """Detects 429 rate-limit errors logged internally by python-jobspy."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage().lower()
        if "429" in msg or "too many requests" in msg or "rate limit" in msg:
            self.count += 1


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if an exception represents an HTTP 429 / rate-limit response."""
    if getattr(exc, "status_code", None) == 429:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "too many requests" in msg or "rate limit" in msg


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
            if _is_rate_limit_error(exc) or attempt >= attempts - 1:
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
    delay_range: tuple[float, float] | None = None,
    max_retries: int = 2,
    backoff_base: float = 1.5,
    max_queries: int | None = None,
    max_429_errors: int | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    scrape_fn: Callable[..., Any] | None = None,
) -> list[JobDict]:
    """Collect logged-out LinkedIn guest listings for roles and locations in config.yaml."""
    cfg = load_config_dict(config)
    linkedin_cfg = cfg.get("linkedin") if isinstance(cfg.get("linkedin"), dict) else {}
    if linkedin_cfg.get("enabled", True) is False:
        logger.info("LinkedIn collector is disabled in config; skipping.")
        return []

    active_scrape_fn = scrape_fn or scrape_jobs
    if active_scrape_fn is None:
        logger.error("python-jobspy is not installed; skipping LinkedIn collector.")
        return []

    roles = [clean_text(r) for r in cfg.get("target_roles", []) if clean_text(r)]
    locations = [clean_text(loc) for loc in cfg.get("locations", []) if clean_text(loc)]

    if not roles or not locations:
        logger.info("No target_roles or locations configured; skipping LinkedIn collector.")
        return []

    effective_max_queries = max(
        1,
        int(max_queries if max_queries is not None else linkedin_cfg.get("max_queries", 2)),
    )
    effective_max_429 = max(
        1,
        int(max_429_errors if max_429_errors is not None else linkedin_cfg.get("max_429_errors", 1)),
    )
    effective_delay = (
        delay_range
        if delay_range is not None
        else (
            float(linkedin_cfg.get("delay_min_seconds", 1.5)),
            float(linkedin_cfg.get("delay_max_seconds", 3.0)),
        )
    )
    queries = [(role, location) for role in roles for location in locations][:effective_max_queries]
    collected: list[JobDict] = []
    rate_limit_errors = 0
    jobspy_logger = logging.getLogger("jobspy")
    log_handler = _JobSpy429LogHandler()
    jobspy_logger.addHandler(log_handler)

    try:
        for index, (role, location) in enumerate(queries):
            if index > 0 and effective_delay[1] > 0:
                sleep_fn(
                    random.uniform(max(0.0, effective_delay[0]), max(effective_delay[0], effective_delay[1]))
                )

            before_log_429s = log_handler.count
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
                if _is_rate_limit_error(exc):
                    rate_limit_errors += 1
                    if rate_limit_errors >= effective_max_429:
                        logger.warning(
                            "LinkedIn rate-limited (%d 429 errors); aborting remaining queries and returning %d collected job(s).",
                            rate_limit_errors,
                            len(collected),
                        )
                        break
                    continue
                logger.warning("LinkedIn query failed for role=%r location=%r: %s", role, location, exc)
                continue

            if log_handler.count > before_log_429s:
                rate_limit_errors += 1
                if rate_limit_errors >= effective_max_429:
                    logger.warning(
                        "LinkedIn rate-limited (%d 429 errors); aborting remaining queries and returning %d collected job(s).",
                        rate_limit_errors,
                        len(collected),
                    )
                    break

            if df is None or getattr(df, "empty", True):
                continue

            for row in df.to_dict(orient="records"):
                job = _row_to_job(row, fallback_location=location)
                if job is not None:
                    collected.append(job)
    finally:
        jobspy_logger.removeHandler(log_handler)

    return select_recent_jobs(collected, max_age_hours=hours_old)
