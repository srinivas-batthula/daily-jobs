"""Shared utilities for fault-tolerant job collectors."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import os
from pathlib import Path
import random
import time
from typing import Any, TypedDict

from bs4 import BeautifulSoup
import httpx
import yaml

logger = logging.getLogger(__name__)

USER_AGENTS: tuple[str, ...] = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14.7; rv:133.0) Gecko/20100101 Firefox/133.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
)

DEFAULT_ATS_LOCATION_KEYWORDS: tuple[str, ...] = (
    "hyderabad",
    "bengaluru",
    "bangalore",
    "india",
    "remote",
)

RETRYABLE_STATUS_CODES: tuple[int, ...] = (429, 500, 502, 503, 504)


class JobDict(TypedDict):
    """Normalized job dictionary returned by all collectors."""

    id: str
    title: str
    company: str
    location: str
    source: str
    url: str
    posted_at: str
    description: str


def get_random_user_agent() -> str:
    """Return a random browser User-Agent string from USER_AGENTS."""
    return random.choice(USER_AGENTS)


def build_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build HTTP headers with a randomized User-Agent."""
    headers = {
        "User-Agent": get_random_user_agent(),
        "Accept": "application/json, text/html, */*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    if extra:
        headers.update(extra)
    return headers


def make_job_id(source: str, external_id: str, url: str, title: str = "") -> str:
    """Create a deterministic, collision-resistant ID for a collected job."""
    key_part = external_id.strip() or url.strip() or title.strip()
    raw = f"{source.strip().lower()}::{key_part}::{url.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def clean_text(value: Any) -> str:
    """Convert arbitrary values (including None / pandas NaN) to a stripped string."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN check without pandas/math import
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "nat"}:
        return ""
    return text


def strip_html(raw_html: str) -> str:
    """Extract readable plain text from an HTML snippet."""
    if not raw_html:
        return ""
    if "<" not in raw_html and "&" not in raw_html:
        return raw_html.strip()
    soup = BeautifulSoup(raw_html, "html.parser")
    return soup.get_text(" ", strip=True)


def epoch_ms_to_iso(value: Any) -> str:
    """Convert an epoch millisecond timestamp (or ISO string) into an ISO-8601 string."""
    if value is None or value == "":
        return ""
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value != value:  # NaN
            return ""
        seconds = float(value) / 1000.0 if value > 1e11 else float(value)
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
        except (ValueError, OverflowError, OSError):
            return ""
    return clean_text(value)


def normalize_job(
    *,
    source: str,
    title: Any,
    company: Any,
    url: Any,
    location: Any = "",
    posted_at: Any = "",
    description: Any = "",
    external_id: Any = "",
) -> JobDict:
    """Build a normalized JobDict containing all required fields."""
    clean_source = clean_text(source)
    clean_title = clean_text(title)
    clean_company = clean_text(company)
    clean_location = clean_text(location)
    clean_url = clean_text(url)
    clean_posted_at = clean_text(posted_at)
    clean_description = clean_text(description)
    clean_ext_id = clean_text(external_id)

    return {
        "id": make_job_id(clean_source, clean_ext_id, clean_url, clean_title),
        "title": clean_title,
        "company": clean_company,
        "location": clean_location,
        "source": clean_source,
        "url": clean_url,
        "posted_at": clean_posted_at,
        "description": clean_description,
    }


DEFAULT_MAX_AGE_HOURS = 24
DEFAULT_MIN_RECENT_JOBS = 10


def deduplicate_jobs(jobs: Sequence[JobDict]) -> list[JobDict]:
    """Preserve order while removing duplicate jobs by id."""
    seen: set[str] = set()
    unique: list[JobDict] = []
    for job in jobs:
        jid = job["id"]
        if jid in seen:
            continue
        seen.add(jid)
        unique.append(job)
    return unique


def parse_posted_at(value: str) -> datetime | None:
    """Parse an ISO-8601 timestamp, YYYY-MM-DD date, or epoch string into UTC datetime."""
    text = clean_text(value)
    if not text:
        return None

    if text.isdigit():
        num = float(text)
        seconds = num / 1000.0 if num > 1e11 else num
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            return None

    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            dt = datetime.strptime(text, "%Y-%m-%d")
            return dt.replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
        except ValueError:
            return None

    normalized = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def select_recent_jobs(
    jobs: Sequence[JobDict],
    *,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
    min_recent_count: int = DEFAULT_MIN_RECENT_JOBS,
    now: datetime | None = None,
) -> list[JobDict]:
    """Keep <=24h jobs; include >24h jobs (newest-first) only when <10 recent jobs exist."""
    unique_jobs = deduplicate_jobs(jobs)
    if not unique_jobs:
        return []

    reference_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    cutoff = reference_now - timedelta(hours=max_age_hours)

    recent: list[tuple[datetime, JobDict]] = []
    older: list[tuple[datetime | None, JobDict]] = []

    for job in unique_jobs:
        posted_dt = parse_posted_at(job.get("posted_at", ""))
        if posted_dt is not None and posted_dt >= cutoff:
            recent.append((posted_dt, job))
        else:
            older.append((posted_dt, job))

    recent.sort(key=lambda pair: pair[0], reverse=True)
    recent_jobs = [job for _, job in recent]

    if len(recent_jobs) >= min_recent_count:
        return recent_jobs

    older.sort(
        key=lambda pair: (pair[0] is not None, pair[0] or datetime.min.replace(tzinfo=timezone.utc)),
        reverse=True,
    )
    return recent_jobs + [job for _, job in older]


def matches_location_keywords(
    location: str,
    keywords: Sequence[str] = DEFAULT_ATS_LOCATION_KEYWORDS,
) -> bool:
    """Return True when a job location matches any allowed keyword (case-insensitive)."""
    loc_lower = clean_text(location).lower()
    if not loc_lower:
        return False
    return any(keyword.lower() in loc_lower for keyword in keywords)


def load_config_dict(config: dict[str, Any] | str | Path = "config.yaml") -> dict[str, Any]:
    """Load config.yaml into a dictionary, or return an already-loaded dict."""
    if isinstance(config, dict):
        return config
    path = Path(config)
    if not path.is_file():
        logger.warning("Config file not found at %s; using empty config.", path)
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def get_env_var(name: str, dotenv_path: str | Path = ".env") -> str:
    """Read a variable from os.environ or fall back to a local .env file."""
    if name in os.environ and os.environ[name].strip():
        return os.environ[name].strip()
    path = Path(dotenv_path)
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw_val = stripped.split("=", 1)
        if key.strip() == name:
            return raw_val.strip().strip('"').strip("'")
    return ""


def request_with_retries(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    headers: dict[str, str] | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """Execute an HTTP request with exponential backoff retries and random User-Agent rotation."""
    last_exc: Exception | None = None
    total_attempts = max(1, max_retries + 1)

    for attempt in range(total_attempts):
        attempt_headers = build_headers(headers)
        try:
            response = client.request(method, url, headers=attempt_headers, **kwargs)
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < total_attempts - 1:
                retry_after = response.headers.get("Retry-After", "").strip()
                delay = (
                    min(float(retry_after), 60.0)
                    if retry_after.isdigit()
                    else backoff_base * (2**attempt) + random.uniform(0.05, 0.35)
                )
                logger.warning(
                    "HTTP %s from %s (attempt %d/%d); retrying in %.2fs",
                    response.status_code,
                    url,
                    attempt + 1,
                    total_attempts,
                    delay,
                )
                sleep_fn(delay)
                continue

            response.raise_for_status()
            return response
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt >= total_attempts - 1:
                raise
            delay = backoff_base * (2**attempt) + random.uniform(0.05, 0.35)
            logger.warning(
                "Network error for %s (attempt %d/%d): %s; retrying in %.2fs",
                url,
                attempt + 1,
                total_attempts,
                exc,
                delay,
            )
            sleep_fn(delay)
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            raise

    assert last_exc is not None
    raise last_exc


def classify_http_error(exc: Exception) -> str:
    """Return a concise, token-safe reason label for HTTP/parsing failures."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code == 404:
            return "not found (404)"
        if code in (401, 403):
            return f"restricted/unauthorized ({code})"
        if code == 429:
            return "rate-limited (429)"
        return f"HTTP {code}"
    if isinstance(exc, httpx.TimeoutException):
        return "request timed out"
    if isinstance(exc, httpx.TransportError):
        return f"network error ({type(exc).__name__})"
    if isinstance(exc, httpx.InvalidURL):
        return "invalid URL"
    if isinstance(exc, ValueError):
        return "invalid/unexpected response payload"
    return str(exc)
