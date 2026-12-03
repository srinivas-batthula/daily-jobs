"""Public Telegram web-preview collector (no login or API key required)."""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import random
import time
from typing import Any

from bs4 import BeautifulSoup
import httpx

from collectors.common import (
    JobDict,
    classify_http_error,
    clean_text,
    load_config_dict,
    normalize_job,
    request_with_retries,
    select_recent_jobs,
)

logger = logging.getLogger(__name__)


def _extract_message_links(text_el: Any) -> list[str]:
    links: list[str] = []
    for anchor in text_el.select("a[href]"):
        href = clean_text(anchor.get("href"))
        if not href or href.startswith("#"):
            continue
        if href.startswith(("http://", "https://")) and href not in links:
            links.append(href)
    return links


def _pick_primary_url(links: list[str], post_url: str) -> str:
    for link in links:
        lower = link.lower()
        if "://t.me/" not in lower and "://telegram.me/" not in lower:
            return link
    return post_url


def _parse_channel_html(channel: str, html_text: str, fallback_url: str) -> list[JobDict]:
    soup = BeautifulSoup(html_text, "html.parser")
    jobs: list[JobDict] = []

    for msg in soup.select("div.tgme_widget_message"):
        text_el = msg.select_one("div.tgme_widget_message_text")
        if text_el is None:
            continue

        body = text_el.get_text("\n", strip=True)
        if not body:
            continue

        links = _extract_message_links(text_el)
        date_el = msg.select_one("a.tgme_widget_message_date")
        post_url = clean_text(date_el.get("href")) if date_el else fallback_url
        if not post_url:
            post_url = fallback_url

        time_el = msg.select_one("time")
        posted_at = clean_text(time_el.get("datetime")) if time_el else ""
        post_ref = clean_text(msg.get("data-post")) or post_url
        first_line = body.splitlines()[0][:120]

        description = body
        if links:
            missing_links = [lnk for lnk in links if lnk not in body]
            if missing_links:
                description = f"{body}\n\nLinks:\n" + "\n".join(missing_links)

        jobs.append(
            normalize_job(
                source=f"telegram:{channel}",
                external_id=post_ref,
                title=first_line,
                company=f"@{channel}",
                location="",
                url=_pick_primary_url(links, post_url),
                posted_at=posted_at,
                description=description,
            )
        )

    return jobs


def collect_telegram_public(
    config: dict[str, Any] | str | Path = "config.yaml",
    *,
    timeout_seconds: float = 20.0,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    delay_range: tuple[float, float] = (0.5, 1.5),
    sleep_fn: Callable[[float], None] = time.sleep,
    client: httpx.Client | None = None,
) -> list[JobDict]:
    """Fetch public https://t.me/s/{channel} previews and return normalized Job dicts."""
    cfg = load_config_dict(config)
    channels = [
        clean_text(ch).lstrip("@")
        for ch in cfg.get("telegram_channels", [])
        if clean_text(ch).lstrip("@")
    ]
    if not channels:
        logger.info("No telegram_channels configured; skipping Telegram collector.")
        return []

    collected: list[JobDict] = []
    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)

    try:
        for index, channel in enumerate(channels):
            if index > 0 and delay_range[1] > 0:
                sleep_fn(random.uniform(max(0.0, delay_range[0]), max(delay_range[0], delay_range[1])))

            url = f"https://t.me/s/{channel}"
            try:
                response = request_with_retries(
                    active_client,
                    "GET",
                    url,
                    max_retries=max_retries,
                    backoff_base=backoff_base,
                    sleep_fn=sleep_fn,
                )
                parsed = _parse_channel_html(channel, response.text, fallback_url=url)
                if not parsed:
                    logger.info("Telegram channel @%s had no public posts (private, empty, or unavailable).", channel)
                collected.extend(parsed)
            except Exception as exc:
                logger.warning("Skipping Telegram channel @%s: %s", channel, classify_http_error(exc))
                continue
    finally:
        if owns_client:
            active_client.close()

    return select_recent_jobs(collected)
