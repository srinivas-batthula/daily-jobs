"""Collector interface for startup job sites (Wellfound, YC Work at a Startup, HiringCafe)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any

import httpx

from collectors.common import (
    JobDict,
    classify_http_error,
    clean_text,
    get_env_var,
    load_config_dict,
    normalize_job,
    request_with_retries,
    select_recent_jobs,
    strip_html,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StartupSiteSpec:
    """Configuration for a startup job site backed by an Apify actor."""

    site_key: str
    default_actor_id: str


STARTUP_SITES: dict[str, StartupSiteSpec] = {
    "wellfound": StartupSiteSpec(
        site_key="wellfound",
        default_actor_id="apify/wellfound-jobs-scraper",
    ),
    "yc_work_at_a_startup": StartupSiteSpec(
        site_key="yc_work_at_a_startup",
        default_actor_id="apify/yc-jobs-scraper",
    ),
    "hiringcafe": StartupSiteSpec(
        site_key="hiringcafe",
        default_actor_id="apify/hiring-cafe-scraper",
    ),
}


def _normalize_apify_item(site_key: str, item: dict[str, Any]) -> JobDict | None:
    title = clean_text(item.get("title") or item.get("job_title") or item.get("role"))
    url = clean_text(item.get("url") or item.get("job_url") or item.get("apply_url"))
    if not title or not url:
        return None

    company = clean_text(item.get("company") or item.get("company_name")) or "Unknown"
    location = clean_text(item.get("location") or item.get("locations"))
    posted_at = clean_text(item.get("posted_at") or item.get("published_at") or item.get("created_at"))
    description = strip_html(clean_text(item.get("description") or item.get("job_description")))
    external_id = clean_text(item.get("id") or item.get("job_id")) or url

    return normalize_job(
        source=f"startup:{site_key}",
        external_id=external_id,
        title=title,
        company=company,
        location=location,
        url=url,
        posted_at=posted_at,
        description=description,
    )


class StartupSiteCollector:
    """Fault-tolerant Apify-backed collector for Wellfound, YC Work at a Startup, and HiringCafe."""

    def __init__(
        self,
        apify_token: str | None = None,
        *,
        dotenv_path: str | Path = ".env",
        actor_overrides: dict[str, str] | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        backoff_base: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
    ) -> None:
        self.apify_token = (
            apify_token.strip()
            if apify_token is not None
            else get_env_var("APIFY_TOKEN", dotenv_path=dotenv_path)
        )
        self.actor_overrides = actor_overrides or {}
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.sleep_fn = sleep_fn
        self.client = client

    def is_configured(self) -> bool:
        """Return True if an Apify token is available."""
        return bool(self.apify_token)

    def collect_site(
        self,
        site_key: str,
        *,
        roles: list[str],
        locations: list[str],
        active_client: httpx.Client,
    ) -> list[JobDict]:
        """Run a single startup site actor via Apify and normalize dataset items."""
        spec = STARTUP_SITES[site_key]
        actor_id = clean_text(self.actor_overrides.get(site_key)) or spec.default_actor_id
        encoded_actor = actor_id.replace("/", "~")
        endpoint = f"https://api.apify.com/v2/acts/{encoded_actor}/run-sync-get-dataset-items"

        response = request_with_retries(
            active_client,
            "POST",
            endpoint,
            headers={"Authorization": f"Bearer {self.apify_token}"},
            json={"roles": roles, "locations": locations},
            max_retries=self.max_retries,
            backoff_base=self.backoff_base,
            sleep_fn=self.sleep_fn,
        )
        payload = response.json()
        if not isinstance(payload, list):
            return []

        results: list[JobDict] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            normalized = _normalize_apify_item(site_key, item)
            if normalized is not None:
                results.append(normalized)
        return results

    def collect(
        self,
        config: dict[str, Any] | str | Path = "config.yaml",
        *,
        sites: list[str] | None = None,
    ) -> list[JobDict]:
        """Collect postings across startup sites, returning [] gracefully if disabled or unconfigured."""
        cfg = load_config_dict(config)
        startup_cfg = cfg.get("startup_sites") if isinstance(cfg.get("startup_sites"), dict) else {}
        if not bool(startup_cfg.get("enabled", False)):
            logger.info("Startup site collectors are disabled in config; skipping.")
            return []

        if not self.is_configured():
            logger.info("APIFY_TOKEN is not set; skipping startup site collectors.")
            return []

        roles = [clean_text(r) for r in cfg.get("target_roles", []) if clean_text(r)]
        locations = [clean_text(loc) for loc in cfg.get("locations", []) if clean_text(loc)]
        selected_sites = sites or list(STARTUP_SITES.keys())

        cfg_overrides_raw = startup_cfg.get("actor_overrides")
        cfg_overrides = (
            {
                clean_text(k): clean_text(v)
                for k, v in cfg_overrides_raw.items()
                if clean_text(k) and clean_text(v)
            }
            if isinstance(cfg_overrides_raw, dict)
            else {}
        )
        effective_overrides = {**cfg_overrides, **self.actor_overrides}
        previous_overrides = self.actor_overrides
        self.actor_overrides = effective_overrides

        collected: list[JobDict] = []
        owns_client = self.client is None
        active_client = self.client or httpx.Client(timeout=self.timeout_seconds, follow_redirects=True)

        try:
            for site_key in selected_sites:
                if site_key not in STARTUP_SITES:
                    logger.warning("Unknown startup site %r; skipping.", site_key)
                    continue
                try:
                    collected.extend(
                        self.collect_site(
                            site_key,
                            roles=roles,
                            locations=locations,
                            active_client=active_client,
                        )
                    )
                except Exception as exc:
                    logger.warning("Skipping startup site %s: %s", site_key, classify_http_error(exc))
                    continue
        finally:
            self.actor_overrides = previous_overrides
            if owns_client:
                active_client.close()

        return select_recent_jobs(collected)


def collect_startup_sites(
    config: dict[str, Any] | str | Path = "config.yaml",
    *,
    apify_token: str | None = None,
    dotenv_path: str | Path = ".env",
    sites: list[str] | None = None,
    actor_overrides: dict[str, str] | None = None,
    timeout_seconds: float = 60.0,
    max_retries: int = 2,
    backoff_base: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    client: httpx.Client | None = None,
) -> list[JobDict]:
    """Convenience function to collect Wellfound, YC Work at a Startup, and HiringCafe jobs."""
    collector = StartupSiteCollector(
        apify_token=apify_token,
        dotenv_path=dotenv_path,
        actor_overrides=actor_overrides,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        backoff_base=backoff_base,
        sleep_fn=sleep_fn,
        client=client,
    )
    return collector.collect(config, sites=sites)
