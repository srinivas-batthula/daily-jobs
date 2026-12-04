"""Fault-tolerant Phase 1 job collectors."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from collectors.ats_boards import collect_ats_boards
from collectors.common import JobDict, load_config_dict, select_recent_jobs
from collectors.hackernews_hiring import collect_hackernews_hiring
from collectors.linkedin import collect_linkedin
from collectors.remoteok_api import collect_remoteok
from collectors.startup_sites import StartupSiteCollector, collect_startup_sites
from collectors.telegram_public import collect_telegram_public

logger = logging.getLogger(__name__)

__all__ = [
    "JobDict",
    "StartupSiteCollector",
    "collect_all",
    "collect_all_with_stats",
    "collect_ats_boards",
    "collect_hackernews_hiring",
    "collect_linkedin",
    "collect_remoteok",
    "collect_startup_sites",
    "collect_telegram_public",
]


def collect_all_with_stats(
    config: dict[str, Any] | str | Path = "config.yaml",
) -> tuple[list[JobDict], dict[str, int]]:
    """Run every enabled collector with per-source fault isolation and return (jobs, raw_counts)."""
    cfg = load_config_dict(config)
    all_jobs: list[JobDict] = []
    raw_counts: dict[str, int] = {}

    if cfg.get("ats_boards"):
        try:
            jobs = collect_ats_boards(cfg)
            raw_counts["ats"] = len(jobs)
            logger.info("Collector ats_boards returned %d job(s).", len(jobs))
            all_jobs.extend(jobs)
        except Exception as exc:
            raw_counts["ats"] = 0
            logger.warning("Collector ats_boards failed unexpectedly: %s", exc)

    if cfg.get("telegram_channels"):
        try:
            jobs = collect_telegram_public(cfg)
            raw_counts["telegram"] = len(jobs)
            logger.info("Collector telegram_public returned %d job(s).", len(jobs))
            all_jobs.extend(jobs)
        except Exception as exc:
            raw_counts["telegram"] = 0
            logger.warning("Collector telegram_public failed unexpectedly: %s", exc)

    linkedin_cfg = cfg.get("linkedin") if isinstance(cfg.get("linkedin"), dict) else {}
    if linkedin_cfg.get("enabled", True) is not False:
        try:
            jobs = collect_linkedin(cfg)
            raw_counts["linkedin"] = len(jobs)
            logger.info("Collector linkedin returned %d job(s).", len(jobs))
            all_jobs.extend(jobs)
        except Exception as exc:
            raw_counts["linkedin"] = 0
            logger.warning("Collector linkedin failed unexpectedly: %s", exc)

    startup_cfg = cfg.get("startup_sites") if isinstance(cfg.get("startup_sites"), dict) else {}
    if bool(startup_cfg.get("enabled", False)):
        try:
            jobs = collect_startup_sites(cfg)
            raw_counts["wellfound"] = sum(1 for j in jobs if j.get("source") == "startup:wellfound")
            raw_counts["yc"] = sum(1 for j in jobs if j.get("source") == "startup:yc_work_at_a_startup")
            raw_counts["hiringcafe"] = sum(1 for j in jobs if j.get("source") == "startup:hiringcafe")
            logger.info("Collector startup_sites returned %d job(s).", len(jobs))
            all_jobs.extend(jobs)
        except Exception as exc:
            raw_counts.setdefault("wellfound", 0)
            raw_counts.setdefault("yc", 0)
            raw_counts.setdefault("hiringcafe", 0)
            logger.warning("Collector startup_sites failed unexpectedly: %s", exc)

    hn_cfg = cfg.get("hackernews") if isinstance(cfg.get("hackernews"), dict) else {}
    if hn_cfg.get("enabled", True) is not False:
        try:
            jobs = collect_hackernews_hiring(
                keywords=hn_cfg.get("keywords") or None,
                location_keywords=hn_cfg.get("location_keywords") or None,
                max_age_hours=hn_cfg.get("max_age_hours"),
                max_items=hn_cfg.get("max_items"),
            )
            raw_counts["hackernews"] = len(jobs)
            logger.info("Collector hackernews_hiring returned %d job(s).", len(jobs))
            all_jobs.extend(jobs)
        except Exception as exc:
            raw_counts["hackernews"] = 0
            logger.warning("Collector hackernews_hiring failed unexpectedly: %s", exc)

    remoteok_cfg = cfg.get("remoteok") if isinstance(cfg.get("remoteok"), dict) else {}
    if remoteok_cfg.get("enabled", True) is not False:
        try:
            jobs = collect_remoteok(
                keywords=remoteok_cfg.get("keywords") or None,
                tags=remoteok_cfg.get("tags") or None,
                max_age_hours=remoteok_cfg.get("max_age_hours"),
                max_items=remoteok_cfg.get("max_items"),
            )
            raw_counts["remoteok"] = len(jobs)
            logger.info("Collector remoteok_api returned %d job(s).", len(jobs))
            all_jobs.extend(jobs)
        except Exception as exc:
            raw_counts["remoteok"] = 0
            logger.warning("Collector remoteok_api failed unexpectedly: %s", exc)

    return select_recent_jobs(all_jobs), raw_counts


def collect_all(config: dict[str, Any] | str | Path = "config.yaml") -> list[JobDict]:
    """Run every enabled collector with per-source fault isolation and deduplicate results."""
    jobs, _ = collect_all_with_stats(config)
    return jobs
