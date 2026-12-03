"""Fault-tolerant Phase 1 job collectors."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from collectors.ats_boards import collect_ats_boards
from collectors.common import JobDict, deduplicate_jobs, load_config_dict
from collectors.linkedin import collect_linkedin
from collectors.startup_sites import StartupSiteCollector, collect_startup_sites
from collectors.telegram_public import collect_telegram_public

logger = logging.getLogger(__name__)

__all__ = [
    "JobDict",
    "StartupSiteCollector",
    "collect_all",
    "collect_ats_boards",
    "collect_linkedin",
    "collect_startup_sites",
    "collect_telegram_public",
]


def collect_all(config: dict[str, Any] | str | Path = "config.yaml") -> list[JobDict]:
    """Run every enabled collector with per-source fault isolation and deduplicate results."""
    cfg = load_config_dict(config)
    all_jobs: list[JobDict] = []

    runners = (
        ("ats_boards", collect_ats_boards),
        ("telegram_public", collect_telegram_public),
        ("linkedin", collect_linkedin),
        ("startup_sites", collect_startup_sites),
    )

    for name, fn in runners:
        try:
            jobs = fn(cfg)
            logger.info("Collector %s returned %d job(s).", name, len(jobs))
            all_jobs.extend(jobs)
        except Exception as exc:
            logger.warning("Collector %s failed unexpectedly: %s", name, exc)

    return deduplicate_jobs(all_jobs)
