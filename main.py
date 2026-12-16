"""CLI entrypoint for the Daily Dev Job Radar pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from collectors import collect_all_with_stats
from daily_jobs.config import load_config
from daily_jobs.processor import JobProcessor
from mailer import format_digest_text, send_daily_digest

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Run Daily Dev Job Radar.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seen", default="seen_jobs.json", help="Path to seen_jobs.json")
    parser.add_argument("--env-file", default=".env", help="Path to .env file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print digest to stdout instead of sending emails or saving seen_jobs.json.",
    )
    return parser


def run_pipeline(
    config_path: str | Path = "config.yaml",
    seen_path: str | Path = "seen_jobs.json",
    env_path: str | Path = ".env",
    dry_run: bool = False,
) -> int:
    """Execute one collect -> pre-filter -> Gemini judge -> URL verify -> Brevo delivery cycle."""
    load_config(config_path)

    try:
        discovered, raw_counts = collect_all_with_stats(config_path)
    except Exception as exc:
        logger.exception("Collector stage failed unexpectedly; continuing with 0 jobs: %s", exc)
        discovered, raw_counts = [], {}
    logger.info("Collected %d total job(s) across all sources (raw=%s).", len(discovered), raw_counts)

    processor = JobProcessor(
        config=config_path,
        seen_path=seen_path,
        dotenv_path=env_path,
    )
    approved = processor.process(discovered, save_seen=not dry_run)
    source_health = processor.store.update_source_health(
        raw_counts,
        processor.last_stage1_counts,
        processor.last_passing_counts,
    )
    if not dry_run:
        processor.store.save()

    logger.info("Approved %d legitimate matching job(s).", len(approved))

    if dry_run:
        print(format_digest_text(approved, source_health=source_health))
        return 0

    try:
        sent_count = send_daily_digest(approved, source_health=source_health, dotenv_path=env_path)
    except Exception as exc:
        logger.error("Email delivery failed (degrading gracefully): %s", exc)
        sent_count = 0
    logger.info("Pipeline complete: %d approved job(s), %d email(s) sent.", len(approved), sent_count)
    return 0


def main() -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args()
    return run_pipeline(
        config_path=args.config,
        seen_path=args.seen,
        env_path=args.env_file,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
