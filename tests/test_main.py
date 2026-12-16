"""Tests for main.run_pipeline real-world edge cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import main as main_mod


def _write_min_config(path: Path) -> None:
    path.write_text(
        """
target_roles:
  - Backend Engineer
locations:
  - Remote
candidate:
  name: Test Candidate
""".strip()
        + "\n",
        encoding="utf-8",
    )


def test_run_pipeline_zero_jobs_updates_seen_and_exits_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "config.yaml"
    seen_path = tmp_path / "seen_jobs.json"
    _write_min_config(cfg_path)
    seen_path.write_text("{}", encoding="utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(main_mod, "collect_all_with_stats", lambda _: ([], {"ats": 0, "hackernews": 0}))

    mailer_called = False

    def fake_send(*args: Any, **kwargs: Any) -> int:
        nonlocal mailer_called
        mailer_called = True
        return 0

    monkeypatch.setattr(main_mod, "send_daily_digest", fake_send)

    rc = main_mod.run_pipeline(config_path=cfg_path, seen_path=seen_path, dry_run=False)
    assert rc == 0
    assert mailer_called is True

    saved = json.loads(seen_path.read_text(encoding="utf-8"))
    assert saved["_source_health"]["ats"]["consecutive_zeros"] == 1
    assert saved["_source_health"]["hackernews"]["consecutive_zeros"] == 1


def test_run_pipeline_degrades_gracefully_on_collector_and_mailer_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = tmp_path / "config.yaml"
    seen_path = tmp_path / "seen_jobs.json"
    _write_min_config(cfg_path)
    seen_path.write_text("{}", encoding="utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def failing_collect(_: Any) -> tuple[list[Any], dict[str, int]]:
        raise RuntimeError("Unexpected collector crash")

    def failing_send(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("Brevo 503 unavailable")

    monkeypatch.setattr(main_mod, "collect_all_with_stats", failing_collect)
    monkeypatch.setattr(main_mod, "send_daily_digest", failing_send)

    rc = main_mod.run_pipeline(config_path=cfg_path, seen_path=seen_path, dry_run=False)
    assert rc == 0
    assert seen_path.is_file()
