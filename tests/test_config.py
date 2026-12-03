"""Tests for loading and validating config.yaml and .env settings."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from daily_jobs.config import AppConfig, load_config, load_env_settings


def test_load_project_config() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "config.yaml")

    assert cfg.target_roles == [
        "Backend Engineer",
        "Full Stack Engineer",
        "AI Engineer",
        "Software Engineer",
        "DevOps Engineer",
    ]
    assert cfg.locations == ["Hyderabad", "Remote", "Bengaluru", "Chennai"]
    assert cfg.candidate.name == "Srinivas Batthula"
    assert cfg.scoring.min_match_score == 70
    assert len(cfg.ats_boards) >= 1
    assert len(cfg.telegram_channels) >= 1
    assert {b.type for b in cfg.ats_boards}.issubset({"greenhouse", "lever", "ashby"})


def test_telegram_channel_strips_at_prefix() -> None:
    cfg = AppConfig.model_validate(
        {
            "target_roles": ["Backend Engineer"],
            "locations": ["Remote"],
            "candidate": {"name": "Test Candidate"},
            "telegram_channels": ["@sample_channel", "another_channel"],
        }
    )
    assert cfg.telegram_channels == ["sample_channel", "another_channel"]


def test_invalid_ats_type_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate(
            {
                "target_roles": ["Backend Engineer"],
                "locations": ["Remote"],
                "candidate": {"name": "Test Candidate"},
                "ats_boards": [{"type": "workday", "company_name": "Acme", "slug": "acme"}],
            }
        )


def test_load_env_settings_reads_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=test-key\nGMAIL_USER=me@example.com\n", encoding="utf-8")

    settings = load_env_settings(env_file)
    assert settings.gemini_api_key == "test-key"
    assert settings.gmail_user == "me@example.com"
    assert settings.apify_token == ""
