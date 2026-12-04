"""Configuration schemas and loaders for config.yaml and environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from collectors.common import get_env_var
from daily_jobs.models import ATSType


class CandidateLinks(BaseModel):
    """Public profile URLs for the candidate."""

    github: str = ""
    linkedin: str = ""
    portfolio: str = ""


class EducationEntry(BaseModel):
    """Single education record from the candidate's resume."""

    degree: str
    institution: str
    duration: str = ""
    graduation_year: int | None = None
    cgpa: float | None = None


class ProjectEntry(BaseModel):
    """Highlighted project from the candidate's resume."""

    name: str
    tech_stack: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)


class CandidateSkills(BaseModel):
    """Categorized technical skills."""

    languages: list[str] = Field(default_factory=list)
    frameworks_and_libraries: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    devops_and_cloud: list[str] = Field(default_factory=list)
    other: list[str] = Field(default_factory=list)

    def all_skills(self) -> list[str]:
        """Return a flat deduplicated list of all technical skills."""
        combined = (
            self.languages
            + self.frameworks_and_libraries
            + self.databases
            + self.devops_and_cloud
            + self.other
        )
        return list(dict.fromkeys(combined))


class CandidateProfile(BaseModel):
    """Candidate profile details derived from the resume."""

    name: str
    email: str = ""
    current_location: str = ""
    links: CandidateLinks = Field(default_factory=CandidateLinks)
    experience_level: str = ""
    summary: str = ""
    education: list[EducationEntry] = Field(default_factory=list)
    skills: CandidateSkills = Field(default_factory=CandidateSkills)
    projects: list[ProjectEntry] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)


class ATSBoardConfig(BaseModel):
    """Configuration for a single company ATS job board."""

    type: ATSType
    company_name: str
    slug: str

    @field_validator("slug")
    @classmethod
    def normalize_slug(cls, value: str) -> str:
        cleaned = value.strip().strip("/")
        if not cleaned:
            raise ValueError("ATS board slug must not be empty.")
        return cleaned


class ScoringConfig(BaseModel):
    """Thresholds and model parameters for job relevance scoring."""

    min_match_score: int = Field(default=70, ge=0, le=100)
    gemini_model: str = "gemini-3.5-flash-lite"
    fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-2.5-flash"]
    )
    max_experience_years: int = Field(default=2, ge=0)


class LinkedInConfig(BaseModel):
    """Settings for the LinkedIn guest-listing collector."""

    enabled: bool = True
    max_queries: int = Field(default=2, ge=1)
    max_429_errors: int = Field(default=1, ge=1)
    delay_min_seconds: float = Field(default=1.5, ge=0.0)
    delay_max_seconds: float = Field(default=3.0, ge=0.0)


class StartupSitesConfig(BaseModel):
    """Settings for Apify-backed startup job site collectors."""

    enabled: bool = False
    actor_overrides: dict[str, str] = Field(default_factory=dict)


class HackerNewsConfig(BaseModel):
    """Settings for the Hacker News 'Who is hiring?' collector."""

    enabled: bool = True
    keywords: list[str] = Field(default_factory=list)
    location_keywords: list[str] = Field(default_factory=list)
    max_age_hours: int | None = Field(default=None, ge=1)
    max_items: int | None = Field(default=None, ge=1)


class RemoteOKConfig(BaseModel):
    """Settings for the RemoteOK public API collector."""

    enabled: bool = True
    keywords: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    max_age_hours: int | None = Field(default=None, ge=1)
    max_items: int | None = Field(default=None, ge=1)


class AppConfig(BaseModel):
    """Top-level validated configuration loaded from config.yaml."""

    target_roles: list[str] = Field(min_length=1)
    locations: list[str] = Field(min_length=1)
    candidate: CandidateProfile
    telegram_channels: list[str] = Field(default_factory=list)
    ats_boards: list[ATSBoardConfig] = Field(default_factory=list)
    startup_sites: StartupSitesConfig = Field(default_factory=StartupSitesConfig)
    hackernews: HackerNewsConfig = Field(default_factory=HackerNewsConfig)
    remoteok: RemoteOKConfig = Field(default_factory=RemoteOKConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    linkedin: LinkedInConfig = Field(default_factory=LinkedInConfig)

    @field_validator("telegram_channels")
    @classmethod
    def strip_at_prefix(cls, channels: list[str]) -> list[str]:
        return [ch.strip().lstrip("@") for ch in channels if ch.strip()]


class EnvSettings(BaseModel):
    """Runtime secrets loaded from environment variables or a local .env file."""

    gemini_api_key: str = ""
    gmail_user: str = ""
    gmail_app_password: str = ""
    apify_token: str = ""


def load_env_settings(dotenv_path: str | Path = ".env") -> EnvSettings:
    """Load credentials from environment variables, falling back to .env if present."""
    return EnvSettings(
        gemini_api_key=get_env_var("GEMINI_API_KEY", dotenv_path=dotenv_path),
        gmail_user=get_env_var("GMAIL_USER", dotenv_path=dotenv_path),
        gmail_app_password=get_env_var("GMAIL_APP_PASSWORD", dotenv_path=dotenv_path),
        apify_token=get_env_var("APIFY_TOKEN", dotenv_path=dotenv_path),
    )


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    """Load and validate config.yaml into an AppConfig instance."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw_data: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw_data)
