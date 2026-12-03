"""Domain models aligned with normalized JobDict payloads from collectors."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from collectors.common import JobDict

ATSType = Literal["greenhouse", "lever", "ashby"]


class JobPosting(BaseModel):
    """Normalized job posting matching collectors.common.JobDict."""

    id: str
    title: str
    company: str
    location: str = ""
    source: str
    url: str
    posted_at: str = ""
    description: str = ""

    @classmethod
    def from_dict(cls, data: JobDict | JobPosting) -> JobPosting:
        """Normalize either a JobDict or JobPosting into a JobPosting."""
        if isinstance(data, cls):
            return data
        return cls.model_validate(data)


class ScoredJob(BaseModel):
    """Job posting enriched with an LLM match score and rationale."""

    job: JobPosting
    match_score: int = Field(ge=0, le=100)
    reasoning: str = ""
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
