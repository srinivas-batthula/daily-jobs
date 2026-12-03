"""Two-stage job processor: deterministic spam/seen pre-filter + Gemini structured judge."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
from pathlib import Path
import re
import time
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from collectors.common import JobDict, clean_text, get_env_var, load_config_dict
from daily_jobs.storage import SeenJobsStore

logger = logging.getLogger(__name__)

# Obvious spam/scam phrases rejected deterministically before calling Gemini.
SPAM_PHRASES: tuple[str, ...] = (
    "pay after placement",
    "registration fee",
    "security deposit",
    "training fee",
    "training + internship",
    "training and internship",
    "course + internship",
    "guaranteed placement",
    "100% placement guarantee",
)

ENGAGEMENT_BAIT_PHRASES: tuple[str, ...] = (
    "comment interested",
    'comment "interested"',
    "comment 'interested'",
    "drop your email",
    "dm for apply link",
    "dm for link",
)

_URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
_SOCIAL_ONLY_DOMAINS: tuple[str, ...] = (
    "t.me/",
    "telegram.me/",
    "linkedin.com/posts/",
    "linkedin.com/feed/",
)


class JobEvaluation(BaseModel):
    """Structured Gemini evaluation for a single job posting."""

    job_id: str
    is_legitimate: bool
    scam_reason: str = ""
    match_score: int = Field(ge=0, le=100)
    direct_apply_url: str = ""
    one_line_summary: str = ""


class BatchEvaluationResponse(BaseModel):
    """Structured batch response returned by Gemini."""

    evaluations: list[JobEvaluation] = Field(default_factory=list)


def _has_direct_apply_link(job: JobDict) -> bool:
    """Return True if the job URL or description contains a direct non-social apply link."""
    candidates = [clean_text(job.get("url"))]
    candidates.extend(_URL_RE.findall(clean_text(job.get("description"))))
    for candidate in candidates:
        lower = candidate.lower()
        if not lower.startswith(("http://", "https://")):
            continue
        if any(domain in lower for domain in _SOCIAL_ONLY_DOMAINS):
            continue
        return True
    return False


def detect_spam_reason(job: JobDict) -> str | None:
    """Return a rejection reason if the job matches deterministic spam/scam rules, else None."""
    title = clean_text(job.get("title"))
    description = clean_text(job.get("description"))
    if not title:
        return "missing job title"

    haystack = f"{title}\n{description}".lower()
    for phrase in SPAM_PHRASES:
        if phrase in haystack:
            return f"matched spam phrase: {phrase}"

    for bait in ENGAGEMENT_BAIT_PHRASES:
        if bait in haystack and not _has_direct_apply_link(job):
            return f"engagement bait without direct apply link: {bait}"

    return None


class JobProcessor:
    """Two-stage pipeline: deterministic pre-filter followed by Gemini structured judging."""

    def __init__(
        self,
        *,
        config: dict[str, Any] | str | Path = "config.yaml",
        seen_path: str | Path = "seen_jobs.json",
        api_key: str | None = None,
        dotenv_path: str | Path = ".env",
        client: Any | None = None,
        batch_size: int = 10,
        max_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = load_config_dict(config)
        self.store = SeenJobsStore(seen_path)
        self.batch_size = max(1, batch_size)
        self.max_retries = max(0, max_retries)
        self.sleep_fn = sleep_fn

        scoring_cfg = self.cfg.get("scoring") or {}
        self.min_match_score = int(scoring_cfg.get("min_match_score", 70))
        self.model = str(scoring_cfg.get("gemini_model", "gemini-2.5-flash"))

        if client is not None:
            self.client = client
        else:
            resolved_key = (
                api_key.strip()
                if api_key is not None
                else get_env_var("GEMINI_API_KEY", dotenv_path=dotenv_path)
            )
            if not resolved_key:
                raise ValueError("GEMINI_API_KEY is required for Gemini structured judging.")
            self.client = genai.Client(api_key=resolved_key)

    def prefilter_jobs(
        self,
        jobs: Sequence[JobDict],
    ) -> tuple[list[JobDict], list[tuple[JobDict, str]]]:
        """Stage 1: skip seen_jobs.json entries and reject obvious spam/scam postings."""
        accepted: list[JobDict] = []
        spam_rejected: list[tuple[JobDict, str]] = []
        batch_ids: set[str] = set()

        for job in jobs:
            job_id = clean_text(job.get("id"))
            if not job_id or job_id in batch_ids or self.store.has_seen(job):
                continue
            batch_ids.add(job_id)

            spam_reason = detect_spam_reason(job)
            if spam_reason is not None:
                spam_rejected.append((job, spam_reason))
                continue

            accepted.append(job)

        return accepted, spam_rejected

    def _build_batch_prompt(self, batch: Sequence[JobDict]) -> str:
        candidate = self.cfg.get("candidate") or {}
        skills_cfg = candidate.get("skills") or {}
        flat_skills: list[str] = []
        if isinstance(skills_cfg, dict):
            for group in skills_cfg.values():
                if isinstance(group, list):
                    flat_skills.extend(str(s) for s in group)

        roles = ", ".join(self.cfg.get("target_roles") or ["Backend Engineer", "Full Stack Engineer", "AI Engineer"])
        locations = ", ".join(self.cfg.get("locations") or ["Hyderabad", "Remote", "Bengaluru", "Chennai"])
        summary = clean_text(candidate.get("summary")) or (
            "2027 B.Tech Computer Science graduate targeting entry-level Backend, "
            "Full Stack, Software, DevOps, and AI/ML Engineer roles."
        )
        skills_text = ", ".join(dict.fromkeys(flat_skills)) or (
            "Python, JavaScript, TypeScript, Java, FastAPI, Node.js, Next.js, Docker, AWS, RAG, LangChain"
        )

        lines = [
            "You are a strict technical recruiter and scam detector.",
            "Evaluate each job posting against this candidate profile:",
            "- Target Profile: 2027 CS graduate / entry-level (0-1 years) Backend, Full-Stack, AI/ML, Software, DevOps Engineer.",
            f"- Target Roles: {roles}",
            f"- Preferred Locations: {locations}",
            f"- Candidate Summary: {summary}",
            f"- Candidate Skills: {skills_text}",
            "",
            "Rules for each evaluation:",
            "1. Set is_legitimate=false for fake recruiter bait, unpaid/commission-only traps, pay-to-apply, or shady/phishing links, and explain briefly in scam_reason.",
            "2. Set match_score (0-100) based on role/skill fit and entry-level suitability (penalize roles requiring 3+ years experience).",
            "3. Set direct_apply_url to the cleanest direct application URL from the posting (or the original url if already direct).",
            "4. Set one_line_summary to a concise 1-sentence summary of the role and why it fits or does not fit.",
            "5. Preserve the exact job_id for every item.",
            "",
            "Jobs to evaluate:",
        ]

        for job in batch:
            lines.extend(
                [
                    "---",
                    f"job_id: {job['id']}",
                    f"source: {job.get('source', '')}",
                    f"title: {job.get('title', '')}",
                    f"company: {job.get('company', '')}",
                    f"location: {job.get('location', '')}",
                    f"url: {job.get('url', '')}",
                    f"posted_at: {job.get('posted_at', '')}",
                    f"description: {clean_text(job.get('description'))[:2500]}",
                ]
            )
        return "\n".join(lines)

    def judge_batch(self, batch: Sequence[JobDict]) -> list[JobEvaluation]:
        """Stage 2: call Gemini with Pydantic response_schema for a batch of jobs."""
        if not batch:
            return []

        prompt = self._build_batch_prompt(batch)
        attempts = self.max_retries + 1
        last_exc: Exception | None = None

        for attempt in range(attempts):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=BatchEvaluationResponse,
                        temperature=0.1,
                    ),
                )
                parsed = BatchEvaluationResponse.model_validate_json(response.text)
                return parsed.evaluations
            except Exception as exc:
                last_exc = exc
                if attempt >= attempts - 1:
                    break
                delay = 1.5 * (2**attempt)
                logger.warning("Gemini batch judge retry %d/%d after error: %s", attempt + 1, attempts - 1, exc)
                self.sleep_fn(delay)

        logger.warning("Gemini batch judge failed for %d job(s): %s", len(batch), last_exc)
        return []

    def process(self, jobs: Sequence[JobDict], *, save_seen: bool = True) -> list[dict[str, Any]]:
        """Run Stage 1 + Stage 2, update seen_jobs.json, and return passing job dicts."""
        candidates, spam_rejected = self.prefilter_jobs(jobs)
        logger.info(
            "Stage 1 pre-filter: %d candidate(s), %d spam rejected (from %d input).",
            len(candidates),
            len(spam_rejected),
            len(jobs),
        )

        evaluations_by_id: dict[str, JobEvaluation] = {}
        for start in range(0, len(candidates), self.batch_size):
            batch = candidates[start : start + self.batch_size]
            for ev in self.judge_batch(batch):
                evaluations_by_id[ev.job_id] = ev

        passing: list[dict[str, Any]] = []
        scores_to_record: dict[str, int] = {}
        evaluated_jobs_to_mark: list[JobDict] = []

        for job in candidates:
            ev = evaluations_by_id.get(job["id"])
            if ev is None:
                continue
            evaluated_jobs_to_mark.append(job)
            scores_to_record[job["id"]] = ev.match_score

            if ev.is_legitimate and ev.match_score >= self.min_match_score:
                passing.append(
                    {
                        **job,
                        "job_id": ev.job_id,
                        "is_legitimate": ev.is_legitimate,
                        "scam_reason": ev.scam_reason,
                        "match_score": ev.match_score,
                        "direct_apply_url": ev.direct_apply_url or job.get("url", ""),
                        "one_line_summary": ev.one_line_summary,
                    }
                )

        if save_seen:
            if spam_rejected:
                self.store.mark_seen(
                    [job for job, _ in spam_rejected],
                    scores={job["id"]: 0 for job, _ in spam_rejected},
                )
            if evaluated_jobs_to_mark:
                self.store.mark_seen(evaluated_jobs_to_mark, scores=scores_to_record)
            if spam_rejected or evaluated_jobs_to_mark:
                self.store.save()

        passing.sort(key=lambda item: item["match_score"], reverse=True)
        return passing


def process_jobs(
    jobs: Sequence[JobDict],
    *,
    config: dict[str, Any] | str | Path = "config.yaml",
    seen_path: str | Path = "seen_jobs.json",
    api_key: str | None = None,
    dotenv_path: str | Path = ".env",
    client: Any | None = None,
    save_seen: bool = True,
) -> list[dict[str, Any]]:
    """Convenience function to run the two-stage processor and update seen_jobs.json."""
    processor = JobProcessor(
        config=config,
        seen_path=seen_path,
        api_key=api_key,
        dotenv_path=dotenv_path,
        client=client,
    )
    return processor.process(jobs, save_seen=save_seen)
