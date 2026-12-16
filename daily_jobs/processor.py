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
from utils.url_resolver import is_valid_http_url, resolve_and_verify_url, resolve_urls_batch, strip_tracking_params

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

_SENIOR_TITLE_RE = re.compile(
    r"\b(director|vp|vice president|principal|staff|distinguished|chief|head of|engineering manager|senior manager)\b",
    re.IGNORECASE,
)
_TECH_TITLE_RE = re.compile(
    r"\b(engineer|developer|software|backend|back-end|full\s*stack|frontend|front-end|ai|ml|machine learning|devops|sde|swe|intern|python|java|node|react|cloud|data)\b",
    re.IGNORECASE,
)
_NON_TECH_TITLE_RE = re.compile(
    r"\b(sales|marketing|recruiter|talent acquisition|human resources|legal|counsel|finance|accountant|account executive|business development|customer support|operations manager)\b",
    re.IGNORECASE,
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


def _sanitize_http_url(value: Any) -> str:
    """Return value if it is a valid http(s) URL with a host, else empty string."""
    text = clean_text(value)
    if not text or not is_valid_http_url(text):
        return ""
    return text


def _build_generate_config(model_name: str) -> types.GenerateContentConfig:
    """Build GenerateContentConfig, omitting JSON-mode fields for Gemma models."""
    if model_name.lower().startswith("gemma"):
        return types.GenerateContentConfig(temperature=0.1)
    return types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=BatchEvaluationResponse,
        temperature=0.1,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _parse_batch_response(raw_text: str) -> BatchEvaluationResponse:
    """Parse Gemini/Gemma response text into BatchEvaluationResponse, stripping code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned).strip()
    try:
        return BatchEvaluationResponse.model_validate_json(cleaned)
    except ValueError:
        fenced_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", raw_text)
        if fenced_match:
            candidate = fenced_match.group(1).strip()
            try:
                return BatchEvaluationResponse.model_validate_json(candidate)
            except ValueError:
                pass
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return BatchEvaluationResponse.model_validate_json(cleaned[start : end + 1])
        raise


def _classify_gemini_error(exc: Exception) -> str:
    """Classify Gemini API errors into 'rpm_limit', 'quota_exhausted', 'overloaded', or 'other'."""
    msg = str(exc).lower()
    if "503" in msg or "unavailable" in msg or "overloaded" in msg:
        return "overloaded"
    if "429" in msg or "resource_exhausted" in msg or "rate limit" in msg or "quota" in msg:
        if any(tok in msg for tok in ("per day", "daily", "rpd", "quota exceeded", "billing")):
            return "quota_exhausted"
        return "rpm_limit"
    return "other"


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


def _extract_candidate_url(job: JobDict) -> str:
    """Select the best candidate apply URL from job['url'] or description."""
    raw_url = _sanitize_http_url(job.get("url"))
    if raw_url and not any(domain in raw_url.lower() for domain in _SOCIAL_ONLY_DOMAINS):
        return raw_url

    for match in _URL_RE.findall(clean_text(job.get("description"))):
        candidate = _sanitize_http_url(match.rstrip(".,;:"))
        if candidate and not any(domain in candidate.lower() for domain in _SOCIAL_ONLY_DOMAINS):
            return candidate
    return raw_url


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


def detect_irrelevant_title(title: str) -> str | None:
    """Return a rejection reason for obviously senior/executive or non-tech roles."""
    cleaned = clean_text(title)
    if not cleaned:
        return "missing job title"
    if _SENIOR_TITLE_RE.search(cleaned):
        return f"seniority mismatch: {cleaned}"
    if _NON_TECH_TITLE_RE.search(cleaned) and not _TECH_TITLE_RE.search(cleaned):
        return f"non-engineering role: {cleaned}"
    return None


def source_bucket(source: str) -> str:
    """Normalize a raw collector source string into a high-level source health bucket."""
    lower = clean_text(source).lower()
    if lower.startswith("linkedin"):
        return "linkedin"
    if lower.startswith("telegram"):
        return "telegram"
    if lower.startswith("ats"):
        return "ats"
    if lower == "startup:wellfound":
        return "wellfound"
    if lower == "startup:yc_work_at_a_startup":
        return "yc"
    if lower == "startup:hiringcafe":
        return "hiringcafe"
    if lower.startswith("startup:"):
        return lower.split(":", 1)[1]
    return lower or "other"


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
        batch_size: int = 20,
        max_retries: int = 2,
        inter_batch_delay: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        verify_urls: bool = True,
        url_resolver: Callable[[str], tuple[bool, str]] | None = None,
        url_workers: int = 8,
        url_timeout_seconds: float = 5.0,
    ) -> None:
        self.cfg = load_config_dict(config)
        self.store = SeenJobsStore(seen_path)
        self.batch_size = max(1, batch_size)
        self.max_retries = max(0, max_retries)
        self.inter_batch_delay = max(0.0, inter_batch_delay)
        self.sleep_fn = sleep_fn
        self.verify_urls = verify_urls
        self._custom_url_resolver = url_resolver
        self.url_resolver = url_resolver or resolve_and_verify_url
        self.url_workers = max(1, url_workers)
        self.url_timeout_seconds = max(1.0, url_timeout_seconds)
        self._url_cache: dict[str, tuple[bool, str]] = {}
        self._active_model_index = 0
        self.last_stage1_counts: dict[str, int] = {}
        self.last_passing_counts: dict[str, int] = {}

        scoring_cfg = self.cfg.get("scoring") or {}
        self.min_match_score = int(scoring_cfg.get("min_match_score", 70))
        self.model = str(scoring_cfg.get("gemini_model", "gemini-3.5-flash-lite"))
        raw_fallbacks = scoring_cfg.get(
            "fallback_models",
            ["gemini-2.5-flash"],
        )
        self.fallback_models = [str(m).strip() for m in (raw_fallbacks or []) if str(m).strip()]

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

        for raw_job in jobs:
            if not isinstance(raw_job, dict):
                continue
            job_id = clean_text(raw_job.get("id"))
            if not job_id or job_id in batch_ids or self.store.has_seen(raw_job):
                continue
            batch_ids.add(job_id)

            job: JobDict = {
                "id": job_id,
                "title": clean_text(raw_job.get("title")),
                "company": clean_text(raw_job.get("company")),
                "location": clean_text(raw_job.get("location")),
                "source": clean_text(raw_job.get("source")),
                "url": clean_text(raw_job.get("url")),
                "posted_at": clean_text(raw_job.get("posted_at")),
                "description": clean_text(raw_job.get("description")),
            }

            spam_reason = detect_spam_reason(job)
            if spam_reason is not None:
                spam_rejected.append((job, spam_reason))
                continue

            irrelevant_reason = detect_irrelevant_title(job["title"])
            if irrelevant_reason is not None:
                spam_rejected.append((job, irrelevant_reason))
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
            "3. Keep direct_apply_url as the provided url (already resolved and cleaned) unless the description contains a more direct official ATS/application link.",
            "4. Set one_line_summary to a concise 1-sentence summary of the role and why it fits or does not fit.",
            "5. Preserve the exact job_id for every item.",
            "",
            "Jobs to evaluate:",
        ]

        for job in batch:
            lines.extend(
                [
                    "---",
                    f"job_id: {clean_text(job.get('id'))}",
                    f"source: {clean_text(job.get('source'))}",
                    f"title: {clean_text(job.get('title'))}",
                    f"company: {clean_text(job.get('company'))}",
                    f"location: {clean_text(job.get('location'))}",
                    f"url: {clean_text(job.get('url'))}",
                    f"posted_at: {clean_text(job.get('posted_at'))}",
                    f"description: {clean_text(job.get('description'))[:1200]}",
                ]
            )
        return "\n".join(lines)

    def judge_batch(self, batch: Sequence[JobDict]) -> list[JobEvaluation]:
        """Stage 2: call Gemini with Pydantic response_schema, AFC disabled, and quota-safe fallback."""
        if not batch:
            return []

        prompt = self._build_batch_prompt(batch)
        models = list(dict.fromkeys([self.model, *self.fallback_models]))
        total_models = len(models)
        max_passes = max(1, self.max_retries)
        last_exc: Exception | None = None

        for pass_idx in range(max_passes):
            offset = 0
            while offset < total_models:
                idx = (self._active_model_index + offset) % total_models
                model_name = models[idx]
                gen_config = _build_generate_config(model_name)
                call_prompt = (
                    f'{prompt}\n\nReturn ONLY valid JSON matching {{"evaluations": '
                    f'[{{"job_id": str, "is_legitimate": bool, "scam_reason": str, '
                    f'"match_score": int, "direct_apply_url": str, "one_line_summary": str}}]}}.'
                    if model_name.lower().startswith("gemma")
                    else prompt
                )
                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=call_prompt,
                        config=gen_config,
                    )
                    raw_text = getattr(response, "text", None)
                    if not isinstance(raw_text, str) or not raw_text.strip():
                        raise ValueError(f"Empty response text from Gemini model {model_name}")
                    parsed = _parse_batch_response(raw_text)
                    if not parsed.evaluations:
                        raise ValueError(f"Empty evaluations list from Gemini model {model_name}")
                    self._active_model_index = idx
                    return parsed.evaluations
                except Exception as exc:
                    last_exc = exc
                    err_kind = _classify_gemini_error(exc)

                    # On per-minute RPM 429, pause briefly and retry the same model once
                    # before burning scarce daily RPD on a fallback model.
                    if err_kind == "rpm_limit":
                        logger.warning(
                            "Gemini model %s hit RPM 429 (%s); cooling down 5.0s before retry.",
                            model_name,
                            exc,
                        )
                        self.sleep_fn(5.0)
                        try:
                            response = self.client.models.generate_content(
                                model=model_name,
                                contents=call_prompt,
                                config=gen_config,
                            )
                            raw_text = getattr(response, "text", None)
                            if not isinstance(raw_text, str) or not raw_text.strip():
                                raise ValueError(f"Empty response text from Gemini model {model_name}")
                            parsed = _parse_batch_response(raw_text)
                            if not parsed.evaluations:
                                raise ValueError(f"Empty evaluations list from Gemini model {model_name}")
                            self._active_model_index = idx
                            return parsed.evaluations
                        except Exception as retry_exc:
                            last_exc = retry_exc

                    if offset < total_models - 1:
                        next_idx = (self._active_model_index + offset + 1) % total_models
                        logger.warning(
                            "Gemini model %s failed (%s); falling back to %s.",
                            model_name,
                            last_exc,
                            models[next_idx],
                        )
                    offset += 1

            if pass_idx < max_passes - 1:
                delay = 2.0 * (2**pass_idx)
                logger.warning(
                    "All Gemini models failed on pass %d/%d (%s); retrying in %.1fs.",
                    pass_idx + 1,
                    max_passes,
                    last_exc,
                    delay,
                )
                self.sleep_fn(delay)

        logger.warning("Gemini batch judge failed for %d job(s) across all models: %s", len(batch), last_exc)
        return []

    def resolve_candidate_urls(
        self,
        candidates: Sequence[JobDict],
    ) -> tuple[list[dict[str, Any]], list[JobDict]]:
        """Resolve redirects, strip tracking params, and drop dead URLs before Gemini."""
        if not candidates:
            return [], []

        candidate_urls = [_extract_candidate_url(job) for job in candidates]
        if not self.verify_urls:
            cleaned_jobs: list[dict[str, Any]] = []
            for job, raw_url in zip(candidates, candidate_urls):
                cleaned_url = strip_tracking_params(raw_url) or raw_url
                cleaned_jobs.append({**job, "url": cleaned_url, "resolved_url": cleaned_url})
            return cleaned_jobs, []

        resolved_map = resolve_urls_batch(
            candidate_urls,
            resolver=self._custom_url_resolver,
            cache=self._url_cache,
            max_workers=self.url_workers,
            timeout_seconds=self.url_timeout_seconds,
        )

        alive_jobs: list[dict[str, Any]] = []
        dead_jobs: list[JobDict] = []
        for job, raw_url in zip(candidates, candidate_urls):
            is_alive, resolved_url = resolved_map.get(raw_url, (False, ""))
            if not is_alive or not resolved_url:
                dead_jobs.append(job)
                continue
            alive_jobs.append({**job, "url": resolved_url, "resolved_url": resolved_url})

        return alive_jobs, dead_jobs

    def process(self, jobs: Sequence[JobDict], *, save_seen: bool = True) -> list[dict[str, Any]]:
        """Run Stage 1 + pre-Gemini URL resolution + Stage 2, update seen_jobs.json, and return passing jobs."""
        candidates, spam_rejected = self.prefilter_jobs(jobs)
        alive_candidates, dead_url_rejected = self.resolve_candidate_urls(candidates)

        stage1_counts: dict[str, int] = {}
        for job in alive_candidates:
            bucket = source_bucket(str(job.get("source", "")))
            stage1_counts[bucket] = stage1_counts.get(bucket, 0) + 1
        self.last_stage1_counts = stage1_counts
        logger.info(
            "Stage 1 pre-filter: %d alive candidate(s), %d spam/title rejected, %d dead-URL dropped (from %d input).",
            len(alive_candidates),
            len(spam_rejected),
            len(dead_url_rejected),
            len(jobs),
        )

        evaluations_by_id: dict[str, JobEvaluation] = {}
        for batch_index, start in enumerate(range(0, len(alive_candidates), self.batch_size)):
            if batch_index > 0 and self.inter_batch_delay > 0:
                self.sleep_fn(self.inter_batch_delay)
            batch = alive_candidates[start : start + self.batch_size]
            batch_ids = {job["id"] for job in batch}
            for ev in self.judge_batch(batch):
                if ev.job_id in batch_ids and ev.job_id not in evaluations_by_id:
                    evaluations_by_id[ev.job_id] = ev

        passing: list[dict[str, Any]] = []
        passing_counts: dict[str, int] = {}
        scores_to_record: dict[str, int] = {}
        evaluated_jobs_to_mark: list[JobDict] = []

        for job in alive_candidates:
            ev = evaluations_by_id.get(job["id"])
            if ev is None:
                continue
            evaluated_jobs_to_mark.append(job)
            scores_to_record[job["id"]] = ev.match_score

            if ev.is_legitimate and ev.match_score >= self.min_match_score:
                gemini_url = _sanitize_http_url(ev.direct_apply_url)
                base_url = _sanitize_http_url(job.get("resolved_url") or job.get("url", ""))
                chosen_url = gemini_url or base_url
                safe_url = strip_tracking_params(chosen_url) or chosen_url

                bucket = source_bucket(str(job.get("source", "")))
                passing_counts[bucket] = passing_counts.get(bucket, 0) + 1
                passing.append(
                    {
                        **job,
                        "job_id": ev.job_id,
                        "is_legitimate": ev.is_legitimate,
                        "scam_reason": ev.scam_reason,
                        "match_score": ev.match_score,
                        "direct_apply_url": safe_url,
                        "one_line_summary": ev.one_line_summary,
                    }
                )

        self.last_passing_counts = passing_counts

        if save_seen:
            rejected_all = [job for job, _ in spam_rejected] + dead_url_rejected
            if rejected_all:
                self.store.mark_seen(
                    rejected_all,
                    scores={job["id"]: 0 for job in rejected_all},
                )
            if evaluated_jobs_to_mark:
                self.store.mark_seen(evaluated_jobs_to_mark, scores=scores_to_record)

            # Avoid wiping seen_jobs.json if all candidates failed Gemini evaluation.
            if not alive_candidates or rejected_all or evaluated_jobs_to_mark:
                self.store.save(force=not alive_candidates)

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
