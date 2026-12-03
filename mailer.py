"""Multi-user email delivery via Brevo Transactional REST API."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
import csv
from datetime import date
import html
import io
import logging
from pathlib import Path
import re
import time
from typing import Any

import httpx

from collectors.common import clean_text, get_env_var, request_with_retries

logger = logging.getLogger(__name__)

BREVO_SMTP_URL = "https://api.brevo.com/v3/smtp/email"
BREVO_LIST_CONTACTS_URL = "https://api.brevo.com/v3/contacts/lists/{list_id}/contacts"
MAX_DAILY_EMAILS = 300

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_INACTIVE_STATUSES = {"unsubscribed", "inactive", "false", "0", "no", "disabled", "bounced"}


def _is_valid_email(value: str) -> bool:
    return bool(_EMAIL_RE.match(value.strip()))


def _deduplicate_emails(emails: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for raw in emails:
        cleaned = raw.strip()
        lowered = cleaned.lower()
        if not cleaned or not _is_valid_email(cleaned) or lowered in seen:
            continue
        seen.add(lowered)
        unique.append(cleaned)
    return unique


def _fetch_subscribers_from_csv(
    csv_url: str,
    *,
    client: httpx.Client,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[str]:
    response = request_with_retries(client, "GET", csv_url, max_retries=2, sleep_fn=sleep_fn)
    text = response.text.strip()
    if not text:
        return []

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return []

    field_map = {name.strip().lower(): name for name in reader.fieldnames if name}
    email_col = next(
        (field_map[k] for k in ("email", "email_address", "e-mail", "subscriber_email") if k in field_map),
        None,
    )
    status_col = next(
        (field_map[k] for k in ("status", "active", "subscribed") if k in field_map),
        None,
    )

    emails: list[str] = []
    if email_col:
        for row in reader:
            if status_col:
                status_val = clean_text(row.get(status_col)).lower()
                if status_val in _INACTIVE_STATUSES:
                    continue
            email_val = clean_text(row.get(email_col))
            if _is_valid_email(email_val):
                emails.append(email_val)
    else:
        for row_list in csv.reader(io.StringIO(text)):
            for cell in row_list:
                if _is_valid_email(cell):
                    emails.append(cell.strip())
                    break

    return _deduplicate_emails(emails)


def _fetch_subscribers_from_brevo_list(
    api_key: str,
    list_id: str,
    *,
    client: httpx.Client,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[str]:
    emails: list[str] = []
    offset = 0
    limit = 500
    url = BREVO_LIST_CONTACTS_URL.format(list_id=list_id.strip())
    headers = {"api-key": api_key, "Accept": "application/json"}

    while True:
        response = request_with_retries(
            client,
            "GET",
            url,
            headers=headers,
            params={"limit": limit, "offset": offset},
            max_retries=2,
            sleep_fn=sleep_fn,
        )
        payload = response.json()
        contacts = payload.get("contacts", []) if isinstance(payload, dict) else []
        if not contacts:
            break

        for contact in contacts:
            if not isinstance(contact, dict):
                continue
            if contact.get("emailBlacklisted"):
                continue
            email_val = clean_text(contact.get("email"))
            if _is_valid_email(email_val):
                emails.append(email_val)

        if len(contacts) < limit:
            break
        offset += limit

    return _deduplicate_emails(emails)


def fetch_active_subscribers(
    *,
    csv_url: str | None = None,
    brevo_api_key: str | None = None,
    brevo_list_id: str | None = None,
    sender_email: str | None = None,
    dotenv_path: str | Path = ".env",
    client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Fetch active subscriber emails from CSV or Brevo list, falling back to SENDER_EMAIL."""
    resolved_csv = (csv_url if csv_url is not None else get_env_var("SUBSCRIBERS_CSV_URL", dotenv_path)).strip()
    resolved_key = (brevo_api_key if brevo_api_key is not None else get_env_var("BREVO_API_KEY", dotenv_path)).strip()
    resolved_list = (brevo_list_id if brevo_list_id is not None else get_env_var("BREVO_LIST_ID", dotenv_path)).strip()
    resolved_sender = (sender_email if sender_email is not None else get_env_var("SENDER_EMAIL", dotenv_path)).strip()

    owns_client = client is None
    active_client = client or httpx.Client(timeout=20.0, follow_redirects=True)
    subscribers: list[str] = []

    try:
        if resolved_csv:
            try:
                subscribers = _fetch_subscribers_from_csv(resolved_csv, client=active_client, sleep_fn=sleep_fn)
            except Exception as exc:
                logger.warning("Failed to fetch subscribers from SUBSCRIBERS_CSV_URL: %s", exc)

        if not subscribers and resolved_key and resolved_list:
            try:
                subscribers = _fetch_subscribers_from_brevo_list(
                    resolved_key,
                    resolved_list,
                    client=active_client,
                    sleep_fn=sleep_fn,
                )
            except Exception as exc:
                logger.warning("Failed to fetch subscribers from Brevo list %s: %s", resolved_list, exc)
    finally:
        if owns_client:
            active_client.close()

    if not subscribers and _is_valid_email(resolved_sender):
        logger.info("No external subscribers found; falling back to SENDER_EMAIL.")
        return [resolved_sender]

    return subscribers


def _source_group_label(source: str) -> str:
    lower = clean_text(source).lower()
    if lower.startswith("linkedin"):
        return "LinkedIn"
    if lower.startswith("telegram:"):
        return "Telegram Channels"
    if lower.startswith("ats:"):
        return "Company ATS Boards"
    if lower.startswith("startup:"):
        return "Startup Job Sites"
    return "Other Sources"


def group_jobs_by_domain(jobs: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group approved jobs by high-level source domain."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for job in jobs:
        grouped[_source_group_label(str(job.get("source", "")))].append(job)
    return dict(grouped)


def format_digest_html(jobs: Sequence[dict[str, Any]], *, unsubscribe_url: str = "") -> str:
    """Format approved jobs grouped by domain/source into a responsive HTML email."""
    grouped = group_jobs_by_domain(jobs)
    sections_html: list[str] = []

    for group_name, group_jobs in grouped.items():
        cards: list[str] = []
        for job in group_jobs:
            title = html.escape(clean_text(job.get("title")) or "Untitled Role")
            company = html.escape(clean_text(job.get("company")) or "Unknown")
            location = html.escape(clean_text(job.get("location")) or "Location not specified")
            source = html.escape(clean_text(job.get("source")))
            score = int(job.get("match_score", 0))
            apply_url = html.escape(clean_text(job.get("direct_apply_url") or job.get("url")))
            summary = html.escape(clean_text(job.get("one_line_summary")))

            cards.append(
                "<div style=\"border:1px solid #e2e8f0;border-radius:8px;padding:14px 16px;margin-bottom:12px;background:#ffffff;\">"
                f"<div style=\"font-size:15px;font-weight:600;color:#0f172a;\">"
                f"<span style=\"display:inline-block;background:#eef2ff;color:#3730a3;padding:2px 8px;border-radius:999px;font-size:12px;margin-right:8px;\">{score}/100</span>"
                f"{title}</div>"
                f"<div style=\"font-size:13px;color:#475569;margin-top:4px;\">{company} &middot; {location} &middot; <code>{source}</code></div>"
                + (f"<p style=\"font-size:13px;color:#334155;margin:8px 0 10px 0;\">{summary}</p>" if summary else "")
                + (
                    f"<a href=\"{apply_url}\" style=\"display:inline-block;background:#2563eb;color:#ffffff;text-decoration:none;padding:7px 14px;border-radius:6px;font-size:13px;font-weight:500;\">Apply Directly</a>"
                    if apply_url
                    else ""
                )
                + "</div>"
            )

        sections_html.append(
            f"<h2 style=\"font-size:16px;color:#1e293b;border-bottom:2px solid #e2e8f0;padding-bottom:6px;margin:22px 0 12px 0;\">{html.escape(group_name)} ({len(group_jobs)})</h2>"
            + "".join(cards)
        )

    unsub_html = (
        f"You can <a href=\"{html.escape(unsubscribe_url)}\" style=\"color:#475569;\">unsubscribe here</a>."
        if unsubscribe_url
        else "To unsubscribe from Daily Dev Job Radar, reply to this email or remove your address from the subscriber list."
    )

    return (
        "<!doctype html><html><body style=\"margin:0;padding:0;background:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;\">"
        "<div style=\"max-width:640px;margin:0 auto;padding:24px 16px;\">"
        "<div style=\"background:#0f172a;color:#f8fafc;padding:20px 24px;border-radius:10px;\">"
        f"<h1 style=\"margin:0;font-size:20px;\">Daily Dev Job Radar &mdash; {date.today().isoformat()}</h1>"
        f"<p style=\"margin:6px 0 0 0;font-size:13px;color:#cbd5e1;\">{len(jobs)} verified, entry-level role(s) matched your profile today.</p>"
        "</div>"
        + "".join(sections_html)
        + "<hr style=\"border:none;border-top:1px solid #e2e8f0;margin:24px 0 12px 0;\">"
        + f"<p style=\"font-size:12px;color:#64748b;line-height:1.5;\">{unsub_html}</p>"
        "</div></body></html>"
    )


def format_digest_text(jobs: Sequence[dict[str, Any]]) -> str:
    """Plain-text fallback for the daily digest email."""
    if not jobs:
        return "No new matching jobs found today."
    grouped = group_jobs_by_domain(jobs)
    lines = [f"Daily Dev Job Radar — {date.today().isoformat()} ({len(jobs)} match(es))", ""]
    for group_name, group_jobs in grouped.items():
        lines.append(f"== {group_name} ==")
        for job in group_jobs:
            url = clean_text(job.get("direct_apply_url") or job.get("url"))
            lines.append(
                f"- [{job.get('match_score', 0)}/100] {job.get('title', '')} @ {job.get('company', '')} "
                f"({job.get('location', '')}) -> {url}"
            )
            if job.get("one_line_summary"):
                lines.append(f"  {job['one_line_summary']}")
        lines.append("")
    lines.append("To unsubscribe, reply to this email or remove your address from the subscriber list.")
    return "\n".join(lines)


def send_daily_digest(
    jobs: Sequence[dict[str, Any]],
    *,
    subscribers: Sequence[str] | None = None,
    brevo_api_key: str | None = None,
    sender_email: str | None = None,
    sender_name: str = "Daily Dev Job Radar",
    csv_url: str | None = None,
    brevo_list_id: str | None = None,
    dotenv_path: str | Path = ".env",
    max_daily_emails: int = MAX_DAILY_EMAILS,
    send_delay_seconds: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
    client: httpx.Client | None = None,
) -> int:
    """Send individualized Brevo transactional emails; returns count of successful sends."""
    if not jobs:
        logger.info("Zero new matching jobs today; skipping email delivery.")
        return 0

    resolved_key = (brevo_api_key if brevo_api_key is not None else get_env_var("BREVO_API_KEY", dotenv_path)).strip()
    resolved_sender = (sender_email if sender_email is not None else get_env_var("SENDER_EMAIL", dotenv_path)).strip()

    if not resolved_key:
        raise ValueError("BREVO_API_KEY is required to send emails via Brevo.")
    if not _is_valid_email(resolved_sender):
        raise ValueError("A valid SENDER_EMAIL is required to send emails via Brevo.")

    owns_client = client is None
    active_client = client or httpx.Client(timeout=20.0, follow_redirects=True)
    sent_count = 0

    try:
        recipients = (
            _deduplicate_emails(subscribers)
            if subscribers is not None
            else fetch_active_subscribers(
                csv_url=csv_url,
                brevo_api_key=resolved_key,
                brevo_list_id=brevo_list_id,
                sender_email=resolved_sender,
                dotenv_path=dotenv_path,
                client=active_client,
                sleep_fn=sleep_fn,
            )
        )

        if not recipients:
            logger.info("No valid recipients found; skipping email delivery.")
            return 0

        if len(recipients) > max_daily_emails:
            logger.warning(
                "Subscriber count (%d) exceeds Brevo free-tier cap (%d/day); capping sends.",
                len(recipients),
                max_daily_emails,
            )
            recipients = recipients[:max_daily_emails]

        subject = f"Daily Dev Job Radar: {len(jobs)} Match(es) ({date.today().isoformat()})"
        html_body = format_digest_html(jobs)
        text_body = format_digest_text(jobs)
        headers = {
            "api-key": resolved_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        for index, recipient in enumerate(recipients):
            if index > 0 and send_delay_seconds > 0:
                sleep_fn(send_delay_seconds)

            payload = {
                "sender": {"name": sender_name, "email": resolved_sender},
                "to": [{"email": recipient}],
                "subject": subject,
                "htmlContent": html_body,
                "textContent": text_body,
            }
            try:
                request_with_retries(
                    active_client,
                    "POST",
                    BREVO_SMTP_URL,
                    headers=headers,
                    json=payload,
                    max_retries=2,
                    sleep_fn=sleep_fn,
                )
                sent_count += 1
            except Exception as exc:
                logger.warning("Failed to send digest to %s: %s", recipient, exc)
                continue
    finally:
        if owns_client:
            active_client.close()

    logger.info("Delivered daily digest to %d/%d recipient(s).", sent_count, len(recipients))
    return sent_count
