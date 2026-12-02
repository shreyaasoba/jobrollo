"""Workday discovery (search only — JobRollo does not fill Workday forms).

Every Workday career site's own page loads its listings from a JSON endpoint:

    POST https://{tenant}.wdN.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs

A companies.txt line names the host and site from the careers URL, e.g. for
https://acme.wd5.myworkdayjobs.com/en-US/External the line is

    workday acme.wd5.myworkdayjobs.com/External size=large nonprofit

Workday only says "Posted Today / Yesterday / N Days Ago", so posting times are
approximate (start of that day); the detail call gives the exact start date when present.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import httpx

from .ats_search import DESCRIPTION_LIMIT, Company, Job, _iso, _match, html_to_text

PAGE = 20
MAX_PAGES = 3
# Only fetch full descriptions for recent postings; older ones are dropped by the batch anyway.
DETAIL_MAX_DAYS = 3


def _split(slug: str) -> tuple[str, str, str]:
    host, _, site = slug.partition("/")
    site = re.sub(r"^[a-z]{2}-[A-Z]{2}/", "", site).strip("/")   # drop a locale like en-US/
    return host, host.split(".")[0], site


def posted_days_ago(text: str) -> int | None:
    t = (text or "").lower()
    if "today" in t or "just posted" in t:
        return 0
    if "yesterday" in t:
        return 1
    m = re.search(r"(\d+)\+?\s*days?\s*ago", t)
    return int(m.group(1)) if m else None


def search(c: Company, keywords: list[str], now: datetime | None = None) -> list[Job]:
    host, tenant, site = _split(c.slug)
    base = f"https://{host}/wday/cxs/{tenant}/{site}"
    now = now or datetime.now(timezone.utc)
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    jobs: dict[str, Job] = {}
    with httpx.Client(timeout=20, headers=headers) as client:
        for term in keywords:
            for page in range(MAX_PAGES):
                try:
                    r = client.post(f"{base}/jobs", json={"appliedFacets": {}, "limit": PAGE,
                                                          "offset": page * PAGE,
                                                          "searchText": term})
                    r.raise_for_status()
                    postings = r.json().get("jobPostings", [])
                except Exception:
                    break
                for p in postings:
                    path = p.get("externalPath", "")
                    if not path or not _match(p.get("title", ""), keywords):
                        continue
                    url = f"https://{host}/{site}{path}"
                    if url in jobs:
                        continue
                    days = posted_days_ago(p.get("postedOn", ""))
                    posted = ""
                    if days is not None:
                        day = (now - timedelta(days=days)).replace(hour=0, minute=0, second=0,
                                                                   microsecond=0)
                        posted = day.isoformat()
                    job = Job(c.display, p["title"], p.get("locationsText", ""), "workday", url,
                              posted_at=posted)
                    if days is not None and days <= DETAIL_MAX_DAYS:
                        _add_detail(client, f"{base}{path}", job)
                    jobs[url] = job
                if len(postings) < PAGE:
                    break
    return list(jobs.values())


def _add_detail(client: httpx.Client, url: str, job: Job) -> None:
    try:
        r = client.get(url)
        r.raise_for_status()
        info = r.json().get("jobPostingInfo", {})
    except Exception:
        return
    job.description = html_to_text(info.get("jobDescription", ""))[:DESCRIPTION_LIMIT]
    job.country_hint = (info.get("country") or {}).get("descriptor", "")
    # The list view says "3 Locations" for multi-site roles; the detail names the primary one.
    if info.get("location") and (not job.location or re.fullmatch(r"\d+ Locations?",
                                                                    job.location.strip())):
        job.location = info["location"]
    if info.get("startDate"):
        job.posted_at = _iso(info["startDate"]) or job.posted_at
