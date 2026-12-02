"""Whole-market discovery through job-search APIs: JSearch and Adzuna.

The company boards in companies.txt only cover employers you list. These two services
search every employer they index, filtered by title, country and posting age:

  * JSearch (RapidAPI; Google for Jobs data — LinkedIn, Indeed, company sites).
    Key in env var JSEARCH_API_KEY. Countries: any (us, gb, nl, in, ae, bh).
  * Adzuna (free key from developer.adzuna.com). Env vars ADZUNA_APP_ID, ADZUNA_APP_KEY.
    Countries: us, gb, nl, in (no Gulf coverage). Descriptions are ~500-character snippets.

JobRollo never logs in to or automates LinkedIn/Indeed. A role found here is filled
automatically only when its apply link is a Greenhouse, Lever or Ashby form; anything
else goes into the batch as "apply by hand" with the link.
"""
from __future__ import annotations

import os
import re

import httpx

from .ats_search import DESCRIPTION_LIMIT, Job, _iso

COUNTRY_PARAM = {"US": "us", "UK": "gb", "NL": "nl", "IN": "in", "AE": "ae", "BH": "bh"}
ADZUNA_COUNTRIES = {"US", "UK", "NL", "IN"}

ATS_LINKS = [
    ("greenhouse", re.compile(r"https?://(job-boards|boards)(\.eu)?\.greenhouse\.io/[^\s\"']+")),
    ("lever", re.compile(r"https?://jobs(\.eu)?\.lever\.co/[^\s\"']+")),
    ("ashby", re.compile(r"https?://jobs\.ashbyhq\.com/[^\s\"']+")),
]


def ats_of(url: str) -> str:
    for ats, pat in ATS_LINKS:
        if pat.match(url or ""):
            return ats
    return ""


def name_matches(name: str, terms: list[str]) -> bool:
    """Whole-word match, so "EY" doesn't hit "Disney" and "Intel" doesn't hit "Intelligence"."""
    return any(re.search(r"(?<![a-z0-9])" + re.escape(t.lower()) + r"(?![a-z0-9])",
                         (name or "").lower()) for t in terms)


# Staffing vendors and repost boards whose listings are mostly contract / C2C work. Skipped
# only when `aggregators.exclude_staffing_vendors: true`; `aggregators.exclude_employers` from
# secret.yaml is always applied.
DEFAULT_EXCLUDE = [
    "Dice", "Jobot", "CyberCoders", "Insight Global", "Robert Half", "TEKsystems", "Randstad",
    "Adecco", "Kforce", "Apex Systems", "Aerotek", "Kelly Services", "Experis", "Akkodis",
    "Modis", "Collabera", "Mindlance", "Diverse Lynx", "Cynet Systems", "Motion Recruitment",
    "Hays", "Beacon Hill", "Vaco", "Judge Group", "Synergis", "NPAworldwide", "Client Server",
    "Hackajob", "Jobleads",
]


def _excluded(employer: str, exclude: list[str]) -> bool:
    return name_matches(employer, exclude)


class Budget:
    """Caps API requests per run (JSearch's free tier is ~200 requests a month)."""

    def __init__(self, limit: int):
        self.limit, self.used = limit, 0

    def take(self) -> bool:
        if self.used >= self.limit:
            return False
        self.used += 1
        return True


# ---- JSearch ----------------------------------------------------------------------------

def jsearch(cfg: dict, countries: list[str], exclude: list[str], log=print) -> list[Job]:
    key = os.environ.get(cfg.get("api_key_env", "JSEARCH_API_KEY"), "")
    if not key:
        log("  JSearch: skipped (set the JSEARCH_API_KEY environment variable)")
        return []
    host = cfg.get("host", "jsearch.p.rapidapi.com")
    # JSearch retired /search in late 2026 (it now answers 404); /search-v2 replaced it.
    endpoint = cfg.get("endpoint", "search-v2").strip("/")
    headers = {"X-RapidAPI-Key": key, "X-RapidAPI-Host": host}
    budget = Budget(int(cfg.get("max_requests_per_batch", 15)))
    jobs: list[Job] = []
    with httpx.Client(timeout=60, headers=headers) as client:
        for country in countries:
            for query in (cfg.get("queries") or {}).get(country, []):
                if not budget.take():
                    log(f"  JSearch: request cap ({budget.limit}) reached")
                    return jobs
                params = {"query": query, "page": 1, "num_pages": int(cfg.get("pages", 1)),
                          "date_posted": cfg.get("date_posted", "3days"),
                          "country": COUNTRY_PARAM.get(country, "us")}
                try:
                    r = client.get(f"https://{host}/{endpoint}", params=params)
                    r.raise_for_status()
                    data = r.json().get("data") or []
                    if isinstance(data, dict):     # search-v2: {"jobs": [...], "cursor": ...}
                        data = data.get("jobs") or []
                except Exception as e:  # noqa: BLE001
                    log(f"  JSearch {country} '{query}': {type(e).__name__}: {str(e)[:100]}")
                    continue
                found = [j for j in (parse_jsearch(d) for d in data)
                         if j and not _excluded(j.company, exclude)]
                log(f"  JSearch {country:2} {query}: {len(found)}")
                jobs += found
    log(f"  JSearch: {budget.used} requests used")
    return jobs


def parse_jsearch(d: dict) -> Job | None:
    title, employer = d.get("job_title") or "", d.get("employer_name") or ""
    if not title:
        return None
    # Prefer a direct Greenhouse/Lever/Ashby link among the apply options: those auto-fill.
    links = [d.get("job_apply_link") or ""] + [o.get("apply_link") or ""
                                               for o in d.get("apply_options") or []]
    url, ats = next(((u, ats_of(u)) for u in links if ats_of(u)), (links[0], ""))
    if not url:
        return None
    loc = ", ".join(x for x in (d.get("job_city"), d.get("job_state"), d.get("job_country"))
                    if x)
    if d.get("job_is_remote"):
        loc = f"Remote - {d.get('job_country') or ''}".strip(" -") + (f" / {loc}" if loc else "")
    posted = d.get("job_posted_at_datetime_utc") or ""
    if not posted and d.get("job_posted_at_timestamp"):
        posted = int(d["job_posted_at_timestamp"]) * 1000
    return Job(employer, title, loc, ats or "jsearch", url, posted_at=_iso(posted),
               description=(d.get("job_description") or "")[:DESCRIPTION_LIMIT],
               country_hint=d.get("job_country") or "",
               tags=[f"via={d.get('job_publisher') or 'jsearch'}"])


# ---- Adzuna -----------------------------------------------------------------------------

def adzuna(cfg: dict, countries: list[str], exclude: list[str], log=print) -> list[Job]:
    app_id = os.environ.get(cfg.get("app_id_env", "ADZUNA_APP_ID"), "")
    app_key = os.environ.get(cfg.get("app_key_env", "ADZUNA_APP_KEY"), "")
    if not (app_id and app_key):
        log("  Adzuna: skipped (set ADZUNA_APP_ID and ADZUNA_APP_KEY environment variables)")
        return []
    budget = Budget(int(cfg.get("max_requests_per_batch", 30)))
    jobs: list[Job] = []
    with httpx.Client(timeout=60) as client:
        for country in countries:
            if country not in ADZUNA_COUNTRIES:
                continue
            for query in (cfg.get("queries") or {}).get(country, []):
                per_page = int(cfg.get("results_per_page", 50))
                found: list[Job] = []
                for page in range(1, int(cfg.get("pages", 1)) + 1):
                    if not budget.take():
                        log(f"  Adzuna: request cap ({budget.limit}) reached")
                        return jobs + found
                    params = {"app_id": app_id, "app_key": app_key, "title_only": query,
                              "max_days_old": int(cfg.get("max_days_old", 2)),
                              "results_per_page": per_page,
                              "sort_by": "date", "content-type": "application/json"}
                    url = (f"https://api.adzuna.com/v1/api/jobs/{COUNTRY_PARAM[country]}"
                           f"/search/{page}")
                    try:
                        r = client.get(url, params=params)
                        r.raise_for_status()
                        data = r.json().get("results") or []
                    except Exception as e:  # noqa: BLE001
                        log(f"  Adzuna {country} '{query}': {type(e).__name__}: {str(e)[:100]}")
                        break
                    found += [j for j in (parse_adzuna(d, country) for d in data)
                              if j and not _excluded(j.company, exclude)]
                    if len(data) < per_page:
                        break      # last page
                log(f"  Adzuna  {country:2} {query}: {len(found)}")
                jobs += found
    return jobs


def parse_adzuna(d: dict, country: str) -> Job | None:
    title = re.sub(r"<[^>]+>", "", d.get("title") or "")
    url = d.get("redirect_url") or ""
    if not title or not url:
        return None
    loc = (d.get("location") or {}).get("display_name", "")
    return Job((d.get("company") or {}).get("display_name", ""), title, loc, "adzuna", url,
               posted_at=_iso(d.get("created")),
               description=re.sub(r"<[^>]+>", "", d.get("description") or ""),
               country_hint=country, tags=["via=adzuna"])


def search_all(agg_cfg: dict, countries: list[str], log=print) -> list[Job]:
    exclude = ((DEFAULT_EXCLUDE if agg_cfg.get("exclude_staffing_vendors") else [])
               + (agg_cfg.get("exclude_employers") or []))
    jobs: list[Job] = []
    if (agg_cfg.get("jsearch") or {}).get("enabled"):
        jobs += jsearch(agg_cfg["jsearch"], countries, exclude, log)
    if (agg_cfg.get("adzuna") or {}).get("enabled"):
        jobs += adzuna(agg_cfg["adzuna"], countries, exclude, log)
    return jobs
