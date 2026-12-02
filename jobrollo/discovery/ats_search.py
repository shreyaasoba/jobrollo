"""Discovery via the ATS boards' own PUBLIC APIs — no scraping, no login, no third party.

Greenhouse, Lever, and Ashby each publish a job board API per company:
  * Greenhouse: https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true
  * Lever:      https://api.lever.co/v0/postings/{slug}?mode=json
  * Ashby:      https://api.ashbyhq.com/posting-api/job-board/{slug}
Workday career sites are searched through the same JSON endpoint their own page uses
(see `workday.py`); JobRollo can find those roles but cannot fill Workday forms.

You give JobRollo a list of company slugs (companies.txt) and your keywords; it queries
each company's public board and returns roles whose title matches. This is deliberate: it
keeps discovery on documented public APIs instead of scraping aggregators, and it biases
toward *direct employers* rather than staffing-firm reposts.
"""
from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import httpx

DESCRIPTION_LIMIT = 8000


@dataclass
class Job:
    company: str
    title: str
    location: str
    ats: str
    url: str
    posted_at: str = ""        # ISO-8601 UTC; "" when the board doesn't say
    description: str = ""      # plain text, trimmed to DESCRIPTION_LIMIT
    country_hint: str = ""     # structured country from the board, when it gives one
    tags: list[str] = field(default_factory=list)   # from companies.txt (size, nonprofit, ...)
    board_slug: str = ""       # the companies.txt slug, used to find the application form

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Company:
    """One companies.txt line: `<ats> <slug> [tag ...] [| Display Name]`."""
    ats: str
    slug: str
    tags: list[str] = field(default_factory=list)
    name: str = ""

    @property
    def display(self) -> str:
        return self.name or self.slug.split("/")[0].split(".")[0].replace("-", " ").title()


def parse_companies(lines) -> list[Company]:
    """Tags are bare words or key=value, e.g. `greenhouse tempus size=large health`."""
    out = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = ""
        if "|" in line:
            line, name = (p.strip() for p in line.split("|", 1))
        parts = line.split()
        out.append(Company(parts[0].lower(), parts[1], parts[2:], name))
    return out


def load_companies(path: str) -> list[Company]:
    with open(path) as f:
        return parse_companies(f)


def parse_terms(raw) -> list[str]:
    """Accept a list, or an OR-statement string like 'AI OR LLM OR Healthcare'.

    Both of these mean the same thing (match ANY term):
        ["AI Engineer", "LLM Engineer", "Healthcare AI"]
        "AI Engineer OR LLM Engineer OR Healthcare AI"
        "AI Engineer, LLM Engineer, Healthcare AI"
    """
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    parts = re.split(r"\s+OR\s+|,", str(raw), flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


def _match(title: str, keywords: list[str]) -> bool:
    """OR semantics: a title matches if it contains ANY of the terms."""
    t = title.lower()
    return any(re.search(re.escape(k.lower()), t) for k in keywords)


def _location_ok(location: str, wanted: list[str], remote_ok: bool) -> bool:
    """Empty `wanted` = accept anywhere. 'remote' in the posting always passes if remote_ok."""
    loc = (location or "").lower()
    if remote_ok and "remote" in loc:
        return True
    if not wanted:
        return True
    return any(w.lower() in loc for w in wanted)


def html_to_text(raw: str) -> str:
    """Greenhouse returns entity-escaped HTML; unescape twice, then drop tags."""
    text = html.unescape(html.unescape(raw or ""))
    text = re.sub(r"<(br|/p|/li|/h\d)[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()[:DESCRIPTION_LIMIT]


def _iso(value) -> str:
    """Normalize an ISO string or epoch-milliseconds int to ISO-8601 UTC."""
    if value in (None, ""):
        return ""
    try:
        if isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(value / 1000, tz=timezone.utc)
        else:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError, OSError):
        return ""


# Last failure per URL, so `verify-companies` can say *why* a board returned nothing.
LAST_ERROR: dict[str, str] = {}


def _get_json(url: str, attempts: int = 2):
    """GET JSON with a generous timeout (big boards with descriptions are several MB)."""
    for _ in range(attempts):
        try:
            r = httpx.get(url, timeout=60, follow_redirects=True)
            if r.status_code == 404:
                LAST_ERROR[url] = "HTTP 404 (board not found)"
                return None
            r.raise_for_status()
            LAST_ERROR.pop(url, None)
            return r.json()
        except Exception as e:  # noqa: BLE001
            LAST_ERROR[url] = f"{type(e).__name__}: {e}"[:120]
    return None


def _greenhouse(c: Company, keywords: list[str]) -> list[Job]:
    data = _get_json(f"https://boards-api.greenhouse.io/v1/boards/{c.slug}/jobs?content=true")
    jobs = []
    for j in (data or {}).get("jobs", []):
        if _match(j.get("title", ""), keywords):
            jobs.append(Job(c.display, j["title"], j.get("location", {}).get("name", ""),
                            "greenhouse", j["absolute_url"],
                            # updated_at moves on every edit; first_published is the real date
                            posted_at=_iso(j.get("first_published") or j.get("updated_at")),
                            description=html_to_text(j.get("content", ""))))
    return jobs


def _lever(c: Company, keywords: list[str]) -> list[Job]:
    data = _get_json(f"https://api.lever.co/v0/postings/{c.slug}?mode=json")
    if not data:  # EU-hosted Lever accounts (e.g. Mistral) live on a separate API
        data = _get_json(f"https://api.eu.lever.co/v0/postings/{c.slug}?mode=json")
    jobs = []
    for j in data if isinstance(data, list) else []:
        if _match(j.get("text", ""), keywords):
            lists = "\n".join(f"{x.get('text', '')}\n{html_to_text(x.get('content', ''))}"
                              for x in j.get("lists", []))
            desc = f"{j.get('descriptionPlain', '')}\n{lists}\n{j.get('additionalPlain', '')}"
            jobs.append(Job(c.display, j["text"],
                            j.get("categories", {}).get("location", ""),
                            "lever", j["hostedUrl"],
                            posted_at=_iso(j.get("createdAt")),
                            description=desc.strip()[:DESCRIPTION_LIMIT],
                            country_hint=j.get("country") or ""))
    return jobs


def _ashby(c: Company, keywords: list[str]) -> list[Job]:
    data = _get_json(f"https://api.ashbyhq.com/posting-api/job-board/{c.slug}")
    jobs = []
    for j in (data or {}).get("jobs", []):
        if _match(j.get("title", ""), keywords):
            locs = [j.get("location", "")] + [s.get("location", "")
                                              for s in j.get("secondaryLocations", []) or []]
            if j.get("isRemote") and "remote" not in " ".join(locs).lower():
                locs.append("Remote")
            country = (((j.get("address") or {}).get("postalAddress") or {})
                       .get("addressCountry") or "")
            jobs.append(Job(c.display, j["title"], " / ".join(x for x in locs if x),
                            "ashby", j.get("jobUrl") or j.get("applyUrl", ""),
                            posted_at=_iso(j.get("publishedAt")),
                            description=(j.get("descriptionPlain")
                                         or html_to_text(j.get("descriptionHtml", "")))
                            [:DESCRIPTION_LIMIT],
                            country_hint=country))
    return jobs


def _workday(c: Company, keywords: list[str]) -> list[Job]:
    from .workday import search  # local import keeps the core boards dependency-light
    return search(c, keywords)


BOARD_FROM_URL = [
    ("greenhouse", re.compile(r"https?://(?:job-boards|boards)(?:\.eu)?\.greenhouse\.io/"
                              r"(?:embed/job_app\?for=)?([A-Za-z0-9_-]+)")),
    ("lever", re.compile(r"https?://jobs(?:\.eu)?\.lever\.co/([A-Za-z0-9_.-]+)")),
    ("ashby", re.compile(r"https?://jobs\.ashbyhq\.com/([A-Za-z0-9_.%-]+)")),
]


def board_from_url(url: str) -> tuple[str, str] | None:
    """(ats, slug) of the company board a job URL lives on, or None."""
    for ats, pat in BOARD_FROM_URL:
        m = pat.match(url or "")
        if m:
            return ats, m.group(1)
    return None


LEARNED_HEADER = "# ---- Learned automatically from JSearch results (apply links on these boards) ----"


def learn_companies(path: str, jobs: list[dict], known: list[Company]) -> list[str]:
    """Append boards seen in market results to companies.txt. Returns the new lines."""
    have = {(c.ats, c.slug.lower()) for c in known}
    with open(path) as f:   # include commented-out (pruned) lines so they aren't re-added
        have |= {(m.group(1), m.group(2).lower()) for m in
                 re.finditer(r"^#?.*?\b(greenhouse|lever|ashby)\s+(\S+)", f.read(), re.M)}
    new = []
    for j in jobs:
        board = board_from_url(j.get("url", ""))
        if not board or (board[0], board[1].lower()) in have:
            continue
        have.add((board[0], board[1].lower()))
        tags = [t for t in j.get("tags", []) if t == "nonprofit" or t.startswith("size=")]
        name = re.sub(r"[|#\n]", " ", j.get("company", "")).strip()
        new.append(" ".join([board[0], board[1], *tags]) + (f" | {name}" if name else ""))
    if new:
        with open(path) as f:
            text = f.read()
        with open(path, "a") as f:
            if LEARNED_HEADER not in text:
                f.write(f"\n{LEARNED_HEADER}\n")
            f.write("\n".join(new) + "\n")
    return new


def board_urls(c: Company) -> list[str]:
    """The API URLs a board is fetched from (for error reporting)."""
    return {"greenhouse": [f"https://boards-api.greenhouse.io/v1/boards/{c.slug}/jobs?content=true"],
            "lever": [f"https://api.lever.co/v0/postings/{c.slug}?mode=json",
                      f"https://api.eu.lever.co/v0/postings/{c.slug}?mode=json"],
            "ashby": [f"https://api.ashbyhq.com/posting-api/job-board/{c.slug}"]}.get(c.ats, [])


FETCHERS = {"greenhouse": _greenhouse, "lever": _lever, "ashby": _ashby, "workday": _workday}

# Forms JobRollo can fill. Everything else (Workday, aggregator links) is "apply by hand".
AUTO_ATS = {"greenhouse", "lever", "ashby"}


def discover(companies, keywords, *, locations=None, remote_ok: bool = True,
             max_per_source: int = 50, on_company=None, workers: int = 8) -> list[Job]:
    """companies: list of Company (or (ats, slug) tuples). Returns matching Jobs, deduped by url.

    `keywords` and `locations` may be lists or OR-statement strings — both are parsed with
    OR semantics (match ANY). Empty locations = anywhere. `on_company(company, n_jobs)` is
    called after each board, for progress output.
    """
    from concurrent.futures import ThreadPoolExecutor

    terms = parse_terms(keywords)
    wanted_locs = parse_terms(locations)
    seen: set[str] = set()
    out: list[Job] = []
    comps = [Company(*c) if isinstance(c, tuple) else c for c in companies]
    comps = [c for c in comps if FETCHERS.get(c.ats)]

    def fetch_one(c):
        try:
            return FETCHERS[c.ats](c, terms)
        except Exception:  # noqa: BLE001 — one broken board must not stop the search
            return []

    # Boards are independent HTTP calls: fetch 8 at a time, then merge in list order.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fetch_one, comps))
    for c, found in zip(comps, results):
        for job in found[:max_per_source]:
            if job.url and job.url not in seen and _location_ok(job.location, wanted_locs, remote_ok):
                job.tags = list(c.tags)
                job.board_slug = c.slug
                seen.add(job.url)
                out.append(job)
        if on_company:
            on_company(c, len(found))
    return out
