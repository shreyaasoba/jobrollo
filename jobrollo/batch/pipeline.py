"""Build one batch: screen every discovered role, score the survivors, pick the best N.

Selection order (each step only adds roles not already picked, best fit first):
  1. posted within the first window (e.g. 24h) and fit >= min_fit
  2. posted within each later window (e.g. 48h) and fit >= min_fit
  3. if `fill_to_size`, the best remaining roles in any window, to reach the batch size
US nonprofits get a score boost, and no company gets more than `max_per_company` slots.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from datetime import datetime, timezone

from ..discovery import AUTO_ATS
from ..discovery.ats_search import _match
from ..discovery.aggregators import name_matches
from ..tracker import pair_key, url_key
from .geo import resolve_country
from .rules import (blocker, cap_exempt, company_size, is_contract, level_ok, years_required,
                    looks_like_startup, resolve_track)
from .scoring import keyword_score, llm_score

DEFAULTS = {
    "size": 20,
    "windows_hours": [24, 48],
    # Roles listed on a company's own board are live, so they may be older than market
    # (JSearch/Adzuna) roles, which go stale; fresher roles are still picked first.
    "board_max_age_days": 30,
    "min_fit": 60,
    "fill_to_size": True,
    "max_per_company": 3,
    "llm_scoring": True,
    "llm_candidates": 60,
    "nonprofit_us_boost": 10,
    "countries": ["US", "UK", "NL", "AE", "IN", "BH"],
    "default_company_size": "mid",
    "allow_staff": False,
    "large_company_allow": [],
    "nonprofit_only": False,
    "allow_junior": False,   # True: Junior / Associate / "Engineer I" titles (1-3 years) too
    "skip_contract": False,  # True drops C2C / 1099 / hourly / contract-to-hire posts;
                             # off by default: they're kept and labelled "contract: …"
    "startups_only": False,  # keep only size=startup companies (tag or posting evidence)
    "nl_require_sponsor": True,   # NL: only IND recognised sponsors (when the register is loaded)
    "us_sponsors_only": False,    # US: only employers with H-1B approvals or cap-exempt ones
    "us_allow_startups": True,    # ...plus startups (tag or funding/YC evidence), when on
    "uk_sponsor_boost": 10,  # UK: on the Home Office licensed-sponsor register
    "h1b_boost": 10,         # US: H-1B approvals in the USCIS data
    "sponsor_data_dir": "data/sponsors",
    "sponsor_max_age_days": 30,
    # Titles that match a track term but aren't engineering roles ("Forward Deployed Recruiter").
    "exclude_titles": ["Recruiter", "Recruiting", "Sourcer", "Talent", "Account Executive",
                       "Account Manager", "Sales", "Business Development", "Marketing",
                       "Designer", "Product Manager", "Counsel", "Attorney", "Accountant",
                       "People Partner", "Executive Assistant", "Customer Success",
                       "Partner Manager", "Strategist, Go-to-Market"],
}


NONPROFIT_TEXT = re.compile(
    r"501\s*\(c\)\s*\(3\)|\bnon-?profit (organization|organisation|health|academic|"
    r"research|institute)|\bnot-for-profit\b|\bwe are a non-?profit\b|"
    r"\bindependent non-?profit\b", re.IGNORECASE)


# Employer names that are almost always US nonprofits: universities, hospitals and health
# systems, foundations and research institutes.
NONPROFIT_NAME = re.compile(
    r"\b(university|college|foundation|institute|hospital|health system|medical center|"
    r"children'?s|clinic|health care system|healthcare system)\b", re.IGNORECASE)


def enrich(jobs: list[dict], companies, cfg: dict) -> list[dict]:
    """Give roles from JSearch/Adzuna the tags a companies.txt line would: copy them from a
    listed company with the same name, mark `size=large` for known big employers, and tag
    `nonprofit` when the description says so."""
    agg = cfg.get("aggregators") or {}
    by_name = {pair_key(c.display, "").split("|")[0]: c.tags for c in companies}
    large = agg.get("large_employers") or []
    for j in jobs:
        tags = list(j.get("tags", []))
        if not any(t.startswith("via=") for t in tags):
            continue   # came from a companies.txt board, already tagged
        known = by_name.get(pair_key(j.get("company", ""), "").split("|")[0])
        if known:
            tags += known
        elif name_matches(j.get("company", ""), large):
            tags.append("size=large")
        if "nonprofit" not in tags and (NONPROFIT_TEXT.search(j.get("description", ""))
                                        or NONPROFIT_NAME.search(j.get("company", ""))):
            tags.append("nonprofit")
        j["tags"] = tags
    return jobs


def batch_settings(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("batch") or {})}


def age_hours(posted_at: str, now: datetime) -> float | None:
    if not posted_at:
        return None
    try:
        dt = datetime.fromisoformat(posted_at)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 3600)


def sponsor_evidence(job: dict, country: str, sponsors: dict) -> dict:
    """What the sponsor registers say about this employer, for scoring and the report."""
    out = {"sponsor": "", "sponsor_exact": True, "h1b": 0, "cap_exempt": False,
           "on_register": False}
    reg = (sponsors or {}).get(country)
    hit = reg.lookup(job.get("company", "")) if reg else None
    approx = "" if not hit or hit[1] else " (name match approximate)"
    labels = []
    if hit:
        out["on_register"], out["sponsor_exact"] = True, hit[1]
        info = hit[0]
        if country == "US":
            out["h1b"] = info.get("approvals", 0)
            labels.append(f"sponsors H-1B ({out['h1b']} in FY{info.get('latest_year', '?')})"
                          + approx)
        elif country == "UK":
            labels.append("UK licensed sponsor" + approx)
        elif country == "NL":
            labels.append("IND recognised sponsor" + approx)
    if country == "US":
        listed = (sponsors or {}).get("CAP_EXEMPT")
        hit = listed.lookup(job.get("company", "")) if listed else None
        status = hit[0].get("status", "confirm") if hit else ""
        if status == "yes" or (not hit and cap_exempt(job)):
            out["cap_exempt"] = True
            labels.append("H-1B cap-exempt (no lottery)")
        elif status in ("likely", "confirm"):
            out["cap_exempt"] = True
            labels.append(f"{'likely' if status == 'likely' else 'possibly'} H-1B cap-exempt "
                          "(confirm with HR)")
    out["sponsor"] = "; ".join(labels)
    return out


def screen(jobs: list[dict], cfg: dict, seen: set[str], now: datetime,
           sponsors: dict | None = None):
    """Apply every deterministic rule. Returns (candidates, Counter of rejection reasons).

    `sponsors` maps country code → sponsors.Register (see jobrollo/sponsors.py)."""
    b = batch_settings(cfg)
    tracks = cfg.get("tracks") or []
    max_age = max(b["windows_hours"])
    seen_pairs = {s for s in seen if s.startswith("pair:")}
    this_run: set[str] = set()
    urls_this_run: set[str] = set()
    out, rejected = [], Counter()
    for job in jobs:
        job = dict(job)
        job["tags"] = list(job.get("tags", []))
        pair = pair_key(job.get("company", ""), job.get("title", ""))
        url = url_key(job.get("url", ""))
        if url in seen or pair in seen_pairs:
            rejected["already applied or batched"] += 1
            continue
        if url in urls_this_run or pair in this_run:
            rejected["duplicate (another source or location)"] += 1
            continue
        age = age_hours(job.get("posted_at", ""), now)
        if age is None:
            rejected["no posting date"] += 1
            continue
        from_board = not any(t.startswith("via=") for t in job.get("tags", []))
        limit = max(max_age, 24 * b["board_max_age_days"]) if from_board else max_age
        if age > limit:
            rejected[f"posted more than {limit // 24}d ago" if limit > 72
                     else f"posted more than {limit}h ago"] += 1
            continue
        country = resolve_country(job.get("location", ""), job.get("country_hint", ""),
                                  b["countries"])
        if not country:
            rejected["location outside target countries"] += 1
            continue
        if b["nonprofit_only"] and "nonprofit" not in job.get("tags", []):
            rejected["not a nonprofit"] += 1
            continue
        if _match(job.get("title", ""), b["exclude_titles"]):
            rejected["not an engineering role"] += 1
            continue
        track, why = resolve_track(job, tracks, lenient=b.get("lenient_titles", False))
        if not track:
            rejected[why] += 1
            continue
        if not company_size(job["tags"], "") and looks_like_startup(job):
            job["tags"].append("size=startup")
        size = company_size(job["tags"], b["default_company_size"])
        if b["startups_only"] and size != "startup":
            rejected["not a startup"] += 1
            continue
        ok, why = level_ok(job["title"], size, b)
        if not ok:
            rejected[why] += 1
            continue
        why = blocker(job, country)
        if why:
            rejected["no sponsorship / citizenship / clearance"] += 1
            continue
        contract = is_contract(job)
        if b["skip_contract"] and contract:
            rejected["contract / C2C / staffing vendor"] += 1
            continue
        job["contract"] = contract
        job["years"] = years_required(job.get("description", ""))
        ev = sponsor_evidence(job, country, sponsors or {})
        if (country == "NL" and b["nl_require_sponsor"] and "NL" in (sponsors or {})
                and not ev["on_register"]):
            rejected["NL: not an IND recognised sponsor"] += 1
            continue
        if (country == "US" and b["us_sponsors_only"] and "US" in (sponsors or {})
                and not (ev["h1b"] > 0 or ev["cap_exempt"]
                         or (b["us_allow_startups"] and size == "startup"))):
            rejected["US: no H-1B approvals, not cap-exempt, not a startup"] += 1
            continue
        job.update(ev)
        job["company_size"] = size
        job.update(country=country, track=track["name"], resume_path=track.get("resume", ""),
                   age_hours=round(age, 1),
                   nonprofit="nonprofit" in job.get("tags", []),
                   apply_mode="auto" if job.get("ats") in AUTO_ATS else "manual",
                   source=next((t[4:] for t in job.get("tags", []) if t.startswith("via=")),
                               job.get("ats", "")))
        out.append(job)
        this_run.add(pair)   # the same role posted in several cities counts once
        urls_this_run.add(url)
    return out, rejected


def score(cands: list[dict], cfg: dict, llm=None, resume_texts: dict | None = None,
          on_progress=None) -> None:
    """Fills `fit` and `why` on each candidate, in place."""
    b = batch_settings(cfg)
    tracks = {t["name"]: t for t in cfg.get("tracks") or []}
    for c in cands:
        skills = tracks.get(c["track"], {}).get("skills", [])
        c["keyword_fit"] = keyword_score(c.get("description", ""), c["title"], skills)
        c["fit"], c["why"] = c["keyword_fit"], "keyword match"
    if llm is not None and b["llm_scoring"]:
        top = sorted(cands, key=lambda c: c["keyword_fit"], reverse=True)[:b["llm_candidates"]]
        failures = 0
        for i, c in enumerate(top, 1):
            res = llm_score(llm, (resume_texts or {}).get(c["track"], ""), c)
            if not res:
                failures += 1
                if failures == 3 and i == 3:   # first three all failed: the model isn't answering
                    if on_progress:
                        on_progress(-1, len(top))
                    break
            if res:
                c["fit"] = round(0.75 * res[0] + 0.25 * c["keyword_fit"])
                c["why"] = res[1] or "LLM fit score"
            if on_progress:
                on_progress(i, len(top))
    for c in cands:
        boost = 0
        if (c["nonprofit"] or c.get("cap_exempt")) and c["country"] == "US":
            boost += b["nonprofit_us_boost"]
        if c.get("on_register"):
            full = {"US": b["h1b_boost"] if c.get("h1b", 0) > 0 else 0,
                    "UK": b["uk_sponsor_boost"]}.get(c["country"], 0)
            boost += full if c.get("sponsor_exact", True) else full // 2   # approximate match
        c["fit"] = min(100, c["fit"] + boost)


def select(cands: list[dict], cfg: dict) -> list[dict]:
    b = batch_settings(cfg)
    ranked = sorted(cands, key=lambda c: (c["fit"], -c["age_hours"]), reverse=True)
    picked: list[dict] = []
    per_company: Counter = Counter()

    def take(pool, label):
        for c in pool:
            if len(picked) >= b["size"]:
                return
            if c in picked or per_company[c["company"]] >= b["max_per_company"]:
                continue
            c["picked_by"] = label
            picked.append(c)
            per_company[c["company"]] += 1

    for w in sorted(b["windows_hours"]):
        take([c for c in ranked if c["age_hours"] <= w and c["fit"] >= b["min_fit"]],
             f"≤{w}h, fit ≥ {b['min_fit']}")
    if b["fill_to_size"]:
        take(ranked, "filled to batch size (below fit bar)")
    return picked


def build_batch(jobs: list[dict], cfg: dict, seen: set[str], llm=None, resume_texts=None,
                now: datetime | None = None, on_progress=None, sponsors: dict | None = None):
    now = now or datetime.now(timezone.utc)
    cands, rejected = screen(jobs, cfg, seen, now, sponsors)
    score(cands, cfg, llm, resume_texts, on_progress)
    return select(cands, cfg), cands, rejected


def next_batch_path(out_dir: str, label: str = "") -> str:
    """batches/batch_NNN[_label].json, numbered after every existing batch of any label."""
    os.makedirs(out_dir, exist_ok=True)
    taken = [int(m.group(1)) for f in os.listdir(out_dir)
             if (m := re.match(r"batch_(\d+)", f))]
    n = max(taken, default=0) + 1
    return os.path.join(out_dir, f"batch_{n:03d}{'_' + label if label else ''}.json")


def render_markdown(batch: list[dict], name: str, rejected: Counter, n_found: int,
                    n_cands: int) -> str:
    lines = [f"# {name}", "",
             f"{n_found} roles found · {n_cands} passed screening · {len(batch)} picked", "",
             "| # | Fit | Company | Title | Location | Posted | Résumé | Apply | Sponsor | Why |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, j in enumerate(batch, 1):
        company = j["company"] + (" (nonprofit)" if j.get("nonprofit") else "") + (
            " (startup)" if j.get("company_size") == "startup" else "") + (
            f" (contract: {j['contract']})" if j.get("contract") else "")
        apply = "auto" if j["apply_mode"] == "auto" else f"**by hand** ({j.get('source', '')})"
        why = j.get("why", "").replace("|", "/")
        title = j["title"] + (f" ({j['years']})" if j.get("years") else "")
        lines.append(f"| {i} | {j['fit']} | {company} | [{title}]({j['url']}) | "
                     f"{j['location']} ({j['country']}) | {j['age_hours']:.0f}h ago | "
                     f"{j['track']} | {apply} | {j.get('sponsor') or '—'} | {why} |")
    if rejected:
        lines += ["", "## Screened out", ""]
        lines += [f"- {n} × {reason}" for reason, n in rejected.most_common()]
    return "\n".join(lines) + "\n"
