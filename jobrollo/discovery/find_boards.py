"""Find Greenhouse / Lever / Ashby job boards for employers in the USCIS H-1B data.

Every employer that sponsored enough H-1Bs (in the chosen industry sectors) is looked up on
the three public job-board APIs, using slugs guessed from its name ("Hippocratic AI" →
hippocraticai, hippocratic-ai). A board counts only when it really exists and belongs to that
employer: Greenhouse reports the board's company name, which must match; Lever and Ashby
don't, so their slug must be the employer's whole name and at least 5 characters long.

Found boards are appended to companies.txt (tagged `h1b`, `health` for health-care sectors,
`size=large` for very large sponsors), so `jobrollo batch` searches them directly and
`jobrollo apply` can fill their forms. Probe results are cached in data/boards_probe.json so
re-runs only look up new employers.
"""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import httpx

from ..sponsors import GENERIC_TAIL, Register, normalize

CACHE = "data/boards_probe.json"
HEADER = "# ---- From USCIS H-1B data (jobrollo find-boards, {day}) ----"
SECTORS = ["54", "51", "62", "61", "52"]   # prof/sci/tech, information, health, education, finance
HEALTH_SECTORS = {"62"}
LARGE_AT = 150                             # approvals in a year → treat as a large company


def slugs_for(name: str) -> list[str]:
    toks = normalize(name).replace(" and ", " ").split()
    if not toks:
        return []
    joined, hyphen = "".join(toks), "-".join(toks)
    return list(dict.fromkeys(s for s in (joined, hyphen) if len(s) >= 3))


def _same_company(board_name: str, employer: str) -> bool:
    """Same name, or one extends the other only with generic words ("Acme" / "Acme Health
    Technologies"), never with distinctive ones ("Box" / "Box Office Tickets")."""
    b, e = normalize(board_name), normalize(employer)
    if not (b and e):
        return False
    if b == e or b.replace(" ", "") == e.replace(" ", ""):
        return True
    short, long_ = sorted((b, e), key=len)
    return (long_.startswith(short + " ")
            and set(long_[len(short) + 1:].split()) <= GENERIC_TAIL)


def probe(client: httpx.Client, employer: str) -> tuple[str, str] | None:
    """(ats, slug) of the employer's board, or None."""
    full = normalize(employer).replace(" and ", " ").replace(" ", "")
    for slug in slugs_for(employer):
        try:
            r = client.get(f"https://boards-api.greenhouse.io/v1/boards/{slug}")
            if r.status_code == 200 and _same_company(r.json().get("name", ""), employer):
                return "greenhouse", slug
        except (httpx.HTTPError, ValueError):
            pass
        if slug.replace("-", "") != full or len(full) < 5:
            continue   # Lever / Ashby give no company name: whole-name slugs only
        try:
            r = client.get(f"https://api.lever.co/v0/postings/{slug}?mode=json&limit=1")
            if r.status_code == 200 and isinstance(r.json(), list):
                return "lever", slug
        except (httpx.HTTPError, ValueError):
            pass
        try:
            r = client.get(f"https://api.ashbyhq.com/posting-api/job-board/{slug}")
            if r.status_code == 200 and "jobs" in r.json():
                return "ashby", slug
        except (httpx.HTTPError, ValueError):
            pass
    return None


def candidates(reg: Register, min_approvals: int, sectors: list[str]) -> list[dict]:
    out = [e for e in reg.employers.values()
           if sum(e.get("years", {}).values()) >= min_approvals
           and (not sectors or e.get("sector", "") in sectors)]
    return sorted(out, key=lambda e: -sum(e["years"].values()))


def existing_boards(path: str) -> set[tuple[str, str]]:
    if not os.path.exists(path):
        return set()
    with open(path) as f:   # commented-out (pruned) lines count, so they aren't re-added
        return {(m.group(1), m.group(2).lower()) for m in
                re.finditer(r"^#?\s*(greenhouse|lever|ashby)\s+(\S+)", f.read(), re.M)}


def find(reg: Register, companies_path: str, min_approvals: int = 10,
         sectors: list[str] | None = None, limit: int | None = None, workers: int = 8,
         dry_run: bool = False, cache_path: str = CACHE, log=print,
         employers: list[dict] | None = None) -> list[str]:
    """Probe candidate employers and append the boards found. Returns the new lines.

    `employers` (e.g. your cap-exempt list) replaces the H-1B candidates: each is
    {"name", optional "aliases", optional "tags"}; every name and alias is tried."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    if employers is not None:
        todo = [{"name": n, "years": {"0": 0}, "tags": e.get("tags", []), "label": e["name"]}
                for e in employers for n in [e["name"], *(e.get("aliases") or [])]
                if len(normalize(n)) >= 4]
    else:
        todo = candidates(reg, min_approvals, SECTORS if sectors is None else sectors)
    if limit:
        todo = todo[:limit]
    new_names = [e["name"] for e in todo if normalize(e["name"]) not in cache]
    log(f"{len(todo)} employers match; {len(new_names)} not looked up before "
        f"(~{len(new_names) * 3} requests)…")
    with httpx.Client(timeout=10, headers={"User-Agent": "jobrollo (personal job search)"}) as client:
        def one(name):
            return name, probe(client, name)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name, hit in pool.map(one, new_names):
                cache[normalize(name)] = list(hit) if hit else None
                done += 1
                if done % 200 == 0:
                    log(f"  looked up {done}/{len(new_names)}")
                    _save(cache, cache_path)
    _save(cache, cache_path)

    have = existing_boards(companies_path)
    lines = []
    for e in todo:
        hit = cache.get(normalize(e["name"]))
        if not hit or (hit[0], hit[1].lower()) in have:
            continue
        have.add((hit[0], hit[1].lower()))
        latest = max(e["years"].values())
        tags = e.get("tags") or (["h1b"] + (["health"] if e.get("sector") in HEALTH_SECTORS
                                            else []) + (["size=large"] if latest >= LARGE_AT else []))
        name = display_name(e.get("label") or e["name"])
        lines.append(f"{hit[0]} {hit[1]} {' '.join(tags)} | {name}")
    if lines and not dry_run:
        with open(companies_path, "a") as f:
            f.write("\n" + HEADER.format(day=date.today().isoformat()) + "\n")
            f.write("\n".join(lines) + "\n")
    return lines


LEGAL = re.compile(r"[,\s]+(inc|incorporated|llc|l\.l\.c|corp|corporation|ltd|limited|co|lp|llp|"
                   r"pbc|plc|usa|us|u\.s|n\.v|nv|group)\.?$", re.IGNORECASE)


def display_name(raw: str) -> str:
    """'SPOTIFY USA INC' → 'Spotify'; 'Otter.Ai, Inc.' → 'Otter.Ai'."""
    name = re.sub(r"[|#\n]", " ", raw).strip().rstrip(".,")
    prev = None
    while prev != name:
        prev, name = name, LEGAL.sub("", name).strip().rstrip(".,")
    name = name or raw.strip()
    return name.title() if name.isupper() or name.islower() else name


def _save(cache: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(cache, f)
