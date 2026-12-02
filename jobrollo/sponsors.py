"""Visa-sponsor registers: which employers can (or do) sponsor work visas.

Three public datasets, cached under data/sponsors/ (git-ignored) and refreshed monthly:

  * UK — Home Office register of licensed sponsors (Worker route), a daily CSV on GOV.UK.
    Downloaded automatically. Only the "Skilled Worker" route is kept.
  * NL — IND public register of recognised sponsors (work / highly skilled migrants), an
    HTML table on ind.nl. Downloaded automatically.
  * US — USCIS H-1B Employer Data Hub export (.xlsx or .csv). USCIS blocks scripted
    downloads, so you download the file in a browser and import it:
    `jobrollo sponsors import-us FILE`.
    Each fiscal year you import is kept; the batch shows the latest year per employer.

Employer names are normalized (case, punctuation, "Inc", "LLC", "B.V." and similar removed)
and matched exactly first, then by prefix when the extra words are generic ("Acme" → "Acme
Health Technologies", but not "Elastic" → "Elastic Path Software"). Prefix matches are
marked approximate in the batch report and get half the score boost.
"""
from __future__ import annotations

import csv
import html
import io
import json
import os
import re
from datetime import datetime, timezone

import httpx

DATA_DIR = "data/sponsors"
UK_API = "https://www.gov.uk/api/content/government/publications/register-of-licensed-sponsors-workers"
NL_URL = ("https://ind.nl/en/public-register-recognised-sponsors/"
          "public-register-regular-labour-and-highly-skilled-migrants")
US_HUB = "https://www.uscis.gov/tools/reports-and-studies/h-1b-employer-data-hub"

SUFFIXES = {"inc", "incorporated", "llc", "llp", "lp", "ltd", "limited", "corp", "corporation",
            "co", "company", "plc", "bv", "nv", "gmbh", "ag", "sa", "pvt", "private", "pllc",
            "pc", "pbc", "holding", "holdings", "group", "the", "uk", "usa", "us"}


# Words a register name may add after the employer's own name and still be the same company
# ("Acme" → "Acme Technologies UK", "Adyen" → "Adyen N.V. London Branch").
GENERIC_TAIL = SUFFIXES | {
    "technologies", "technology", "tech", "software", "systems", "solutions", "labs", "lab",
    "services", "international", "global", "europe", "emea", "branch", "london", "amsterdam",
    "netherlands", "nederland", "england", "america", "north", "operations", "ai", "digital",
    "health", "healthcare", "intelligence", "analytics", "data", "research", "and", "of",
    "united", "kingdom", "states", "bank", "financial", "consulting", "studio", "studios"}


def normalize(name: str) -> str:
    """'Acme Health, Inc.' → 'acme health'; 'ACME B.V.' → 'acme'."""
    s = (name or "").lower().replace("&", " and ").replace(".", "").replace("'", "")
    tokens = re.sub(r"[^a-z0-9]+", " ", s).split()
    while tokens and tokens[-1] in SUFFIXES:
        tokens.pop()
    while tokens and tokens[0] == "the":
        tokens.pop(0)
    return " ".join(tokens)


class Register:
    """Normalized employer name → info dict, with exact-then-prefix lookup."""

    def __init__(self, country: str, employers: dict[str, dict], fetched_at: str = "",
                 source: str = ""):
        self.country, self.employers = country, employers
        self.fetched_at, self.source = fetched_at, source
        self._by_first: dict[str, list[str]] = {}
        for n in employers:
            self._by_first.setdefault(n.split(" ", 1)[0], []).append(n)

    def __len__(self) -> int:
        return len(self.employers)

    def lookup(self, company: str) -> tuple[dict, bool] | None:
        """(info, exact) for this employer, or None if it isn't on the register."""
        c = normalize(company)
        if not c:
            return None
        if c in self.employers:
            return self.employers[c], True
        if len(c) < 4:          # "AI", "Box": too short to prefix-match safely
            return None
        cands = [n for n in self._by_first.get(c.split(" ", 1)[0], [])
                 if n.startswith(c + " ") and set(n[len(c) + 1:].split()) <= GENERIC_TAIL]
        if not cands:
            return None
        best = max(cands, key=lambda n: (self.employers[n].get("approvals", 0), -len(n)))
        return self.employers[best], False

    def age_days(self, now: datetime | None = None) -> float | None:
        try:
            dt = datetime.fromisoformat(self.fetched_at)
        except ValueError:
            return None
        return ((now or datetime.now(timezone.utc)) - dt).total_seconds() / 86400

    def save(self, data_dir: str = DATA_DIR) -> str:
        os.makedirs(data_dir, exist_ok=True)
        path = os.path.join(data_dir, f"{self.country.lower()}.json")
        with open(path, "w") as f:
            json.dump({"country": self.country, "fetched_at": self.fetched_at,
                       "source": self.source, "employers": self.employers}, f)
        return path


def load_registers(data_dir: str = DATA_DIR) -> dict[str, Register]:
    out = {}
    for cc in ("US", "UK", "NL"):
        path = os.path.join(data_dir, f"{cc.lower()}.json")
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            out[cc] = Register(cc, d.get("employers") or {}, d.get("fetched_at", ""),
                               d.get("source", ""))
    return out


CAP_EXEMPT_FILE = "cap_exempt.yaml"


def load_cap_exempt(path: str = CAP_EXEMPT_FILE) -> Register | None:
    """Your list of US H-1B cap-exempt employers (name, aliases, status yes|likely|confirm).
    Every name and alias points at the same entry. None if the file doesn't exist."""
    if not os.path.exists(path):
        return None
    import yaml
    with open(path) as f:
        rows = yaml.safe_load(f) or []
    employers: dict[str, dict] = {}
    for r in rows:
        if not isinstance(r, dict) or not r.get("name"):
            continue
        status = r.get("status", "confirm")
        status = "yes" if status is True else str(status).lower()   # YAML reads bare yes as True
        info = {"name": r["name"], "status": status, "city": r.get("city", ""),
                "site": r.get("site", "")}
        for n in [r["name"], *(r.get("aliases") or [])]:
            key = normalize(str(n))
            if key:
                employers.setdefault(key, info)
    return Register("CAP_EXEMPT", employers, _now(), path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- UK -----------------------------------------------------------------------------------

def parse_uk(text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
        if (row.get("Route") or "").strip() != "Skilled Worker":
            continue
        name = (row.get("Organisation Name") or "").strip()
        n = normalize(name)
        if n and n not in out:
            out[n] = {"name": name, "city": (row.get("Town/City") or "").strip()}
    return out


def fetch_uk(client: httpx.Client) -> Register:
    meta = client.get(UK_API).raise_for_status().json()
    url = next(a["url"] for a in meta["details"]["attachments"]
               if str(a.get("url", "")).lower().endswith(".csv"))
    text = client.get(url).raise_for_status().text
    return Register("UK", parse_uk(text), _now(), url)


# ---- NL -----------------------------------------------------------------------------------

NL_ROW = re.compile(r'<th scope="row">(.*?)</th>\s*<td>(\d*)</td>', re.DOTALL)


def parse_nl(page: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for raw, kvk in NL_ROW.findall(page):
        name = html.unescape(re.sub(r"<[^>]+>", "", raw)).strip()
        n = normalize(name)
        if n and n not in out:
            out[n] = {"name": name, "kvk": kvk}
    return out


def fetch_nl(client: httpx.Client) -> Register:
    r = client.get(NL_URL).raise_for_status()
    employers = parse_nl(r.text)
    if len(employers) < 1000:   # the page layout changed; don't save a broken register
        raise ValueError(f"IND register page parsed to only {len(employers)} employers")
    return Register("NL", employers, _now(), str(r.url))


# ---- US -----------------------------------------------------------------------------------

def _num(v) -> int:
    try:
        return int(str(v).replace(",", "").strip() or 0)
    except ValueError:
        return 0


def _rows(raw: bytes):
    """Rows of an export: .xlsx (USCIS's current download), or CSV / tab-separated text in
    UTF-8 or UTF-16 (older downloads)."""
    if raw[:2] == b"PK":   # a zip container: Excel
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
        for row in wb.worksheets[0].iter_rows(values_only=True):
            yield ["" if v is None else str(v) for v in row]
        return
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig", errors="replace")
    first = text.split("\n", 1)[0]
    yield from csv.reader(io.StringIO(text),
                          delimiter="\t" if first.count("\t") > first.count(",") else ",")


def parse_us(raw: bytes) -> dict[str, dict]:
    """A USCIS H-1B Employer Data Hub export (old or new column names). Returns
    name → {"name", "years": {FY: approvals}}, counting new-employment ("initial") and
    change-of-employer (transfer) approvals: both show the employer sponsors new hires."""
    rows = _rows(raw)
    header = [h.strip().lower() for h in next(rows)]

    def col(*words):
        return next((i for i, h in enumerate(header) if all(w in h for w in words)), None)

    i_name = col("employer")
    i_year = col("fiscal year")
    i_sector = col("naics")
    new_cols = [i for i, h in enumerate(header) if "approval" in h
                and ("initial" in h or "new employment" in h or "change of employer" in h)]
    if i_name is None or i_year is None or not new_cols:
        raise ValueError(f"Not an H-1B Employer Data Hub file; columns: {header}")
    out: dict[str, dict] = {}
    for row in rows:
        if len(row) <= max([i_name, i_year] + new_cols):
            continue
        name, year = row[i_name].strip(), row[i_year].strip().split(".")[0]
        n = normalize(name)
        if not n or not year.isdigit():
            continue
        e = out.setdefault(n, {"name": name, "years": {}})
        e["years"][year] = e["years"].get(year, 0) + sum(_num(row[i]) for i in new_cols)
        if i_sector is not None and len(row) > i_sector and row[i_sector].strip():
            e.setdefault("sector", row[i_sector].split(" ", 1)[0].strip())
    return out


def merge_us(old: dict[str, dict], new: dict[str, dict]) -> dict[str, dict]:
    """Add imported fiscal years to the stored register (a re-imported year replaces itself)."""
    out = {k: {"name": v["name"], "years": dict(v.get("years", {})),
               **({"sector": v["sector"]} if v.get("sector") else {})} for k, v in old.items()}
    new_years = {y for v in new.values() for y in v["years"]}
    for e in out.values():
        for y in new_years:
            e["years"].pop(y, None)
    for k, v in new.items():
        e = out.setdefault(k, {"name": v["name"], "years": {}})
        e["years"].update(v["years"])
        if v.get("sector"):
            e["sector"] = v["sector"]
    for e in out.values():
        if e["years"]:   # latest year with approvals (or the latest year, if none had any)
            y = max((y for y, n in e["years"].items() if n > 0), default=max(e["years"]))
            e["latest_year"], e["approvals"] = y, e["years"][y]
    return {k: v for k, v in out.items() if v["years"]}


def import_us(paths: list[str], data_dir: str = DATA_DIR) -> Register:
    existing = load_registers(data_dir).get("US")
    employers = existing.employers if existing else {}
    for p in paths:
        with open(p, "rb") as f:
            employers = merge_us(employers, parse_us(f.read()))
    reg = Register("US", employers, _now(), ", ".join(os.path.basename(p) for p in paths))
    reg.save(data_dir)
    return reg


def refresh(countries: list[str], data_dir: str = DATA_DIR, log=print) -> dict[str, Register]:
    """Download the UK and NL registers (US is imported by hand). Errors are logged, not raised."""
    done = {}
    fetchers = {"UK": fetch_uk, "NL": fetch_nl}
    with httpx.Client(timeout=60, follow_redirects=True,
                      headers={"User-Agent": "jobrollo (personal job search)"}) as client:
        for cc in countries:
            if cc not in fetchers:
                continue
            try:
                reg = fetchers[cc](client)
                reg.save(data_dir)
                done[cc] = reg
                log(f"  {cc} sponsor register: {len(reg):,} employers")
            except Exception as e:
                log(f"  {cc} sponsor register download failed: {type(e).__name__}: {str(e)[:120]}")
    return done


def ensure_fresh(countries: list[str], data_dir: str = DATA_DIR, max_age_days: int = 30,
                 log=print) -> dict[str, Register]:
    """Registers for the batch, re-downloading UK/NL ones that are missing or older than a month."""
    regs = load_registers(data_dir)
    stale = [cc for cc in ("UK", "NL") if cc in countries
             and (cc not in regs or (regs[cc].age_days() or 1e9) > max_age_days)]
    if stale:
        log(f"Refreshing sponsor registers: {', '.join(stale)}")
        regs.update(refresh(stale, data_dir, log))
    if "US" in countries and "US" not in regs:
        log("  No US H-1B data yet: download an export from the USCIS H-1B Employer Data Hub "
            f"({US_HUB}) and run `jobrollo sponsors import-us FILE`.")
    return regs
