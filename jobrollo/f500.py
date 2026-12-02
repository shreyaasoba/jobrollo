"""Fortune 500 roles to apply to by hand: `jobrollo f500` → an Excel file of links.

Most Fortune 500 companies hire through Workday, iCIMS, Taleo or their own career sites,
which JobRollo can't fill. This finds their roles that fit your résumé tracks through the
job-search services (Adzuna, several pages deep, plus JSearch), keeps only Fortune 500
employers, applies the same screening as `jobrollo batch` (US, title track, level,
sponsorship / citizenship / clearance blockers, H-1B sponsors), and writes a spreadsheet
with a link, the résumé to use and a Status column for each.

The company list is the public Fortune 500 CSV at SOURCE_URL (newest year in it), saved to
data/fortune500.csv by `jobrollo f500 --refresh-list`; nothing about you is sent anywhere.
"""
from __future__ import annotations

import csv
import io
import json
import os
from datetime import date, datetime, timezone

import httpx

from .sponsors import Register, normalize

SOURCE_URL = "https://raw.githubusercontent.com/phamleduy04/fortune-500-csv/main/merged_df.csv"
LIST_PATH = "data/fortune500.csv"
SEEN_PATH = "data/f500_seen.json"

# Names employers post jobs under that differ from the Fortune list's name.
ALIASES = {
    "JPMorgan Chase": ["JPMorganChase", "JP Morgan Chase", "J.P. Morgan", "JPMorgan",
                       "JP Morgan", "Chase"],
    "Alphabet": ["Google", "Google LLC", "YouTube"],
    "Meta Platforms": ["Meta"],
    "Amazon": ["Amazon Web Services", "AWS", "Amazon.com Services", "Whole Foods Market"],
    "UnitedHealth Group": ["UnitedHealthcare", "Optum", "Change Healthcare"],
    "CVS Health": ["Aetna", "CVS Pharmacy", "Caremark"],
    "Cigna Group": ["Cigna", "Cigna Healthcare", "Evernorth", "Express Scripts"],
    "Elevance Health": ["Elevance", "Anthem", "Carelon"],
    "Berkshire Hathaway": ["GEICO", "BNSF Railway"],
    "General Motors": ["GM", "Cruise"],
    "Bank of America": ["Bank of America Merrill Lynch", "Merrill"],
    "Citigroup": ["Citi", "Citibank"],
    "Wells Fargo": ["Wells Fargo Bank"],
    "Goldman Sachs Group": ["Goldman Sachs"],
    "Morgan Stanley": [],
    "Johnson & Johnson": ["Johnson and Johnson", "J&J", "Janssen"],
    "Walt Disney": ["Disney", "The Walt Disney Company", "ESPN"],
    "Comcast": ["NBCUniversal", "Sky"],
    "Raytheon Technologies": ["RTX", "Raytheon", "Pratt & Whitney", "Collins Aerospace"],
    "RTX": ["Raytheon", "Pratt & Whitney", "Collins Aerospace"],
    "Alphabet Inc": ["Google"],
    "International Business Machines": ["IBM"],
    "Hewlett Packard Enterprise": ["HPE"],
    "HP": ["HP Inc"],
    "Capital One Financial": ["Capital One"],
    "American Express": ["Amex"],
    "Procter & Gamble": ["P&G", "Procter and Gamble"],
    "PepsiCo": ["Pepsi", "Frito-Lay"],
    "Kaiser Permanente": [],
    "Visa": ["Visa Inc"],
    "Salesforce": ["Slack", "Tableau"],
}


# Their AI roles nearly always need US citizenship or a security clearance, which short
# job-site descriptions often leave out. Skipped unless `--include-defense`.
DEFENSE = ["Lockheed Martin", "Northrop Grumman", "General Dynamics", "RTX",
           "Raytheon Technologies", "L3Harris Technologies", "Leidos Holdings", "Leidos",
           "Booz Allen Hamilton", "Booz Allen Hamilton Holding", "Science Applications International",
           "SAIC", "Huntington Ingalls Industries", "Textron", "CACI International",
           "BWX Technologies", "Parsons"]


def refresh(path: str = LIST_PATH, url: str = SOURCE_URL) -> int:
    """Download the public Fortune 500 CSV and keep the newest year's 500. Returns the count."""
    r = httpx.get(url, timeout=60, follow_redirects=True,
                  headers={"User-Agent": "jobrollo (personal job search)"})
    r.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(r.text)))
    year = max(int(x["year"]) for x in rows if (x.get("year") or "").isdigit())
    keep = []
    for x in rows:
        try:
            rank = int(float(x.get("rank") or 0))
        except ValueError:
            continue
        if x.get("year") == str(year) and 0 < rank <= 500 and x.get("name"):
            keep.append({"rank": rank, "name": x["name"].strip(), "industry": x.get("industry", ""),
                         "sector": x.get("sector", ""), "city": x.get("headquarters_city", ""),
                         "state": x.get("headquarters_state", ""), "year": year})
    keep.sort(key=lambda k: k["rank"])
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keep[0]))
        w.writeheader()
        w.writerows(keep)
    return len(keep)


def load(path: str = LIST_PATH) -> Register | None:
    """The Fortune 500 as a Register (name and aliases → company info), or None if missing."""
    if not os.path.exists(path):
        return None
    employers: dict[str, dict] = {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        info = {"name": r["name"], "rank": int(r["rank"]), "industry": r.get("industry", ""),
                "sector": r.get("sector", ""), "year": r.get("year", "")}
        for n in [r["name"], *ALIASES.get(r["name"], [])]:
            key = normalize(n)
            if key:
                employers.setdefault(key, info)
    year = rows[0].get("year", "") if rows else ""
    return Register("F500", employers, str(year), path)


def keep_f500(jobs: list[dict], reg: Register, skip_defense: bool = True,
              dropped: dict | None = None) -> list[dict]:
    """Only roles at Fortune 500 employers, each tagged `size=large` and with `f500` info."""
    out = []
    defense = {normalize(n) for n in DEFENSE}
    for j in jobs:
        hit = reg.lookup(j.get("company", ""))
        if not hit:
            continue
        if skip_defense and normalize(hit[0]["name"]) in defense:
            if dropped is not None:
                dropped["defense contractor (citizenship / clearance)"] = (
                    dropped.get("defense contractor (citizenship / clearance)", 0) + 1)
            continue
        j["f500"] = hit[0]
        j["tags"] = [t for t in j.get("tags", []) if not t.startswith("size=")] + ["size=large"]
        out.append(j)
    return out


def first_seen(rows: list[dict], path: str = SEEN_PATH) -> None:
    """Mark when each link first appeared in a Fortune 500 list (`new` = this run)."""
    seen = {}
    if os.path.exists(path):
        try:
            seen = json.load(open(path))
        except ValueError:
            seen = {}
    today = date.today().isoformat()
    for r in rows:
        r["first_seen"] = seen.setdefault(r["url"], today)
        r["new"] = r["first_seen"] == today
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(seen, open(path, "w"))


COLUMNS = [("#", 5), ("New", 6), ("Fit", 6), ("Company", 26), ("F500 rank", 10),
           ("Title", 50), ("Years asked", 11), ("Location", 26), ("Posted", 12),
           ("Résumé to use", 34), ("Sponsor", 34), ("Link", 10), ("Status", 12),
           ("Applied on", 12), ("Notes", 30)]
STATUSES = ["To apply", "Applied", "Referral asked", "Interview", "Rejected", "Skip"]


def write_xlsx(rows: list[dict], path: str, rejected=None, found: int = 0) -> str:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Fortune 500 roles"
    ws.append([c for c, _ in COLUMNS])
    for i, (_, width) in enumerate(COLUMNS, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = width
        ws.cell(1, i).font = Font(bold=True, color="FFFFFF")
        ws.cell(1, i).fill = PatternFill("solid", fgColor="1F4E78")
    link_col = [c for c, _ in COLUMNS].index("Link") + 1
    status_col = [c for c, _ in COLUMNS].index("Status") + 1
    for n, r in enumerate(rows, 1):
        posted = (r.get("posted_at") or "")[:10]
        ws.append([n, "new" if r.get("new") else "", r.get("fit", ""), r["company"],
                   r["f500"]["rank"], r["title"], r.get("years", ""), r.get("location", ""),
                   posted, f"{r.get('track', '')}: {os.path.basename(r.get('resume_path', ''))}",
                   r.get("sponsor", ""), "Open", "To apply", "", r.get("check", "")])
        cell = ws.cell(n + 1, link_col)
        cell.hyperlink = r["url"]
        cell.font = Font(color="0563C1", underline="single")
        ws.cell(n + 1, [c for c, _ in COLUMNS].index("Title") + 1).alignment = Alignment(wrap_text=True)
    dv = DataValidation(type="list", formula1='"' + ",".join(STATUSES) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    col = ws.cell(1, status_col).column_letter
    dv.add(f"{col}2:{col}{max(2, len(rows) + 1)}")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    info = wb.create_sheet("About")
    info.append(["Made", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")])
    info.append(["Roles found by the job searches", found])
    info.append(["At Fortune 500 companies, after screening", len(rows)])
    info.append([])
    info.append(["Screened out", "count"])
    for reason, count in (rejected or {}).items():
        info.append([reason, count])
    info.column_dimensions["A"].width = 60
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    wb.save(path)
    return path
