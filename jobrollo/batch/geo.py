"""Location string → country code(s). Codes: US, UK, NL, IN, AE, BH, plus OTHER.

Posting locations are free text ("Remote - US", "New York, NY", "Bengaluru", "London, UK"),
so this is a pattern match, not geocoding. A role with no recognizable country is treated
as US only when it just says "Remote" (or nothing) — that is what US startups usually mean.
"""
from __future__ import annotations

import re

US_STATES = (
    "alabama alaska arizona arkansas california colorado connecticut delaware florida georgia "
    "hawaii idaho illinois indiana iowa kansas kentucky louisiana maine maryland massachusetts "
    "michigan minnesota mississippi missouri montana nebraska nevada ohio oklahoma oregon "
    "pennsylvania tennessee texas utah vermont virginia washington wisconsin wyoming"
).split() + ["new hampshire", "new jersey", "new mexico", "new york", "north carolina",
             "north dakota", "rhode island", "south carolina", "south dakota", "west virginia",
             "district of columbia"]
US_ABBR = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV "
           "NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()
US_CITIES = ("san francisco|bay area|palo alto|mountain view|menlo park|sunnyvale|san jose|"
             "oakland|berkeley|los angeles|san diego|seattle|bellevue|portland|boston|cambridge, ma|"
             "new york|nyc|brooklyn|chicago|austin|dallas|houston|denver|boulder|atlanta|miami|"
             "washington, d|philadelphia|pittsburgh|baltimore|nashville|minneapolis|salt lake|"
             "phoenix|raleigh|durham|columbus|detroit|st\\. louis|kansas city|rochester, mn")

PATTERNS: dict[str, list[str]] = {
    "US": [r"\bunited states\b", r"\bu\.?s\.?a?\b", r"\bamericas?\b", r"\bnorth america\b",
           r"\b(" + "|".join(US_STATES) + r")\b", r"\b(" + US_CITIES + r")"],
    "UK": [r"\bunited kingdom\b", r"\buk\b", r"\bu\.k\.", r"\bgreat britain\b", r"\bgb\b",
           r"(?<!new )\bengland\b", r"\bscotland\b", r"\bwales\b", r"\bnorthern ireland\b",
           r"\b(london|manchester|edinburgh|glasgow|bristol|leeds|birmingham, uk|oxford|"
           r"cambridge, uk|belfast|cardiff)\b"],
    "NL": [r"\bnetherlands\b", r"\bholland\b", r"\bnederland\b",
           r"\b(amsterdam|rotterdam|utrecht|eindhoven|the hague|den haag|'s-gravenhage|delft|"
           r"leiden|groningen|haarlem|amstelveen|hoofddorp|schiphol|nijmegen|enschede)\b"],
    "IN": [r"\bindia\b", r"\b(bangalore|bengaluru|mumbai|pune|hyderabad|chennai|new delhi|delhi|"
           r"gurgaon|gurugram|noida|kolkata|ahmedabad|kochi|jaipur|indore)\b"],
    "AE": [r"\buae\b", r"\bu\.a\.e\b", r"\bunited arab emirates\b", r"\b(dubai|abu dhabi|sharjah)\b"],
    "BH": [r"\bbahrain\b", r"\bmanama\b"],
}
_COMPILED = {code: [re.compile(p, re.IGNORECASE) for p in pats] for code, pats in PATTERNS.items()}
# State abbreviations are case-sensitive ("Portland, OR", not the word "or").
_US_ABBR = re.compile(r",\s*(" + "|".join(US_ABBR) + r")\b")

# Countries/regions that, when named, mean the role is NOT in an allowed country.
OTHER = re.compile(
    r"\b(canada|toronto|vancouver|montreal|mexico|brazil|argentina|colombia|germany|berlin|"
    r"munich|france|paris|spain|madrid|barcelona|belgium|brussels|ireland|dublin|"
    r"poland|warsaw|portugal|lisbon|italy|sweden|stockholm|switzerland|zurich|israel|tel aviv|"
    r"singapore|japan|tokyo|korea|seoul|china|hong kong|taiwan|australia|sydney|melbourne|"
    r"new zealand|philippines|vietnam|indonesia|pakistan|saudi|riyadh|qatar|doha|egypt|"
    r"nigeria|kenya|south africa|emea|apac|latam|europe)\b", re.IGNORECASE)

ISO_ALIASES = {"US": "US", "USA": "US", "GB": "UK", "UK": "UK", "IN": "IN", "AE": "AE",
               "BH": "BH", "NL": "NL", "NLD": "NL", "UNITED STATES OF AMERICA": "US"}


def countries(location: str, hint: str = "") -> set[str]:
    """All allowed-country codes a posting names. Empty set = none recognized."""
    found: set[str] = set()
    h = (hint or "").strip().upper()
    if h in ISO_ALIASES:
        found.add(ISO_ALIASES[h])
    text = f"{location or ''} {hint or ''}"
    for code, pats in _COMPILED.items():
        if any(p.search(text) for p in pats):
            found.add(code)
    if _US_ABBR.search(location or ""):
        found.add("US")
    return found


def resolve_country(location: str, hint: str, allowed: list[str]) -> str | None:
    """The allowed country this role is in (preferring the order of `allowed`), or None."""
    found = countries(location, hint)
    for code in allowed:
        if code in found:
            return code
    if found:
        return None
    loc = (location or "").strip().lower()
    if OTHER.search(loc):
        return None
    # Bare "Remote" / "Anywhere" / blank: assume a US-based remote role.
    if not loc or re.fullmatch(r"(fully )?(remote|anywhere|distributed)[\s\-–(),/]*", loc):
        return "US" if "US" in allowed else None
    return None
