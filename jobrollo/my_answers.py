"""Your own answers file (my_answers.yaml): question words → your answer.

    - q: how did you hear|where did you (hear|find)      # regex, case-insensitive
      a: [LinkedIn, Job board, Company website, Other]  # list = "first one the form offers"
    - q: sexual orientation
      a: I prefer not to answer
    - q: notice period
      a: 2 weeks
      country: UK                                       # optional: only for jobs in UK

Entries are checked in order (first match wins), before the built-in rules, so this file is
where you override anything. For dropdowns, radio buttons and checkboxes JobRollo picks the
option closest to your answer ("Masters" ↔ "Master's Degree", "No" ↔ "No, I have not").
Text boxes get the first answer in the list.
"""
from __future__ import annotations

import os
import re

import yaml

PATH = "my_answers.yaml"
ALT = " || "          # how a list of acceptable answers travels to the form-filling layer


def load(path: str = PATH) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
    with open(path) as f:
        rows = yaml.safe_load(f) or []
    out = []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or r.get("q") in (None, "") or r.get("a") in (None, ""):
            continue
        q = r["q"] if isinstance(r["q"], str) else "|".join(map(str, r["q"]))
        a = r["a"] if isinstance(r["a"], list) else [r["a"]]
        a = ["Yes" if x is True else "No" if x is False else str(x) for x in a]  # bare yes/no
        countries = r.get("country") or []
        countries = [countries] if isinstance(countries, str) else list(countries)
        try:
            out.append({"q": re.compile(q, re.IGNORECASE), "a": a,
                        "country": [c.upper() for c in countries]})
        except re.error:
            continue
    return out


def for_country(entries: list[dict], country: str) -> list[dict]:
    return [e for e in entries if not e["country"] or (country or "US").upper() in e["country"]]


def match(entries: list[dict], label: str) -> str | None:
    for e in entries or []:
        if e["q"].search(label or ""):
            return ALT.join(e["a"])
    return None
