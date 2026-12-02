"""Answers you typed into forms yourself, saved so the next form fills them automatically.

When the agent leaves a question for you ("What are your compensation expectations?"), the
runner watches the form while you answer it and, when you press Enter, saves what you typed
to `learned_answers.yaml`, a plain file you can read, edit or delete:

    any:                       # reused for every job
      what ai tools are you currently using today and how are you using them?: "..."
    US:                        # reused only for jobs in that country
      what are your compensation expectations?: "150000"

Short answers (yes/no, numbers, salary, location) are kept per country, since they often
differ by country; longer free-text answers go under `any`. Answers that name the company
are company-specific and never saved.
"""
from __future__ import annotations

import os
import re

import yaml

PATH = "learned_answers.yaml"
HEADER = ("# Answers you typed into application forms. JobRollo reuses them when the same\n"
          "# question comes up again. Edit or delete any line; `any` applies to every country.\n")
COUNTRY_SPECIFIC = re.compile(
    r"salary|compensation|pay|sponsor|visa|authori[sz]ed|relocat|located|reside|live in|"
    r"commut|office|on-?site|hybrid|time ?zone|shift|notice|start", re.IGNORECASE)


def norm(label: str) -> str:
    return re.sub(r"\s+", " ", (label or "").strip().lower().rstrip("*").strip())[:200]


def load(path: str = PATH) -> dict[str, dict[str, str]]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return {str(k): {norm(q): str(a) for q, a in (v or {}).items()}
                for k, v in data.items() if isinstance(v, dict)}
    except Exception:  # noqa: BLE001
        return {}


def for_country(data: dict, country: str) -> dict[str, str]:
    """The answers that apply to a job in `country` (country-specific win over `any`)."""
    return {**data.get("any", {}), **data.get(country or "US", {})}


def save(answers: dict[str, str], country: str, company: str, path: str = PATH) -> list[str]:
    """Add {label: value} answers; returns the labels actually saved."""
    data = load(path)
    company_l = (company or "").lower().strip()
    saved = []
    for label, value in answers.items():
        value = (value or "").strip()
        if not value or not label.strip():
            continue
        if company_l and (company_l in label.lower() or company_l in value.lower()):
            continue   # "Why Glean?" — specific to this company
        short = len(value) <= 80 or COUNTRY_SPECIFIC.search(label)
        scope = (country or "US") if short else "any"
        data.setdefault(scope, {})[norm(label)] = value
        saved.append(label)
    if saved:
        with open(path, "w") as f:
            f.write(HEADER)
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=True, width=100)
    return saved
