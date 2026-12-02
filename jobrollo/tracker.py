"""Simple JSON application tracker. One row per job, appended as you go."""
from __future__ import annotations

import json
import os
import re

_SUFFIX = re.compile(r"[,.]?\s+(inc|llc|ltd|limited|corp|corporation|co|pbc|plc|gmbh|"
                     r"technologies|labs|ai)\.?$", re.IGNORECASE)


def url_key(url: str) -> str:
    """A URL without query string or trailing slash, so tracking params don't hide repeats."""
    return (url or "").split("?")[0].split("#")[0].rstrip("/").lower()


def pair_key(company: str, title: str) -> str:
    c = (company or "").strip()
    for _ in range(2):
        c = _SUFFIX.sub("", c)
    return f"pair:{c.lower()}|{(title or '').strip().lower()}"


class Tracker:
    def __init__(self, path: str = "tracker.json"):
        self.path = path
        self.rows: list[dict] = []
        if os.path.exists(path):
            try:
                self.rows = json.load(open(path))
            except Exception:
                self.rows = []

    def record(self, job: dict, status: str, **extra) -> None:
        row = {
            "company": job.get("company", ""),
            "title": job.get("title", ""),
            "url": job.get("url", ""),
            "ats": job.get("ats", ""),
            "status": status,
            **extra,
        }
        self.rows.append(row)
        json.dump(self.rows, open(self.path, "w"), indent=2)

    def seen(self) -> set[str]:
        """URLs and company|title pairs already batched or applied to, so batches never repeat."""
        out = set()
        for r in self.rows:
            out.add(url_key(r.get("url", "")))
            out.add(pair_key(r.get("company", ""), r.get("title", "")))
        return out
