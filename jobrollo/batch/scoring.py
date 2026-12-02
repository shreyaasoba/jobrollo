"""Fit scoring: a fast keyword score for every role, then an LLM score for the best of them.

The LLM reads the track's résumé text and the job description and returns a 0–100 score
with a one-line reason. It is asked to judge fit honestly — the score only orders the
batch; it never changes what gets written on an application.
"""
from __future__ import annotations

import json
import re

FIT_SYSTEM_PROMPT = """You screen job postings for one candidate. Score how well the
candidate's résumé fits the job, 0-100, judging only from the résumé and the posting.
90+ = nearly every core requirement is clearly met; 70 = strong fit with small gaps;
50 = plausible; 30 = weak; 10 = wrong role. Penalize roles centered on training or
researching models (pretraining, CUDA, novel architectures) rather than building products
with LLMs. Penalize requirements the résumé clearly lacks (e.g. 10+ years, a PhD, a
language or domain it never mentions). Reply with JSON only:
{"score": <int>, "reason": "<one sentence naming the main match or gap>"}"""


def keyword_score(description: str, title: str, skills: list[str]) -> int:
    """Share of the track's skill terms the posting mentions, scaled so ~10 hits = 100."""
    if not skills:
        return 50
    text = f"{title}\n{description}".lower()
    hits = sum(1 for s in skills if re.search(r"(?<![a-z])" + re.escape(s.lower()) + r"(?![a-z])",
                                              text))
    target = min(10, len(skills))
    return min(100, round(100 * hits / target))


def llm_score(llm, resume_text: str, job: dict) -> tuple[int, str] | None:
    prompt = (
        # Kept short (~1,800 tokens) so a 7B model on a laptop CPU answers in under a minute.
        f"RÉSUMÉ:\n{resume_text[:3500]}\n\n"
        f"JOB: {job.get('title')} at {job.get('company')} ({job.get('location')})\n"
        f"{job.get('description', '')[:3500]}"
    )
    try:
        out = llm.generate(prompt, system=FIT_SYSTEM_PROMPT)
    except Exception:
        return None
    m = re.search(r"\{.*\}", out, re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else {}
        score = max(0, min(100, int(data["score"])))
    except (ValueError, KeyError, TypeError):
        return None
    return score, str(data.get("reason", "")).strip()


def read_resume_text(path: str) -> str:
    """Plain text of a PDF résumé ('' if pypdf is missing or the file can't be read)."""
    try:
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    except Exception:
        return ""
