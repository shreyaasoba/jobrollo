"""Honesty-first answer resolution.

Given a form question label, produce an answer by trying, in order:
  1. The canonical answer bank (answers.json) — fast, deterministic, human-authored.
  2. Direct profile facts (work auth, salary, EEO, location, links).
  3. The local LLM, grounded strictly in the profile via the honesty system prompt.

Any step may return the ``ASK_HUMAN`` sentinel, which propagates up and causes the runner
to leave the field for the human. A fabricated answer is never acceptable — the whole point
of JobRollo is that a required field you can't answer truthfully is *your* decision.
"""
from __future__ import annotations

import json
import re

from .llm import ASK_HUMAN

# Question-label patterns → answer-bank keys. Extend freely; order matters (first match wins).
BANK_PATTERNS: list[tuple[str, str]] = [
    (r"authorized to work|legally authorized|eligible to work", "authorized_to_work_us"),
    (r"require .*sponsorship|need .*sponsorship|visa sponsorship", "require_sponsorship_now_or_future"),
    (r"\bopt\b|h4 visa|h-4 visa", "currently_on_opt_or_h4"),
    (r"salary|compensation expectation|desired pay", "salary_expectation"),
    (r"how did you (hear|find)", "how_did_you_hear"),
    (r"relocat", "willing_to_relocate"),
    (r"non-?compete|non-?solicit|restrictive covenant", "non_compete"),
    (r"previously (work|employ)|worked (here|at)|been (an )?employee", "previously_worked_here"),
    (r"referr?ed (you|by)|employee refer", "referred_by_employee"),
    (r"years.*experience", "years_experience"),
    (r"gender", "gender"),
    (r"hispanic|latino", "hispanic_latino"),   # a Yes/No question, distinct from race
    (r"race|ethnicity", "race_ethnicity"),
    (r"veteran", "veteran_status"),
    (r"disability", "disability_status"),
    (r"comfortable.*remote|open to remote", "comfortable_remote"),
    (r"comfortable.*hybrid|open to hybrid", "comfortable_hybrid"),
    (r"comfortable.*onsite|on-?site|commut|in[- ]office|\bin(to)? (the |our )?(\w+,? )?(\w+ )?office\b|"
     r"office .*(days|times) (a|per) week", "comfortable_onsite"),
    (r"currently reside|do you reside|reside in the (us|united states)", "currently_reside_us"),
    (r"start date|when can you start|available to start|earliest", "earliest_start"),
    (r"notice period", "notice_period"),
    (r"\btravel", "travel_percent"),
]


# Consent / agreement questions (interview recording, background checks, data sharing,
# marketing contact) are the candidate's decision: never answered by rule or by the LLM,
# only from an answer she typed on an earlier form.
CONSENT = re.compile(r"\bconsent|\bdo you agree|\bi agree\b|\bagree to\b|\brecord(ed|ing)\b|"
                     r"background check|privacy (notice|policy)|data collection|terms and conditions",
                     re.IGNORECASE)


def salary_for(rules: list[dict], country: str, location: str) -> str | None:
    """The salary answer for a job, from `salary_by_location` in secret.yaml: the first rule
    whose `country` matches (if set) and whose `match` terms appear in the job's location
    (if set) wins. None when no rule applies, so the answer bank (or ASK_HUMAN) decides."""
    loc = (location or "").lower()
    for r in rules or []:
        if r.get("country") and r["country"] != country:
            continue
        terms = r.get("match") or []
        if terms and not any(t.lower() in loc for t in terms):
            continue
        if r.get("answer"):
            return str(r["answer"])
    return None


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def resolve_answer(label: str, profile: dict, answers: dict, llm) -> str:
    """Return an answer string, or the ASK_HUMAN sentinel."""
    return resolve_answer_with_source(label, profile, answers, llm)[0]


def resolve_answer_with_source(label: str, profile: dict, answers: dict, llm) -> tuple[str, str]:
    """Like `resolve_answer`, plus where the answer came from: 'fact' (answer bank or
    profile) or 'llm'. Only facts are safe to remember across applications."""
    out = _resolve_fact(label, profile, answers)
    if out is not None:
        return out, "fact"
    return _resolve_llm(label, profile, llm), "llm"


def resolve_fact(label: str, profile: dict, answers: dict) -> str | None:
    """A grounded answer without the LLM (your files, the answer bank, profile facts), the
    ASK_HUMAN sentinel, or None when only the LLM could answer."""
    return _resolve_fact(label, profile, answers)


_STOP = {"the", "a", "an", "you", "your", "are", "do", "is", "to", "of", "in", "for", "this",
         "at", "or", "and", "with", "have", "been", "be", "please", "will", "we", "our", "us"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def fuzzy_learned(label: str, learned: dict[str, str], cutoff: float = 0.8) -> str | None:
    """A saved answer for a reworded version of this question ("Are you currently employed
    at X?" vs "Are you employed at X currently?"): most of the meaningful words must match."""
    want = _words(label)
    if len(want) < 3:
        return None
    best, score = None, 0.0
    for q, a in learned.items():
        have = _words(q)
        s = len(want & have) / len(want | have) if have else 0.0
        if s > score:
            best, score = a, s
    return best if score >= cutoff else None


def _resolve_fact(label: str, profile: dict, answers: dict) -> str | None:
    ll = label.lower()

    # 0. An answer the person typed for this exact question on an earlier form.
    from .learned import norm
    from .my_answers import match as mine
    saved = answers.get("_learned") or {}
    learned = saved.get(norm(label))
    if learned:
        return learned
    # 0b. Her own answers file (my_answers.yaml), then reworded versions of saved questions.
    out = mine(answers.get("_mine") or [], label) or fuzzy_learned(label, saved)
    if out:
        return out

    if CONSENT.search(ll):
        return ASK_HUMAN

    # 1. Answer bank by pattern.
    for pattern, key in BANK_PATTERNS:
        if re.search(pattern, ll):
            val = answers.get(key)
            if val == ASK_HUMAN:
                return ASK_HUMAN
            if val is not None:
                return str(val)

    # 2. Direct profile facts for a few obvious ones.
    ident = profile.get("identity", {})
    first, last = ident.get("legal_first_name", ""), ident.get("legal_last_name", "")
    if re.search(r"\bfirst name\b|given name", ll):
        return first or ASK_HUMAN
    if re.search(r"\blast name\b|surname|family name", ll):
        return last or ASK_HUMAN
    if re.search(r"preferred (first )?name", ll):
        return ident.get("preferred_name") or first or ASK_HUMAN
    if re.fullmatch(r"\s*(full |legal )?name\s*\*?\s*", ll):
        return f"{first} {last}".strip() or ASK_HUMAN
    if re.fullmatch(r"\s*e-?mail( address)?\s*\*?\s*", ll):
        return ident.get("email") or ASK_HUMAN
    if re.fullmatch(r"\s*(phone|mobile|phone number|mobile number|cell)\s*\*?\s*", ll):
        return ident.get("phone") or ASK_HUMAN
    if re.search(r"portfolio|personal website|\bwebsite\b", ll):
        return profile.get("links", {}).get("portfolio", "") or ASK_HUMAN
    if "linkedin" in ll:
        return profile.get("links", {}).get("linkedin", "") or ASK_HUMAN
    if "github" in ll:
        return profile.get("links", {}).get("github", "") or ASK_HUMAN
    loc = profile.get("location", {})
    if ll.strip() in {"state", "state/province", "state / province", "province"}:
        return loc.get("state", "") or ASK_HUMAN
    if ll.strip() in {"city", "town"} or re.search(r"\bcity\b", ll):
        return loc.get("city", "") or ASK_HUMAN
    if re.search(r"location|current location|where are you", ll):
        return f"{loc.get('city','')}, {loc.get('state','')}".strip(", ") or ASK_HUMAN
    if re.search(r"\bcountry\b", ll):
        return loc.get("country", "") or ASK_HUMAN
    if "zip" in ll or "postal" in ll:
        return loc.get("zip", "") or ASK_HUMAN

    return None


def _resolve_llm(label: str, profile: dict, llm) -> str:
    # 3. Free-text → local LLM, grounded in the profile (may itself return ASK_HUMAN).
    prompt = (
        f"Candidate profile (JSON):\n{json.dumps(profile)}\n\n"
        f"Form question:\n{label}\n\n"
        "Write a truthful answer grounded only in the profile, or ASK_HUMAN if you cannot. "
        "If the profile has `applying_to`, tailor the answer to that company and role."
    )
    out = llm.generate(prompt).strip()
    # Guard: if the model wandered off, treat suspiciously-empty answers as a flag.
    if not out or out.upper() == ASK_HUMAN:
        return ASK_HUMAN
    return out
