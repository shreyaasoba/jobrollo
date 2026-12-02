"""Deterministic screening rules: which résumé track a role belongs to, whether its level
fits the company size, and hard blockers (no sponsorship, clearance, model-training roles).

All of these run before any LLM call, so the expensive scoring only sees plausible roles.
"""
from __future__ import annotations

import re

from ..discovery.ats_search import _match

LLM_TERMS = re.compile(
    r"\b(llms?|large language models?|generative ai|gen ?ai|rag|retrieval[- ]augmented|"
    r"agents?|agentic|prompt|gpt|claude|gemini|openai|anthropic|langchain|langgraph|nlp|"
    r"evals?|evaluation)\b", re.IGNORECASE)
TRAINING_TERMS = re.compile(
    r"\b(pre-?training|pretrain|distributed training|training (large )?models|model training|"
    r"cuda|kernels?|gpu clusters?|rlhf research|reinforcement learning research|"
    r"novel architectures|research scientist|publish(ing)? at)\b", re.IGNORECASE)
HEALTH_TERMS = re.compile(
    r"\b(clinical|clinicians?|patients?|healthcare|health care|health systems?|hospitals?|"
    r"physicians?|nurses?|ehr|emr|hipaa|fhir|hl7|medical|care delivery|payer|provider)\b",
    re.IGNORECASE)

# US-only blockers in a description: the role can't sponsor or needs citizenship/clearance.
SPONSOR_BLOCKERS = re.compile(
    r"((unable|not able|cannot|can ?not|will not|won'?t|does not|do not|don'?t|is not able)"
    r"\s+(to\s+)?(offer\s+|provide\s+|support\s+)?(any\s+)?(employment\s+|work\s+)?"
    r"(visa\s+)?sponsor"
    r"|no (visa |employment |immigration )?sponsorship"
    r"|sponsorship (is )?not (available|offered|provided|possible)"
    r"|without (the )?(need|requirement) (for|of) (current or future |now or in the future |"
    r"future )?(visa |employment |immigration )?sponsorship"
    r"|(must|required to) (be|have) (a )?(u\.?s\.?|united states) citizen"
    r"|(u\.?s\.?|united states) citizenship (is )?required"
    r"|green card holders? only"
    r"|(active |current )?(security|secret|top secret|ts/sci) clearance)",
    re.IGNORECASE)

# Contract / staffing-vendor postings (C2C, 1099, hourly, "end client"). Deliberately not a
# bare "contract": legal-AI roles talk about contract review and contract analysis.
CONTRACT_POSTING = re.compile(
    r"\b(c2c|corp(oration)?[- ]to[- ]corp(oration)?|1099|"
    r"w-?2 contract|contract (on |via )?w-?2|"
    r"contract[- ]to[- ](hire|perm(anent)?)|"
    r"hourly rate|end[- ]client|implementation partner)\b"
    r"|\$\s?\d[\d,.]*\s?(/|per |an )\s?(hr|hour)\b", re.IGNORECASE)

TOO_SENIOR = re.compile(
    r"\b(principal|distinguished|director|vp|vice president|head of|chief|fellow|"
    r"partner|manager|managing)\b", re.IGNORECASE)
STAFF = re.compile(r"\bstaff\b", re.IGNORECASE)
ENTRY = re.compile(   # never: internships, new-grad programmes, students
    r"\b(intern|internship|new grad|graduate|apprentice|apprenticeship|co-?op|student|"
    r"trainee|fellowship)\b", re.IGNORECASE)
JUNIOR = re.compile(r"\b(junior|jr\.?|entry[- ]level|associate)\b", re.IGNORECASE)
LEVEL_ONE = re.compile(r"\b(I|1)\s*$|\b(I|1)\s*[,(\-–]")  # "AI Engineer I", "Engineer I (Remote)"
SENIOR = re.compile(r"\b(senior|sr\.?|lead|founding)\b", re.IGNORECASE)


def title_level(title: str) -> str:
    """'too_senior' | 'staff' | 'entry' | 'junior' | 'senior' | 'mid'."""
    if TOO_SENIOR.search(title):
        return "too_senior"
    if STAFF.search(title):
        return "staff"
    if ENTRY.search(title):
        return "entry"
    if (JUNIOR.search(title) or LEVEL_ONE.search(title)) and not SENIOR.search(title):
        return "junior"            # ("Senior Associate" is a senior consulting title)
    if SENIOR.search(title):
        return "senior"
    return "mid"


def company_size(tags: list[str], default: str = "mid") -> str:
    for t in tags:
        if t.startswith("size="):
            return t.split("=", 1)[1]
    return default


def level_ok(title: str, size: str, cfg: dict) -> tuple[bool, str]:
    """Senior titles at startups / mid-size companies; mid-level titles at large ones."""
    level = title_level(title)
    if level == "too_senior":
        return False, "level: above target"
    if level == "entry":
        return False, "level: intern / new grad"
    if level == "junior":   # Junior / Associate / "Engineer I": 1-3 years, if she wants them
        return bool(cfg.get("allow_junior")), "level: junior"
    if level == "staff":
        return (bool(cfg.get("allow_staff")) and size != "large"), "level: staff"
    if size == "large" and level == "senior":
        allow = cfg.get("large_company_allow") or []
        if _match(title, allow):
            return True, ""
        return False, "level: senior title at a large company"
    return True, ""


YEARS = re.compile(
    r"(?<![\d.$])(\d{1,2})\s*(?:(?:-|–|—|to)\s*(\d{1,2})\s*\+?|\+|\s*or more|\s*plus)?\s*"
    r"(?:years?|yrs?)\b(?=[^.;\n]{0,80}?\bexperience)", re.IGNORECASE)


def years_required(text: str) -> str:
    """The experience a posting asks for, e.g. '1-3 yrs' or '5+ yrs' ('' if it doesn't say).
    Takes the lowest requirement mentioned (the 'preferred' figure is usually higher)."""
    found = []
    for m in YEARS.finditer(text or ""):
        lo, hi = int(m.group(1)), m.group(2)
        if 0 < lo <= 20 and (not hi or lo < int(hi) <= 25):
            found.append((lo, f"{lo}-{hi} yrs" if hi else f"{lo}+ yrs"))
    return min(found)[1] if found else ""


def is_health(job: dict) -> bool:
    if "health" in job.get("tags", []):
        return True
    return len(HEALTH_TERMS.findall(job.get("description", ""))) >= 3


def llm_focused(description: str) -> bool:
    """Building with LLMs, not training them: LLM terms present and outweighing training."""
    llm_hits = len(LLM_TERMS.findall(description))
    return llm_hits >= 2 and len(TRAINING_TERMS.findall(description)) < llm_hits


# A conditional title that itself says AI ("Customer Engineer, AI", "Senior Consultant -
# GenAI") needs no proof in the description. Not "ML" / "machine learning": an ML Engineer
# title alone says nothing about LLM product work.
AI_IN_TITLE = re.compile(r"\b(ai|genai|gen ai|generative ai|llms?|agentic)\b", re.IGNORECASE)


def resolve_track(job: dict, tracks: list[dict], lenient: bool = False) -> tuple[dict | None, str]:
    """First track whose titles match wins. Returns (track, reason-if-rejected).

    `lenient` keeps conditional titles whose (often truncated) description doesn't show LLM
    work, noting `job["check"]` — for lists she reviews by hand."""
    title, desc = job.get("title", ""), job.get("description", "")
    health = None
    for t in tracks:
        if _match(title, t.get("titles", [])):
            return t, ""
        if t.get("titles_if_health") and _match(title, t["titles_if_health"]):
            health = is_health(job) if health is None else health
            if health:
                return t, ""
        if t.get("conditional_titles") and _match(title, t["conditional_titles"]):
            if llm_focused(desc) or AI_IN_TITLE.search(title):
                return t, ""
            if lenient:
                job["check"] = "check the description is LLM / GenAI work"
                return t, ""
            return None, "title needs LLM product work; description doesn't show it"
    return None, "title not in any track"


def blocker(job: dict, country: str) -> str:
    """A hard reason to skip this role, or ''."""
    if country == "US":
        m = SPONSOR_BLOCKERS.search(job.get("description", ""))
        if m:
            return f"blocker: “{m.group(0).strip()}”"
    return ""


def is_contract(job: dict) -> str:
    """The matched phrase if this is a contract / C2C / staffing-vendor posting, else ''."""
    m = CONTRACT_POSTING.search(f"{job.get('title', '')}\n{job.get('description', '')}")
    return m.group(0).strip() if m else ""


# Startup evidence in a posting: funding stage, accelerator, VC backing, or a small team.
STARTUP_TEXT = re.compile(
    r"\b(pre-?seed|seed[- ](stage|round|funded|funding)|series [abc]\b|"
    r"y ?combinator|\(yc [swfx]?\d{2}\)|\byc [swf]\d{2}\b|venture[- ]backed|vc[- ]backed|"
    r"early[- ]stage (startup|company)|we(\'re| are) an? (early[- ]stage |fast[- ]growing |"
    r"small |venture[- ]backed )?startup|founding (engineer|team member))", re.IGNORECASE)
HEADCOUNT = re.compile(r"\b(team of|company of)\s+(\d{1,3})(?![\d,.]*\d)\b|"
                       r"\b(\d{1,3})[- ]person (team|company)",
                       re.IGNORECASE)


def looks_like_startup(job: dict) -> bool:
    text = f"{job.get('title', '')}\n{job.get('description', '')}"
    if STARTUP_TEXT.search(text):
        return True
    m = HEADCOUNT.search(text)
    return bool(m) and int(m.group(2) or m.group(3)) <= 150


# US employers exempt from the H-1B cap (no lottery): universities and nonprofit research
# organizations or hospitals affiliated with them.
CAP_EXEMPT_TEXT = re.compile(r"\bcap[- ]exempt\b", re.IGNORECASE)
CAP_EXEMPT_NAME = re.compile(
    r"\b(university|college|institute of technology|school of medicine|research institute|"
    r"medical center|hospital|health system|children'?s|cancer center|clinic)\b", re.IGNORECASE)


def cap_exempt(job: dict) -> bool:
    if CAP_EXEMPT_TEXT.search(job.get("description", "")):
        return True
    return "nonprofit" in job.get("tags", []) and bool(CAP_EXEMPT_NAME.search(job.get("company", "")))
