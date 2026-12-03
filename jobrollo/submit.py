"""Opt-in auto-submit (`jobrollo apply --auto-submit`), kept OUT of the agent on purpose.

The agent has no submit tool and never will. After the agent has filled a form, the runner
asks `ready()` whether this application is one she has agreed may go without her: only
then does `click_submit()` press the form's own Submit button. Conditions, all required:

  * nothing was left for her (no flagged question);
  * no answer was drafted by the AI — every value came from her profile, my_answers.yaml,
    the answer bank or answers she saved (that is the line she drew);
  * the résumé is attached and no required field is empty;
  * no captcha on the page.

If the click doesn't reach a thank-you page (a validation error, a hidden question), the
tab stays open for her like any other.
"""
from __future__ import annotations

import re

CAPTCHA = ("iframe[src*='recaptcha']", "iframe[src*='hcaptcha']", "iframe[src*='turnstile']",
           "iframe[title*='captcha' i]", ".g-recaptcha", ".h-captcha", ".cf-turnstile",
           "[data-sitekey]")
SUBMIT_TEXT = re.compile(r"^\s*(submit( (my |your )?application)?|send application|"
                         r"apply( now)?|submit & apply)\s*$", re.IGNORECASE)


def has_captcha(page) -> bool:
    for sel in CAPTCHA:
        try:
            if page.query_selector(sel):
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def ready(page, result, perceive=None) -> list[str]:
    """Reasons NOT to auto-submit this filled form; an empty list means it may be submitted."""
    reasons = []
    if result.flagged:
        reasons.append(f"{len(result.flagged)} question(s) left for you")
    if getattr(result, "ai_drafted", None):
        reasons.append(f"AI drafted {len(result.ai_drafted)} answer(s) — you review those")
    if not result.resume_attached:
        reasons.append("résumé not attached")
    if result.stopped_reason not in ("no actionable fields left", "policy finished"):
        reasons.append(f"filling stopped early ({result.stopped_reason})")
    if perceive is None:
        from .agent.perception import perceive
    try:
        done = {re.sub(r"\s+", " ", x.strip().lower()) for x in result.filled}
        empty = [f.label or f.kind for f in perceive(page).unfilled_required()
                 if f.kind != "file"
                 and re.sub(r"\s+", " ", f.label.strip().lower()) not in done]
        if empty:
            reasons.append("required field(s) still empty: " + ", ".join(e[:40] for e in empty[:3]))
    except Exception as e:  # noqa: BLE001
        reasons.append(f"couldn't re-check the form ({type(e).__name__})")
    if has_captcha(page):
        reasons.append("captcha on the page")
    return reasons


def click_submit(page, looks_submitted, wait_s: float = 15) -> bool:
    """Press the form's Submit button once; True only if a thank-you page follows."""
    button = None
    for el in page.query_selector_all("button, input[type=submit]"):
        try:
            text = el.inner_text() if el.evaluate("e => e.tagName") != "INPUT" else (
                el.get_attribute("value") or "")
            if (SUBMIT_TEXT.match(text or "") or el.get_attribute("type") == "submit") \
                    and el.is_visible() and el.is_enabled():
                button = el
                if SUBMIT_TEXT.match(text or ""):
                    break        # a clearly-labelled Submit wins over any type=submit
        except Exception:  # noqa: BLE001
            continue
    if button is None:
        return False
    button.scroll_into_view_if_needed()
    button.click()
    for _ in range(int(wait_s * 2)):
        page.wait_for_timeout(500)
        if looks_submitted(page):
            return True
    return False
