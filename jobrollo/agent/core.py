"""The agent loop.

    while not done and steps < budget:
        obs    = perceive(page)          # eyes
        action = policy.decide(obs, ...) # brain  (LLM plan + grounding guard)
        result = execute(action, page)   # hands
        verify = perceive(page)          # did it take? → self-correction / progress

This is the whole point of the project: one loop that fills *any* application form by
reasoning over its structure, instead of a bespoke script per company. Safety is structural —
there is no submit action, and the loop halts the moment the page looks like a submit/review
step.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .actions import Action, execute
from .memory import Memory
from .perception import Observation, perceive
from .policy import Policy


def _key(label: str) -> str:
    """Stable identity for a field across re-perceptions: its normalized label."""
    return re.sub(r"\s+", " ", (label or "").strip().lower())


def _fkey(f) -> str:
    """Dedup key for a field. Prefer the label; fall back to kind+options for unlabeled ones
    (options are stable across re-perceptions, unlike the positional ref)."""
    return _key(f.label) or f"__{f.kind}:{'|'.join(f.options[:3])}"


def _present(page, ref: str) -> bool:
    """Is the field still on the page? (False after a re-render replaced it.)"""
    try:
        return page.locator(f"[data-la-ref='{ref}']").count() > 0
    except Exception:  # noqa: BLE001 — test doubles / odd pages: assume it is
        return True


@dataclass
class Flag:
    label: str
    reason: str


@dataclass
class AgentResult:
    url: str
    filled: list[str] = field(default_factory=list)
    flagged: list[Flag] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    ai_drafted: list[str] = field(default_factory=list)   # filled with an AI-written answer
    resume_attached: bool = False
    steps: int = 0
    stopped_reason: str = ""


class Agent:
    def __init__(self, llm, resume_path: str, step_budget: int = 60, log=None,
                 ai_for_optional: bool = False):
        self.policy = Policy(llm, ai_for_optional=ai_for_optional)
        self.resume_path = resume_path
        self.step_budget = step_budget
        self.log = log or (lambda msg: None)   # one line per field, so progress is visible

    def run(self, page, profile: dict, answers: dict) -> AgentResult:
        mem = Memory(page.url, scope=profile.get("applying_to", {}).get("country", ""))
        res = AgentResult(url=page.url)
        # Loop-avoidance keys on the field LABEL, not the positional ref: perception
        # reassigns f0..fN every cycle, and choice/select fields don't report a value back,
        # so a ref- or value-based guard would re-act them forever.
        handled: set[str] = set()
        stalls, steps = 0, 0

        # Read the form once, handle every field on it, then read again only to catch
        # questions that appeared because of an answer (re-reading after each field was
        # most of the time a form took).
        while steps < self.step_budget and not res.stopped_reason:
            obs = perceive(page)
            if obs.at_submit_step:
                res.stopped_reason = "reached submit/review step — human gate"
                break
            pending = [f for f in obs.actionable() if _fkey(f) not in handled]
            if not pending:
                res.stopped_reason = "no actionable fields left"
                break

            for fld in pending:
                if steps >= self.step_budget:
                    break
                if not _present(page, fld.ref):
                    if fld is pending[0]:      # can't be found even freshly read: give up on it
                        handled.add(_fkey(fld))
                        continue
                    break        # the form re-rendered: read it again before going on
                steps += 1
                res.steps = steps
                one = Observation(url=obs.url, fields=[fld], at_submit_step=False)
                t0 = time.monotonic()
                action = self.policy.decide(one, profile, answers, mem)
                took = time.monotonic() - t0
                if action.tool == "finish":
                    res.stopped_reason = "policy finished"
                    break

                # One key per field, used for BOTH filtering and marking, so nothing loops —
                # even fields with empty labels (keyed by kind+options as a fallback).
                handled.add(_fkey(fld))
                ok_before = len(res.filled)
                self._apply(action, page, one, res, mem)
                self._log_step(fld, action, len(res.filled) > ok_before, took)

                # Safety net: several actions in a row that neither fill nor flag → stop.
                progressed = (len(res.filled) > ok_before
                              or action.tool in {"flag_for_human", "skip", "upload_resume"})
                stalls = 0 if progressed else stalls + 1
                if stalls >= 6:
                    res.stopped_reason = "no progress — stopping for human review"
                    break
        if not res.stopped_reason:
            res.stopped_reason = "step budget used up"

        mem.flush()
        return res

    # ---- helpers -------------------------------------------------------------

    def _log_step(self, fld, action: Action, filled: bool, took: float) -> None:
        q = re.sub(r"\s+", " ", fld.label or fld.kind).strip()
        q = q if len(q) <= 70 else q[:67] + "…"
        ai = f" (AI, {took:.0f}s)" if took >= 3 else ""
        if action.tool == "flag_for_human":
            self.log(f"  ⚑ left for you: {q} — {action.reason}")
        elif action.tool == "skip":
            pass
        elif action.tool == "upload_resume":
            self.log(f"  📎 résumé {'attached' if self.resume_path else 'missing'}")
        elif filled:
            v = (action.value or "").replace("\n", " ")
            self.log(f"  ✓ {q} ← {v[:50] + ('…' if len(v) > 50 else '')}{ai}")
        else:
            self.log(f"  ✗ couldn't fill: {q}{ai}")

    def _apply(self, action: Action, page, obs: Observation, res: AgentResult, mem: Memory):
        if action.tool == "flag_for_human":
            label = self._label(obs, action.ref)
            res.flagged.append(Flag(label, action.reason or "left for human"))
            return
        if action.tool == "skip":
            label = self._label(obs, action.ref)
            if label:
                res.skipped.append(label)
            return
        out = execute(action, page, self.resume_path)
        if action.tool == "upload_resume":
            res.resume_attached = out.ok
        elif out.ok:
            res.filled.append(self._label(obs, action.ref) or action.value or action.tool)
            if action.source == "llm":
                res.ai_drafted.append(self._label(obs, action.ref) or action.tool)

    @staticmethod
    def _label(obs: Observation, ref: str | None) -> str:
        f = next((x for x in obs.fields if x.ref == ref), None)
        return f.label if f else ""

    @staticmethod
    def _progressed(page, action: Action) -> bool:
        if action.tool in {"upload_resume", "flag_for_human"}:
            return True
        try:
            loc = page.locator(f"[data-la-ref='{action.ref}']")
            return bool(loc.count() and (loc.input_value() or "").strip())
        except Exception:
            return True
