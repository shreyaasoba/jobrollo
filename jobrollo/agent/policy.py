"""The decision policy — the agent's "brain."

Design note (learned from running it against real forms): small local models are unreliable
at *picking which field* to act on by opaque ref — one hallucinated ref shouldn't abort a
whole application. So responsibility is split for robustness:

  * The agent LOOP chooses the next field deterministically (first unfilled/pending).
  * The POLICY decides how to handle THAT field: pick the tool from its type, and resolve a
    *grounded* value (answer bank → profile facts → honesty-constrained local LLM). If the value
    can't be grounded, it emits `flag_for_human`. Honesty is enforced in code, not by prompt.

This keeps the interesting, model-driven part (generating and honesty-checking free-text
answers) where the model is strong, and the brittle part (DOM targeting) deterministic.
"""
from __future__ import annotations

import re

from ..answers import CONSENT, _resolve_llm, resolve_fact
from ..my_answers import ALT
from ..llm import ASK_HUMAN
from .actions import Action
from .perception import Field, Observation

# Match only actual résumé-upload fields, not any question that mentions "resume"
# (e.g. "may we share your resume with partners?" is a consent, not an upload).
RESUME_HINT = re.compile(r"^(resume/?cv|attach resume|upload resume|resume\s*$)", re.IGNORECASE)

# Field kind → tool.
TOOL_FOR_KIND = {
    "text": "fill_text",
    "textarea": "fill_text",
    "select": "select_option",
    "choice": "click_choice",
    "radio": "click_choice",
    "checkbox": "click_choice",
    "file": "upload_resume",
}


YES = re.compile(r"^\s*(yes|y|true|i (agree|accept|acknowledge|consent|confirm))\b", re.IGNORECASE)
NO = re.compile(r"^\s*(no|n|false)\b", re.IGNORECASE)


class Policy:
    def __init__(self, llm, ai_for_optional: bool = False):
        self.llm = llm
        # Drafting an answer takes the local model 10-60 s. Optional questions nobody has
        # answered before ("Anything else?", "Pronouns") are skipped unless this is on.
        self.ai_for_optional = ai_for_optional
        self._ai_labels: set[str] = set()   # questions whose answer the AI drafted

    def decide(self, obs: Observation, profile: dict, answers: dict, memory) -> Action:
        pending = obs.actionable()
        if obs.at_submit_step or not pending:
            return Action(tool="finish", reason="form complete or at submit step")

        fld = pending[0]

        # Résumé upload: detected by a file input or a résumé/attach label.
        if fld.kind == "file" or RESUME_HINT.search(fld.label):
            return Action(tool="upload_resume", ref=fld.ref, reason="attach résumé")

        if not fld.label.strip():
            if not fld.required:
                return Action(tool="skip", ref=fld.ref, reason="optional field with no question")
            return Action(tool="flag_for_human", ref=fld.ref,
                          reason="Field has no visible question — please check it")

        # A grounded value: remembered, else your files / answer bank / profile (no AI).
        value, source = memory.recall(fld.label), "memory"
        if value is None:
            value, source = resolve_fact(fld.label, profile, answers), "fact"

        # Checkbox questions are answered only from your answers, never by the AI.
        if fld.kind in ("multiselect", "checkbox"):
            if value and value != ASK_HUMAN:
                if fld.kind == "checkbox" and NO.match(value):
                    return Action(tool="skip", ref=fld.ref, reason="your answer is No — unchecked")
                if fld.kind == "checkbox" and YES.match(value):
                    return Action(tool="check_box", ref=fld.ref, value=value, reason="your answer")
                return Action(tool="pick_many", ref=fld.ref, value=value, reason="your answer")
            if fld.kind == "multiselect":
                return Action(tool="flag_for_human", ref=fld.ref,
                              reason="Multi-select — please choose the applicable options")
            return Action(tool="flag_for_human", ref=fld.ref,
                          reason="Checkbox/consent — your decision")

        if value is None:
            if not fld.required and not self.ai_for_optional:
                return Action(tool="skip", ref=fld.ref, reason="optional, no saved answer")
            value, source = _resolve_llm(fld.label, profile, self.llm), "llm"

        if value == ASK_HUMAN or value == "":
            reason = ("Consent question — your decision" if CONSENT.search(fld.label)
                      else "Not answerable truthfully from profile")
            return Action(tool="flag_for_human", ref=fld.ref, reason=reason)

        if fld.kind in ("text", "textarea"):
            value = value.split(ALT)[0]          # a text box takes your first answer
        key = re.sub(r"\s+", " ", fld.label.strip().lower())
        if source == "llm":
            self._ai_labels.add(key)
        elif source == "memory" and key in self._ai_labels:
            source = "llm"                       # recalled, but the AI wrote it
        if source not in ("memory",):
            memory.remember(fld.label, value, persist=source == "fact")
        tool = TOOL_FOR_KIND.get(fld.kind, "flag_for_human")
        if tool == "flag_for_human":
            return Action(tool="flag_for_human", ref=fld.ref,
                          reason=f"Unsupported field kind: {fld.kind}")
        return Action(tool=tool, ref=fld.ref, value=value, reason="grounded answer",
                      source=source)

    @staticmethod
    def _field(obs: Observation, ref: str | None) -> Field | None:
        return next((f for f in obs.fields if f.ref == ref), None) if ref else None
