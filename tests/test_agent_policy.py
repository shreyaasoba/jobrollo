"""Tests for the agent's decision policy — especially the grounding guard.

The guarantee under test: the policy fills a field only with a value grounded in the
candidate's real data; anything it can't ground truthfully becomes `flag_for_human`.
The loop picks the field; the policy decides how to handle it. Honesty is enforced in code.
"""
import tempfile

from jobrollo.agent.memory import Memory
from jobrollo.agent.perception import Field, Observation
from jobrollo.agent.policy import Policy
from jobrollo.llm import ASK_HUMAN


class FakeLLM:
    """Honesty/free-text calls return ASK_HUMAN, so any un-grounded field must be flagged."""
    def generate(self, prompt, system=None):
        return ASK_HUMAN


def _mem():
    return Memory("https://boards.greenhouse.io/acme/jobs/1",
                  store_path=tempfile.mktemp(suffix=".json"))


PROFILE = {"identity": {"email": "j@x.com"}, "location": {}, "links": {}}


def test_grounded_value_from_bank_is_used():
    obs = Observation("u", [Field("f0", "choice", "Do you require visa sponsorship?",
                                  ["Yes", "No"], required=True)])
    answers = {"require_sponsorship_now_or_future": "Yes"}
    action = Policy(FakeLLM()).decide(obs, PROFILE, answers, _mem())
    assert action.tool == "click_choice"
    assert action.value == "Yes"


def test_unanswerable_field_is_flagged_not_fabricated():
    obs = Observation("u", [Field("f0", "text", "Describe your active security clearance.",
                                  required=True)])
    action = Policy(FakeLLM()).decide(obs, PROFILE, {}, _mem())
    assert action.tool == "flag_for_human"


def test_resume_field_triggers_upload():
    obs = Observation("u", [Field("f0", "file", "Resume/CV", required=True)])
    assert Policy(FakeLLM()).decide(obs, PROFILE, {}, _mem()).tool == "upload_resume"


def test_submit_step_finishes_without_acting():
    obs = Observation("u", [Field("f0", "text", "First name", required=True)], at_submit_step=True)
    assert Policy(FakeLLM()).decide(obs, PROFILE, {}, _mem()).tool == "finish"


def test_memory_makes_repeat_fields_consistent():
    mem = _mem()
    answers = {"require_sponsorship_now_or_future": "Yes"}
    obs = Observation("u", [Field("f0", "choice", "Require visa sponsorship?", required=True)])
    a1 = Policy(FakeLLM()).decide(obs, PROFILE, answers, mem)
    assert mem.recall("Require visa sponsorship?") == "Yes"
    assert a1.value == "Yes"


def test_drafted_free_text_is_not_reused_across_applications():
    class DraftLLM:
        def generate(self, prompt, system=None):
            return "Because of the mission."
    path = tempfile.mktemp(suffix=".json")
    mem = Memory("https://job-boards.greenhouse.io/a/1", store_path=path, scope="US")
    obs = Observation("u", [Field("f0", "textarea", "Why do you want to work here?",
                                  required=True)])
    act = Policy(DraftLLM()).decide(obs, PROFILE, {}, mem)
    assert act.value == "Because of the mission."
    mem.flush()
    other = Memory("https://job-boards.greenhouse.io/b/2", store_path=path, scope="US")
    assert other.recall("Why do you want to work here?") is None


def test_saved_answers_are_kept_per_country():
    path = tempfile.mktemp(suffix=".json")
    us = Memory("https://job-boards.greenhouse.io/a/1", store_path=path, scope="US")
    us.remember("Do you require sponsorship?", "Yes")
    us.flush()
    uk = Memory("https://job-boards.greenhouse.io/b/2", store_path=path, scope="UK")
    assert uk.recall("Do you require sponsorship?") is None


class CountingLLM:
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, system=None):
        self.calls += 1
        return "Yes"


def test_consent_questions_are_left_for_the_candidate_without_asking_the_llm():
    llm = CountingLLM()
    for label in ("Interview Recording Consent", "Background Check Consent",
                  "Do you agree to allow Legora to contact you for 2 years?"):
        obs = Observation("u", [Field("f0", "choice", label, ["Yes", "No"], required=True)])
        action = Policy(llm).decide(obs, PROFILE, {}, _mem())
        assert action.tool == "flag_for_human" and "your decision" in action.reason, label
    assert llm.calls == 0


def test_consent_answer_she_typed_before_is_reused():
    from jobrollo.learned import norm
    obs = Observation("u", [Field("f0", "choice", "Background Check Consent", ["Yes", "No"])])
    answers = {"_learned": {norm("Background Check Consent"): "Yes"}}
    action = Policy(CountingLLM()).decide(obs, PROFILE, answers, _mem())
    assert action.tool == "click_choice" and action.value == "Yes"


def test_unlabelled_field_is_flagged_without_an_llm_call():
    llm = CountingLLM()
    obs = Observation("u", [Field("f0", "textarea", "")])
    assert Policy(llm).decide(obs, PROFILE, {}, _mem()).tool == "flag_for_human"
    assert llm.calls == 0


def test_placeholder_text_is_not_taken_as_the_question():
    from jobrollo.agent.perception import _noisy
    assert _noisy("Start typing...") and _noisy("Select...")
    assert not _noisy("Location")


def test_agent_prints_one_line_per_field(monkeypatch):
    from jobrollo.agent import core

    fields = [Field("f0", "text", "Email"), Field("f1", "checkbox", "Data sharing consent", ["I agree"])]
    state = {"filled": set()}

    def fake_perceive(page):
        return Observation("u", [Field(f.ref, f.kind, f.label, f.options,
                                       "x" if f.ref in state["filled"] else "") for f in fields])

    def fake_execute(action, page, resume):
        state["filled"].add(action.ref)
        from jobrollo.agent.actions import ActionResult
        return ActionResult(ok=True)

    monkeypatch.setattr(core, "perceive", fake_perceive)
    monkeypatch.setattr(core, "execute", fake_execute)
    lines = []
    agent = core.Agent(FakeLLM(), resume_path="", log=lines.append)
    page = type("P", (), {"url": "https://jobs.ashbyhq.com/acme/1"})()
    res = agent.run(page, PROFILE, {})
    assert res.filled == ["Email"]
    assert lines[0].startswith("  ✓ Email ←") and lines[1].startswith("  ⚑ left for you: Data sharing")
