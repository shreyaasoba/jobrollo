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
    obs = Observation("u", [Field("f0", "textarea", "", required=True)])
    assert Policy(llm).decide(obs, PROFILE, {}, _mem()).tool == "flag_for_human"
    obs = Observation("u", [Field("f0", "textarea", "")])          # optional: skipped quietly
    assert Policy(llm).decide(obs, PROFILE, {}, _mem()).tool == "skip"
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


# ---- my_answers.yaml, closest option, speed ----------------------------------------------

def _mine(tmp_path, text):
    from jobrollo import my_answers
    f = tmp_path / "my_answers.yaml"
    f.write_text(text)
    return my_answers.load(str(f))


def test_my_answers_file_answers_choices_checkboxes_and_text(tmp_path):
    mine = _mine(tmp_path, """
- q: how did you (hear|find)
  a: [LinkedIn, Job board, Other]
- q: privacy (policy|notice)
  a: yes
- q: current company|currently employed
  a: Acme AI
- q: notice period
  a: 1 month
  country: UK
""")
    llm = CountingLLM()
    ans = {"_mine": mine, "how_did_you_hear": "Referral"}
    pol = Policy(llm)
    act = pol.decide(Observation("u", [Field("f0", "multiselect", "How did you hear about Twilio?",
                                             ["Indeed", "LinkedIn", "Other"])]), PROFILE, ans, _mem())
    assert (act.tool, act.value) == ("pick_many", "LinkedIn || Job board || Other")   # file wins
    act = pol.decide(Observation("u", [Field("f0", "checkbox", "I have read the Applicant Privacy "
                                             "Policy", ["I agree"])]), PROFILE, ans, _mem())
    assert act.tool == "check_box"
    act = pol.decide(Observation("u", [Field("f0", "text", "Current company", required=True)]),
                     PROFILE, ans, _mem())
    assert (act.tool, act.value) == ("fill_text", "Acme AI")
    from jobrollo import my_answers
    assert my_answers.match(my_answers.for_country(mine, "US"), "Notice period") is None
    assert my_answers.match(my_answers.for_country(mine, "UK"), "Notice period") == "1 month"
    assert llm.calls == 0


def test_previously_employed_checkbox_group_uses_the_answer_bank():
    act = Policy(CountingLLM()).decide(
        Observation("u", [Field("f0", "multiselect", "Have you ever been previously employed by "
                                "Spotify?", ["Yes", "No"])]),
        PROFILE, {"previously_worked_here": "No"}, _mem())
    assert (act.tool, act.value) == ("pick_many", "No")


def test_optional_question_without_a_saved_answer_is_skipped_without_ai():
    llm = CountingLLM()
    act = Policy(llm).decide(Observation("u", [Field("f0", "textarea", "Anything else?")]),
                             PROFILE, {}, _mem())
    assert act.tool == "skip" and llm.calls == 0
    act = Policy(llm, ai_for_optional=True).decide(
        Observation("u", [Field("f0", "textarea", "Anything else?")]), PROFILE, {}, _mem())
    assert llm.calls == 1


def test_closest_option_matching():
    from jobrollo.agent.actions import _best_match
    assert _best_match("No", ["Yes", "I am not sure", "No, I have not"]) == 2
    assert _best_match("Masters", ["Bachelor's Degree", "Master's Degree"]) == 1
    assert _best_match("LinkedIn || Other", ["Indeed", "Other"]) == 1
    assert _best_match("Yes", ["Yes, I am authorized", "No"]) == 0
    assert _best_match("No", ["I am not a protected veteran"]) is None


def test_office_days_and_reworded_learned_questions():
    from jobrollo.answers import fuzzy_learned, resolve_fact
    q = ("This role is based in our Boston, MA office. Will you come into the Boston office "
         "five (5) times per week for this role?")
    assert resolve_fact(q, PROFILE, {"comfortable_onsite": "Yes"}) == "Yes"
    saved = {"what ai tools do you use day to day and how?": "Claude, Cursor"}
    assert fuzzy_learned("What AI tools do you use day-to-day, and how?", saved) == "Claude, Cursor"
    assert fuzzy_learned("What tools do you use for testing?", saved) is None


def test_agent_reads_the_form_once_per_round_not_once_per_field(monkeypatch):
    from jobrollo.agent import core
    fields = [Field(f"f{i}", "text", lab) for i, lab in enumerate(["Email", "First name", "Last name"])]
    state = {"filled": set(), "reads": 0}

    def fake_perceive(page):
        state["reads"] += 1
        return Observation("u", [Field(f.ref, f.kind, f.label, f.options,
                                       "x" if f.ref in state["filled"] else "") for f in fields])

    def fake_execute(action, page, resume):
        state["filled"].add(action.ref)
        from jobrollo.agent.actions import ActionResult
        return ActionResult(ok=True)

    monkeypatch.setattr(core, "perceive", fake_perceive)
    monkeypatch.setattr(core, "execute", fake_execute)
    page = type("P", (), {"url": "https://jobs.ashbyhq.com/acme/1"})()
    res = core.Agent(FakeLLM(), resume_path="").run(page, PROFILE, {})
    assert len(res.filled) + len(res.flagged) == 3 and state["reads"] == 2
