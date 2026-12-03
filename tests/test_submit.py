from jobrollo import submit
from jobrollo.agent.core import AgentResult, Flag
from jobrollo.agent.perception import Field, Observation


class Page:
    def __init__(self, captcha=False):
        self.captcha = captcha

    def query_selector(self, sel):
        return object() if self.captcha and "recaptcha" in sel else None


def _ok_result(**kw):
    r = AgentResult(url="u", filled=["Email", "First Name"], resume_attached=True,
                    stopped_reason="no actionable fields left")
    for k, v in kw.items():
        setattr(r, k, v)
    return r


def _form(*fields):
    return lambda page: Observation("u", list(fields))


FILLED = _form(Field("f0", "text", "Email", value="x", required=True),
               Field("f1", "text", "First Name", required=True))   # filled by us this run


def test_ready_only_when_everything_came_from_her_answers():
    assert submit.ready(Page(), _ok_result(), FILLED) == []


def test_not_ready_reasons():
    cases = [
        (_ok_result(flagged=[Flag("Why us?", "x")]), FILLED, Page(), "left for you"),
        (_ok_result(ai_drafted=["Why us?"]), FILLED, Page(), "AI drafted"),
        (_ok_result(resume_attached=False), FILLED, Page(), "résumé"),
        (_ok_result(stopped_reason="step budget used up"), FILLED, Page(), "stopped early"),
        (_ok_result(), _form(Field("f9", "text", "Phone", required=True)), Page(), "required"),
        (_ok_result(), FILLED, Page(captcha=True), "captcha"),
    ]
    for result, form, page, words in cases:
        reasons = submit.ready(page, result, form)
        assert reasons and any(words in r for r in reasons), (words, reasons)


def test_ai_drafted_answers_are_tracked_even_when_recalled(monkeypatch):
    from jobrollo.agent.policy import Policy

    class LLM:
        def generate(self, prompt, system=None):
            return "I built an LLM pipeline."

    class Mem:
        def __init__(self):
            self.d = {}

        def recall(self, label):
            return self.d.get(label)

        def remember(self, label, value, persist=False):
            self.d[label] = value

    pol, mem = Policy(LLM()), Mem()
    fld = Field("f0", "textarea", "Describe a project", required=True)
    assert pol.decide(Observation("u", [fld]), {}, {}, mem).source == "llm"
    assert pol.decide(Observation("u", [fld]), {}, {}, mem).source == "llm"   # from memory
