"""Tests for the honesty layer — the most important behavior to lock down."""
from jobrollo.answers import resolve_answer
from jobrollo.llm import ASK_HUMAN


class FakeLLM:
    """Returns ASK_HUMAN so we can assert the tool never fabricates for unknown questions."""
    def generate(self, prompt, system=None):
        return ASK_HUMAN


PROFILE = {
    "identity": {"email": "j@x.com"},
    "location": {"city": "New York", "state": "NY", "zip": "10001"},
    "links": {"linkedin": "https://linkedin.com/in/j", "github": "https://github.com/j"},
}
ANSWERS = {
    "require_sponsorship_now_or_future": "Yes",
    "salary_expectation": "135000-160000",
    "typescript_production_experience": ASK_HUMAN,
}


def test_bank_hit():
    assert resolve_answer("Do you require visa sponsorship?", PROFILE, ANSWERS, FakeLLM()) == "Yes"


def test_profile_fact():
    assert "linkedin.com" in resolve_answer("LinkedIn URL", PROFILE, ANSWERS, FakeLLM())


def test_flagged_answer_propagates():
    # A bank value of ASK_HUMAN must flag, never fabricate.
    val = resolve_answer("Have you worked in a TypeScript service?", PROFILE, ANSWERS, FakeLLM())
    # No bank pattern matches this label, so it falls through to the (fake) LLM → ASK_HUMAN.
    assert val == ASK_HUMAN


def test_unknown_question_flags_not_fabricates():
    val = resolve_answer("Describe a time you invented cold fusion.", PROFILE, ANSWERS, FakeLLM())
    assert val == ASK_HUMAN


def test_identity_fields_never_go_to_the_llm():
    profile = {**PROFILE, "identity": {"legal_first_name": "Jane", "legal_last_name": "Doe",
                                       "email": "j@x.com", "phone": "555"}}
    assert resolve_answer("First Name", profile, ANSWERS, FakeLLM()) == "Jane"
    assert resolve_answer("Last Name", profile, ANSWERS, FakeLLM()) == "Doe"
    assert resolve_answer("Full name *", profile, ANSWERS, FakeLLM()) == "Jane Doe"
    assert resolve_answer("Email", profile, ANSWERS, FakeLLM()) == "j@x.com"
    assert resolve_answer("Phone", profile, ANSWERS, FakeLLM()) == "555"


def test_env_file_loads_without_overriding(tmp_path, monkeypatch):
    import os

    from jobrollo.config import load_env
    env = tmp_path / ".env"
    env.write_text("# keys\nJR_TEST_A=from_file\nexport JR_TEST_B='quoted'\nJR_TEST_C=x\n")
    monkeypatch.setenv("JR_TEST_C", "real")
    monkeypatch.delenv("JR_TEST_A", raising=False)
    monkeypatch.delenv("JR_TEST_B", raising=False)
    load_env(str(env))
    assert os.environ["JR_TEST_A"] == "from_file" and os.environ["JR_TEST_B"] == "quoted"
    assert os.environ["JR_TEST_C"] == "real"


def test_learned_answers_saved_scoped_and_reused(tmp_path):
    from jobrollo import learned
    path = str(tmp_path / "learned.yaml")
    long_text = "I use Claude and GPT through their APIs for extraction and evals, " * 2
    saved = learned.save({"What are your compensation expectations? *": "150000",
                          "What AI tools are you using today?": long_text,
                          "Why do you want to join Glean?": "Because Glean...",
                          "Empty": ""}, "US", "Glean", path)
    assert saved == ["What are your compensation expectations? *",
                     "What AI tools are you using today?"]
    data = learned.load(path)
    assert data["US"] == {"what are your compensation expectations?": "150000"}
    assert "what ai tools are you using today?" in data["any"]
    uk = learned.for_country(data, "UK")
    assert "what are your compensation expectations?" not in uk
    answers = {**ANSWERS, "_learned": learned.for_country(data, "US")}
    assert resolve_answer("What are your compensation expectations?", PROFILE, answers,
                          FakeLLM()) == "150000"
    assert resolve_answer("What AI tools are you using today?", PROFILE, answers,
                          FakeLLM()).startswith("I use Claude")
