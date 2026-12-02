"""Tests for batch screening, scoring and selection — run offline on fixture postings."""
from datetime import datetime, timedelta, timezone

from jobrollo.batch.geo import resolve_country
from jobrollo.batch.pipeline import build_batch
from jobrollo.batch.rules import blocker, is_contract, level_ok, llm_focused, resolve_track, title_level
from jobrollo.batch.scoring import keyword_score
from jobrollo.discovery import ats_search
from jobrollo.discovery.ats_search import Company, parse_companies
from jobrollo.discovery.workday import posted_days_ago

NOW = datetime(2026, 11, 4, 12, tzinfo=timezone.utc)
ALLOWED = ["US", "UK", "IN", "AE", "BH"]

TRACKS = [
    {"name": "fde", "resume": "fde.pdf", "titles": ["Forward Deployed", "AI Solutions Engineer"],
     "conditional_titles": ["Senior Consultant"]},
    {"name": "clinical", "resume": "clin.pdf", "titles": ["Clinical AI"],
     "titles_if_health": ["AI Engineer"]},
    {"name": "ai", "resume": "ai.pdf", "titles": ["AI Engineer", "LLM Engineer"],
     "conditional_titles": ["Machine Learning Engineer"], "skills": ["llm", "rag", "evals"]},
]
LLM_JD = "Build LLM agents with RAG and evals for customers using Claude and GPT."


def _ago(hours):
    return (NOW - timedelta(hours=hours)).isoformat()


def _job(title, company="Acme", location="Remote - US", hours=5, desc=LLM_JD, tags=None,
         url=None, ats="greenhouse"):
    return {"company": company, "title": title, "location": location, "ats": ats,
            "url": url or f"https://x/{company}/{title}/{location}", "posted_at": _ago(hours),
            "description": desc, "country_hint": "", "tags": tags or []}


# ---- geo ----------------------------------------------------------------------------------

def test_countries_resolve():
    assert resolve_country("Portland, OR", "", ALLOWED) == "US"
    assert resolve_country("Remote - US", "", ALLOWED) == "US"
    assert resolve_country("Remote", "", ALLOWED) == "US"
    assert resolve_country("London, UK", "", ALLOWED) == "UK"
    assert resolve_country("Bengaluru", "", ALLOWED) == "IN"
    assert resolve_country("Dubai", "", ALLOWED) == "AE"
    assert resolve_country("Manama", "", ALLOWED) == "BH"
    assert resolve_country("", "GB", ALLOWED) == "UK"


def test_other_countries_rejected():
    assert resolve_country("Toronto, Canada", "", ALLOWED) is None
    assert resolve_country("Remote - EMEA", "", ALLOWED) is None
    assert resolve_country("Berlin", "", ALLOWED) is None
    assert resolve_country("Boston, MA", "", ["UK"]) is None


# ---- levels -------------------------------------------------------------------------------

def test_title_levels():
    assert title_level("Senior AI Engineer") == "senior"
    assert title_level("AI Engineer II") == "mid"
    assert title_level("AI Engineer") == "mid"
    assert title_level("AI Engineer I") == "junior"
    assert title_level("Associate AI Engineer") == "junior"
    assert title_level("Senior Associate, AI") == "senior"
    assert title_level("AI Engineer Intern") == "entry"
    assert title_level("New Grad Software Engineer, AI") == "entry"
    assert title_level("Staff AI Engineer") == "staff"
    assert title_level("Principal AI Engineer") == "too_senior"
    assert title_level("AI Engineering Manager") == "too_senior"
    assert title_level("AI Engineer Intern") == "entry"
    assert title_level("Founding AI Engineer") == "senior"


def test_level_rule_by_company_size():
    cfg = {"large_company_allow": ["Senior Consultant"]}
    assert level_ok("Senior AI Engineer", "startup", cfg)[0]
    assert level_ok("Senior AI Engineer", "mid", cfg)[0]
    assert not level_ok("Senior AI Engineer", "large", cfg)[0]
    assert level_ok("AI Engineer II", "large", cfg)[0]
    assert level_ok("Senior Consultant, GenAI", "large", cfg)[0]
    assert not level_ok("Staff AI Engineer", "startup", cfg)[0]


# ---- tracks and blockers -------------------------------------------------------------------

def test_track_choice():
    assert resolve_track(_job("Forward Deployed Engineer"), TRACKS)[0]["name"] == "fde"
    assert resolve_track(_job("Senior Clinical AI Engineer"), TRACKS)[0]["name"] == "clinical"
    # A generic AI title goes to the clinical résumé only at a health company.
    assert resolve_track(_job("Senior AI Engineer", tags=["health"]), TRACKS)[0]["name"] == "clinical"
    assert resolve_track(_job("Senior AI Engineer"), TRACKS)[0]["name"] == "ai"
    assert resolve_track(_job("Product Designer"), TRACKS)[0] is None


def test_ml_engineer_only_when_building_with_llms():
    training = "Pretraining and distributed training of foundation models on GPU clusters. CUDA kernels."
    assert resolve_track(_job("Machine Learning Engineer", desc=LLM_JD), TRACKS)[0]["name"] == "ai"
    assert resolve_track(_job("Machine Learning Engineer", desc=training), TRACKS)[0] is None
    assert not llm_focused(training)


def test_sponsorship_blockers_us_only():
    no_sponsor = "We are unable to sponsor visas for this role."
    assert blocker({"description": no_sponsor}, "US")
    assert blocker({"description": "Must be a U.S. citizen."}, "US")
    assert blocker({"description": "Requires an active security clearance."}, "US")
    assert blocker({"description": "Candidates must be authorized to work without the need for "
                                   "current or future sponsorship."}, "US")
    assert not blocker({"description": "We sponsor H-1B visas."}, "US")
    assert not blocker({"description": no_sponsor}, "IN")


# ---- scoring and selection ------------------------------------------------------------------

def test_keyword_score():
    assert keyword_score("We use LLM, RAG and evals", "AI Engineer", ["llm", "rag", "evals"]) == 100
    assert keyword_score("Frontend React work", "Engineer", ["llm", "rag", "evals"]) == 0


CFG = {"tracks": TRACKS, "batch": {"size": 3, "min_fit": 60, "max_per_company": 2,
                                   "nonprofit_us_boost": 10, "llm_scoring": True}}


class FakeLLM:
    def __init__(self, scores):
        self.scores = scores

    def generate(self, prompt, system=None):
        for title, s in self.scores.items():
            if f"JOB: {title} at" in prompt:
                return f'{{"score": {s}, "reason": "fit {s}"}}'
        return '{"score": 50, "reason": "default"}'


def test_board_roles_may_be_older_than_market_roles():
    board = _job("AI Engineer", "Board Co", hours=24 * 20)
    market = _job("AI Engineer", "Market Co", hours=24 * 20, tags=["via=jsearch"])
    stale = _job("AI Engineer", "Stale Co", hours=24 * 40)
    picked, _, rejected = build_batch([board, market, stale], CFG, set(), None, {}, now=NOW)
    assert [j["company"] for j in picked] == ["Board Co"]
    assert rejected["posted more than 30d ago"] == 1 and rejected["posted more than 48h ago"] == 1


def test_batch_prefers_24h_then_48h_then_fills():
    jobs = [
        _job("Senior AI Engineer", "A", hours=30),          # 48h window, strong
        _job("LLM Engineer", "B", hours=5),                  # 24h window, strong
        _job("AI Engineer", "C", hours=10),                  # 24h window, weak
        _job("Forward Deployed Engineer", "D", hours=70,     # too old (market role)
             tags=["via=jsearch"]),
    ]
    llm = FakeLLM({"Senior AI Engineer": 95, "LLM Engineer": 80, "AI Engineer": 30})
    picked, _, rejected = build_batch(jobs, CFG, set(), llm, {}, now=NOW)
    assert [j["company"] for j in picked] == ["B", "A", "C"]
    assert picked[2]["picked_by"].startswith("filled")
    assert rejected["posted more than 48h ago"] == 1


def test_batch_skips_seen_blocked_and_caps_per_company():
    jobs = [_job(f"AI Engineer {n}", "Same", url=f"https://x/{n}") for n in ("II", "III")]
    jobs += [_job("LLM Engineer", "Same", url="https://x/third"),
             _job("AI Engineer", "Seen", url="https://seen"),
             _job("AI Engineer", "Blocked", desc=LLM_JD + " No visa sponsorship.")]
    picked, _, rejected = build_batch(jobs, CFG, {"https://seen"}, None, {}, now=NOW)
    assert [j["company"] for j in picked] == ["Same", "Same"]
    assert rejected["already applied or batched"] == 1
    assert rejected["no sponsorship / citizenship / clearance"] == 1


def test_us_nonprofit_boost_and_resume_choice():
    jobs = [_job("AI Engineer", "Profit", url="https://p"),
            _job("AI Engineer", "Charity", tags=["nonprofit"], url="https://c")]
    picked, _, _ = build_batch(jobs, CFG, set(), FakeLLM({}), {}, now=NOW)
    assert picked[0]["company"] == "Charity" and picked[0]["nonprofit"]
    assert picked[0]["resume_path"] == "ai.pdf" and picked[0]["apply_mode"] == "auto"


def test_same_role_in_many_cities_counts_once():
    jobs = [_job("AI Engineer", "Multi", location=loc) for loc in ("New York, NY", "Austin, TX")]
    picked, _, _ = build_batch(jobs, CFG, set(), None, {}, now=NOW)
    assert len(picked) == 1


# ---- discovery parsing ------------------------------------------------------------------------

def test_parse_companies():
    cs = parse_companies(["# c", "", "greenhouse tempus size=large health | Tempus AI",
                          "lever nabla"])
    assert cs[0] == Company("greenhouse", "tempus", ["size=large", "health"], "Tempus AI")
    assert cs[1].display == "Nabla"


def test_board_parsers_keep_dates_and_descriptions(monkeypatch):
    payloads = {
        "greenhouse": {"jobs": [{"title": "Senior AI Engineer", "absolute_url": "https://g/1",
                                 "location": {"name": "New York, NY"},
                                 "first_published": "2026-11-04T08:00:00-04:00",
                                 "updated_at": "2026-11-04T10:00:00-04:00",
                                 "content": "&lt;p&gt;Build &amp;amp; ship LLM apps&lt;/p&gt;"}]},
        "lever": [{"text": "LLM Engineer", "hostedUrl": "https://l/1", "createdAt": 1762243200000,
                   "categories": {"location": "London"}, "country": "GB",
                   "descriptionPlain": "Agents.", "lists": [], "additionalPlain": ""}],
        "ashby": {"jobs": [{"title": "AI Engineer", "jobUrl": "https://a/1", "location": "Remote",
                            "isRemote": True, "publishedAt": "2026-11-03T12:00:00Z",
                            "descriptionPlain": "Evals.",
                            "address": {"postalAddress": {"addressCountry": "United States"}}}]},
    }
    monkeypatch.setattr(ats_search, "_get_json", lambda url: payloads[
        "greenhouse" if "greenhouse" in url else "lever" if "lever" in url else "ashby"])
    comps = [Company("greenhouse", "g", ["size=large"]), Company("lever", "l"),
             Company("ashby", "a")]
    jobs = {j.ats: j for j in ats_search.discover(comps, ["AI Engineer", "LLM Engineer"])}
    assert jobs["greenhouse"].posted_at == "2026-11-04T12:00:00+00:00"
    assert jobs["greenhouse"].description == "Build & ship LLM apps"
    assert jobs["greenhouse"].tags == ["size=large"]
    assert jobs["lever"].posted_at.startswith("2025-11-04") and jobs["lever"].country_hint == "GB"
    assert jobs["ashby"].country_hint == "United States"


def test_workday_posted_on():
    assert posted_days_ago("Posted Today") == 0
    assert posted_days_ago("Posted Yesterday") == 1
    assert posted_days_ago("Posted 2 Days Ago") == 2
    assert posted_days_ago("Posted 30+ Days Ago") == 30


def test_health_terms_count_plurals():
    from jobrollo.batch.rules import is_health
    assert is_health({"description": "Serving patients, clinicians and hospitals.", "tags": []})


def test_non_engineering_titles_are_excluded():
    jobs = [_job("Forward Deployed Recruiter", "R"), _job("Forward Deployed Engineer", "E")]
    picked, _, rejected = build_batch(jobs, CFG, set(), None, {}, now=NOW)
    assert [j["company"] for j in picked] == ["E"] and rejected["not an engineering role"] == 1


def test_llm_failure_is_reported_and_falls_back_to_keywords():
    class DeadLLM:
        def generate(self, prompt, system=None):
            raise TimeoutError

    events = []
    jobs = [_job("AI Engineer", c) for c in "ABCD"]
    picked, _, _ = build_batch(jobs, CFG, set(), DeadLLM(), {}, now=NOW,
                               on_progress=lambda i, n: events.append(i))
    assert events[-1] == -1 and picked[0]["why"] == "keyword match"


def test_form_url_opens_the_application_form():
    from jobrollo.runner import form_url
    assert form_url({"ats": "lever", "url": "https://jobs.lever.co/acme/123"}) == \
        "https://jobs.lever.co/acme/123/apply"
    assert form_url({"ats": "ashby", "url": "https://jobs.ashbyhq.com/acme/uuid?src=x"}) == \
        "https://jobs.ashbyhq.com/acme/uuid/application"
    gh = "https://job-boards.greenhouse.io/acme/jobs/9"
    assert form_url({"ats": "greenhouse", "url": gh}) == gh
    custom = {"ats": "greenhouse", "company": "Databricks",
              "url": "https://www.databricks.com/company/careers/open-positions/job?gh_jid=77"}
    assert form_url(custom, {"databricks": "databricks"}) == \
        "https://boards.greenhouse.io/embed/job_app?for=databricks&token=77"
    assert form_url({**custom, "board_slug": "db"}).endswith("for=db&token=77")
    assert form_url({"ats": "jsearch", "url": "https://x.com/j"}) == "https://x.com/j"


def test_thank_you_page_detection():
    from jobrollo.runner import SUBMITTED_TEXT
    assert SUBMITTED_TEXT.search("Thank you for applying to Databricks!")
    assert SUBMITTED_TEXT.search("Your application has been submitted.")
    assert not SUBMITTED_TEXT.search("Submit application")


def test_contract_and_c2c_postings_are_skipped():
    for text in ["C2C only", "Corp-to-Corp candidates welcome", "1099 position",
                 "W2 contract, 6 months", "Contract on W2", "Contract-to-hire role",
                 "Contract to perm", "Rate: $65/hr", "$80 per hour", "Hourly rate: DOE",
                 "Our end client is a Fortune 500 bank", "We are an implementation partner"]:
        assert is_contract({"title": "AI Engineer", "description": text}), text
    assert is_contract({"title": "AI Engineer (C2C)", "description": LLM_JD})
    # Legal-AI and ordinary full-time wording must pass.
    for text in [LLM_JD, "Build LLMs for contract review and contract analysis.",
                 "Full-time role. Partner with Finance/HR teams.",
                 "Office within an hour of Seattle. Salary $150,000 - $190,000."]:
        assert not is_contract({"title": "AI Engineer", "description": text}), text


def test_contract_postings_kept_and_labelled_unless_skip_contract():
    jobs = [_job("AI Engineer", "Vendor", desc=LLM_JD + " C2C or W2 contract."),
            _job("AI Engineer", "Legal", desc=LLM_JD + " Automate contract review.")]
    picked, _, _ = build_batch(jobs, CFG, set(), None, {}, now=NOW)
    by = {j["company"]: j for j in picked}
    assert by["Vendor"]["contract"] == "C2C" and by["Legal"]["contract"] == ""
    cfg = {**CFG, "batch": {**CFG.get("batch", {}), "skip_contract": True}}
    picked, _, rejected = build_batch(jobs, cfg, set(), None, {}, now=NOW)
    assert [j["company"] for j in picked] == ["Legal"]
    assert rejected["contract / C2C / staffing vendor"] == 1


def test_junior_titles_only_when_allowed_and_never_interns():
    assert level_ok("Junior AI Engineer", "large", {})[0] is False
    assert level_ok("Junior AI Engineer", "large", {"allow_junior": True})[0] is True
    assert level_ok("AI Engineer I", "mid", {"allow_junior": True})[0] is True
    assert level_ok("AI Engineer Intern", "mid", {"allow_junior": True}) == (False, "level: intern / new grad")


def test_years_required():
    from jobrollo.batch.rules import years_required
    assert years_required("You have 1-3 years of experience building LLM apps.") == "1-3 yrs"
    assert years_required("5+ years of professional experience; 7 years preferred experience") == "5+ yrs"
    assert years_required("2 to 4 years of relevant industry experience") == "2-4 yrs"
    assert years_required("We were founded 10 years ago. Salary $150k.") == ""


def test_conditional_title_that_says_ai_needs_no_description_proof():
    tracks = [{"name": "fde", "titles": ["Forward Deployed"],
               "conditional_titles": ["Customer Engineer", "Senior Consultant"]},
              {"name": "ai", "titles": ["AI Engineer"], "conditional_titles": ["Machine Learning Engineer"]}]
    for title in ("Customer Engineer, AI", "Senior Consultant - GenAI"):
        assert resolve_track({"title": title, "description": ""}, tracks)[0]["name"] == "fde"
    assert resolve_track({"title": "Customer Engineer", "description": ""}, tracks)[0] is None
    assert resolve_track({"title": "Machine Learning Engineer", "description": ""}, tracks)[0] is None
