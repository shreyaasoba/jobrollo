"""Tests for whole-market discovery (JSearch, Adzuna) and how its roles join a batch."""
from datetime import datetime, timedelta, timezone

import httpx

from jobrollo.batch.pipeline import build_batch, enrich
from jobrollo.discovery import aggregators
from jobrollo.discovery.aggregators import name_matches, parse_adzuna, parse_jsearch
from jobrollo.discovery.ats_search import Company
from jobrollo.tracker import pair_key, url_key

NOW = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
LLM_JD = "Build LLM agents with RAG and evals for customers."
TRACKS = [{"name": "ai", "resume": "ai.pdf", "titles": ["AI Engineer"], "skills": ["llm"]}]


def _jsearch_row(**kw):
    row = {"job_title": "Senior AI Engineer", "employer_name": "Acme Inc.",
           "job_apply_link": "https://www.linkedin.com/jobs/view/1",
           "apply_options": [{"publisher": "Greenhouse",
                              "apply_link": "https://job-boards.greenhouse.io/acme/jobs/9?gh_src=x"}],
           "job_city": "Austin", "job_state": "TX", "job_country": "US", "job_is_remote": False,
           "job_posted_at_datetime_utc": (NOW - timedelta(hours=3)).isoformat(),
           "job_description": LLM_JD, "job_publisher": "LinkedIn"}
    row.update(kw)
    return row


def test_jsearch_prefers_a_fillable_ats_link():
    job = parse_jsearch(_jsearch_row())
    assert job.ats == "greenhouse" and "greenhouse.io/acme/jobs/9" in job.url
    assert job.location == "Austin, TX, US" and job.country_hint == "US"
    assert job.tags == ["via=LinkedIn"]


def test_jsearch_without_ats_link_is_manual():
    job = parse_jsearch(_jsearch_row(apply_options=[], job_is_remote=True))
    assert job.ats == "jsearch" and job.url.startswith("https://www.linkedin.com")
    assert job.location.startswith("Remote - US")


def test_adzuna_parse():
    job = parse_adzuna({"title": "<strong>AI</strong> Engineer", "redirect_url": "https://adz/1",
                        "company": {"display_name": "Beta"},
                        "location": {"display_name": "London, UK"},
                        "created": "2026-11-05T08:00:00Z", "description": "LLM work"}, "UK")
    assert job.title == "AI Engineer" and job.ats == "adzuna" and job.country_hint == "UK"
    assert job.posted_at == "2026-11-05T08:00:00+00:00"


def test_name_matches_whole_words_only():
    assert name_matches("EY Global Delivery", ["EY"])
    assert not name_matches("Disney", ["EY"])
    assert not name_matches("Acme Intelligence", ["Intel"])
    assert name_matches("Jobs via Dice", ["Dice"])


def test_keys_ignore_tracking_params_and_company_suffixes():
    assert url_key("https://x.io/jobs/9?gh_src=abc") == url_key("https://x.io/jobs/9/")
    assert pair_key("Anthropic, PBC", "AI Engineer") == pair_key("Anthropic", "ai engineer")


def test_enrich_tags_market_roles():
    cfg = {"aggregators": {"large_employers": ["Google"]}}
    comps = [Company("ashby", "abridge", ["size=mid", "health"], "Abridge")]
    jobs = enrich([
        {"company": "Abridge AI Inc.", "description": "", "tags": ["via=LinkedIn"]},
        {"company": "Google LLC", "description": "", "tags": ["via=LinkedIn"]},
        {"company": "Helpful Org", "description": "We are a 501(c)(3).", "tags": ["via=adzuna"]},
        {"company": "Board Co", "description": "a nonprofit organization", "tags": ["size=mid"]},
    ], comps, cfg)
    assert "health" in jobs[0]["tags"]
    assert "size=large" in jobs[1]["tags"]
    assert "nonprofit" in jobs[2]["tags"]
    assert jobs[3]["tags"] == ["size=mid"]          # companies.txt roles are left alone


def test_board_and_market_copies_of_a_role_count_once():
    posted = (NOW - timedelta(hours=3)).isoformat()
    board = {"company": "Acme", "title": "AI Engineer", "location": "Austin, TX",
             "ats": "greenhouse", "url": "https://job-boards.greenhouse.io/acme/jobs/9",
             "posted_at": posted, "description": LLM_JD, "country_hint": "", "tags": []}
    market = {**board, "company": "Acme Inc.", "url": board["url"] + "?gh_src=li",
              "tags": ["via=LinkedIn"]}
    manual = {**board, "company": "Zeta", "ats": "jsearch", "url": "https://linkedin.com/j/2",
              "tags": ["via=LinkedIn"]}
    picked, _, rejected = build_batch([board, market, manual], {"tracks": TRACKS}, set(),
                                      None, {}, now=NOW)
    assert len(picked) == 2 and rejected["duplicate (another source or location)"] == 1
    modes = {j["company"]: (j["apply_mode"], j["source"]) for j in picked}
    assert modes == {"Acme": ("auto", "greenhouse"), "Zeta": ("manual", "LinkedIn")}


def test_jsearch_needs_key_and_respects_request_cap(monkeypatch):
    logs = []
    monkeypatch.delenv("JSEARCH_API_KEY", raising=False)
    assert aggregators.jsearch({"queries": {"US": ["AI Engineer"]}}, ["US"], [], logs.append) == []
    assert "skipped" in logs[-1]

    calls = []

    def handler(request):
        calls.append(request.url.params["country"])
        return httpx.Response(200, json={"data": [_jsearch_row()]})

    real_client = httpx.Client
    monkeypatch.setattr(aggregators.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setenv("JSEARCH_API_KEY", "k")
    cfg = {"max_requests_per_batch": 2,
           "queries": {"US": ["AI Engineer", "LLM Engineer"], "UK": ["AI Engineer"]}}
    jobs = aggregators.jsearch(cfg, ["US", "UK"], ["Acme"], logs.append)
    assert calls == ["us", "us"]                    # capped at 2 requests
    assert jobs == []                               # employer excluded


def test_board_from_url():
    from jobrollo.discovery.ats_search import board_from_url
    assert board_from_url("https://job-boards.greenhouse.io/acme/jobs/9?x=1") == ("greenhouse", "acme")
    assert board_from_url("https://jobs.eu.lever.co/mistral/abc") == ("lever", "mistral")
    assert board_from_url("https://jobs.ashbyhq.com/reducto/uuid") == ("ashby", "reducto")
    assert board_from_url("https://www.linkedin.com/jobs/view/1") is None


def test_learn_companies_appends_new_boards_once(tmp_path):
    from jobrollo.discovery.ats_search import learn_companies, load_companies
    path = tmp_path / "companies.txt"
    path.write_text("greenhouse acme size=mid | Acme\n# [not found] ashby gone | Gone\n")
    jobs = [{"url": "https://job-boards.greenhouse.io/acme/jobs/1", "company": "Acme", "tags": []},
            {"url": "https://jobs.ashbyhq.com/gone/2", "company": "Gone", "tags": []},
            {"url": "https://jobs.lever.co/newco/3", "company": "NewCo | Inc",
             "tags": ["via=LinkedIn", "size=large", "nonprofit"]},
            {"url": "https://jobs.lever.co/newco/4", "company": "NewCo", "tags": []}]
    new = learn_companies(str(path), jobs, load_companies(str(path)))
    assert new == ["lever newco size=large nonprofit | NewCo   Inc"]
    assert learn_companies(str(path), jobs, load_companies(str(path))) == []
    assert load_companies(str(path))[-1].tags == ["size=large", "nonprofit"]


def test_presets_and_nonprofit_only(tmp_path):
    from jobrollo.batch.pipeline import next_batch_path
    from jobrollo.cli import apply_preset
    cfg = {"batch": {"countries": ["US", "UK"]},
           "aggregators": {"jsearch": {"enabled": True, "queries": {"US": ["a"]}},
                           "adzuna": {"enabled": True, "queries": {"US": ["b"]}}}}
    apply_preset(cfg, {"batch": {"countries": ["US"], "nonprofit_only": True},
                       "jsearch_queries": {"US": ["AI Engineer nonprofit"]},
                       "adzuna_queries": {}})
    assert cfg["batch"]["countries"] == ["US"] and cfg["batch"]["nonprofit_only"]
    assert cfg["aggregators"]["jsearch"]["queries"] == {"US": ["AI Engineer nonprofit"]}
    assert cfg["aggregators"]["adzuna"]["queries"] == {}

    posted = (NOW - timedelta(hours=3)).isoformat()
    base = {"title": "AI Engineer", "location": "Boston, MA", "ats": "jsearch",
            "posted_at": posted, "description": LLM_JD, "country_hint": ""}
    jobs = enrich([{**base, "company": "Boston Children's Hospital", "url": "u1",
                    "tags": ["via=x"]},
                   {**base, "company": "Profit Co", "url": "u2", "tags": ["via=x"]}], [], {})
    picked, _, rejected = build_batch(jobs, {"tracks": TRACKS, **cfg}, set(), None, {}, now=NOW)
    assert [j["company"] for j in picked] == ["Boston Children's Hospital"]
    assert rejected["not a nonprofit"] == 1

    (tmp_path / "batch_001.json").write_text("[]")
    (tmp_path / "batch_002_us.json").write_text("[]")
    assert next_batch_path(str(tmp_path), "nonprofit").endswith("batch_003_nonprofit.json")


def test_staffing_vendors_excluded_only_when_opted_in(monkeypatch):
    seen = []
    monkeypatch.setattr(aggregators, "jsearch",
                        lambda cfg, countries, exclude, log: seen.append(exclude) or [])
    agg = {"jsearch": {"enabled": True}, "exclude_employers": ["MyVendor"]}
    aggregators.search_all(agg, ["US"])
    aggregators.search_all({**agg, "exclude_staffing_vendors": True}, ["US"])
    assert seen[0] == ["MyVendor"]
    assert "MyVendor" in seen[1] and "TEKsystems" in seen[1]
    assert name_matches("Insight Global, Inc.", aggregators.DEFAULT_EXCLUDE)
    assert not name_matches("Haystack AI", aggregators.DEFAULT_EXCLUDE)


def test_jsearch_uses_search_v2_and_reads_its_jobs_list(monkeypatch):
    paths = []

    def handler(request):
        paths.append(request.url.path)
        return httpx.Response(200, json={"data": {"jobs": [_jsearch_row()], "cursor": "x"}})

    real_client = httpx.Client
    monkeypatch.setattr(aggregators.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setenv("JSEARCH_API_KEY", "k")
    jobs = aggregators.jsearch({"queries": {"US": ["AI Engineer"]}}, ["US"], [], lambda m: None)
    assert paths == ["/search-v2"] and len(jobs) == 1 and jobs[0].ats == "greenhouse"
