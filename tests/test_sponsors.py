"""Phase 1: Netherlands, sponsor registers (UK / NL / US H-1B), cap-exempt, startups."""
from datetime import datetime, timedelta, timezone

import httpx

from jobrollo import sponsors
from jobrollo.batch.geo import resolve_country
from jobrollo.batch.pipeline import build_batch, render_markdown
from jobrollo.batch.rules import cap_exempt, looks_like_startup
from jobrollo.sponsors import Register, merge_us, normalize, parse_nl, parse_uk, parse_us

NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
ALL = ["US", "UK", "NL", "AE", "IN", "BH"]
LLM_JD = "Build LLM agents with RAG and evals for customers using Claude and GPT."
TRACKS = [{"name": "ai", "resume": "ai.pdf", "titles": ["AI Engineer"],
           "skills": ["llm", "rag", "evals"]}]
CFG = {"tracks": TRACKS, "batch": {"size": 10, "min_fit": 0, "countries": ALL}}


def _job(company, location="Remote - US", desc=LLM_JD, title="AI Engineer", tags=None):
    return {"company": company, "title": title, "location": location, "ats": "greenhouse",
            "url": f"https://x/{company}/{location}", "description": desc, "country_hint": "",
            "posted_at": (NOW - timedelta(hours=3)).isoformat(), "tags": tags or []}


def _reg(cc, names, **info):
    return Register(cc, {normalize(n): {"name": n, **info} for n in names}, NOW.isoformat())


# ---- names and lookup ---------------------------------------------------------------------

def test_normalize_strips_legal_suffixes():
    assert normalize("Acme Health, Inc.") == "acme health"
    assert normalize("ACME B.V.") == "acme"
    assert normalize("The Acme Group Ltd") == "acme"
    assert normalize("Johnson & Johnson") == "johnson and johnson"


def test_lookup_exact_then_prefix_and_short_names_exact_only():
    reg = _reg("UK", ["Acme Health Technologies Limited", "Box Ltd", "Hippocratic AI Inc"])
    assert reg.lookup("Hippocratic AI") == (reg.employers["hippocratic ai"], True)
    info, exact = reg.lookup("Acme Health")
    assert info["name"] == "Acme Health Technologies Limited" and not exact
    assert reg.lookup("Box, Inc.")[1] is True
    assert reg.lookup("Bo") is None
    assert reg.lookup("Acme Healthcare") is None   # not a whole-word prefix
    reg = _reg("UK", ["Elastic Path Software (UK) Ltd", "Adyen N.V. London Branch"])
    assert reg.lookup("Elastic") is None           # a different company, not a suffix
    assert reg.lookup("Adyen")[0]["name"] == "Adyen N.V. London Branch"


# ---- parsers ------------------------------------------------------------------------------

def test_parse_uk_keeps_skilled_worker_route_and_quoted_names():
    csv_text = ("﻿Organisation Name,Town/City,County,Type & Rating,Route\n"
                '"Acme, Ltd",London,,Worker (A rating),Skilled Worker\n'
                "Choir Ltd,Leeds,,Worker (A rating),Tier 2 Ministers of Religion\n")
    out = parse_uk(csv_text)
    assert list(out) == ["acme"] and out["acme"]["city"] == "London"


def test_parse_nl_table_rows():
    page = ('<table><thead><tr><th scope="col">Organisation</th></tr></thead><tbody>'
            '<tr><th scope="row">Booking.com B.V.</th><td>31047344</td></tr>'
            '<tr><th scope="row">Philips &amp; Co N.V.</th><td>17001910</td></tr></tbody></table>')
    out = parse_nl(page)
    assert out["bookingcom"]["kvk"] == "31047344"
    assert out["philips and"]["name"] == "Philips & Co N.V."


def test_parse_us_old_and_new_formats_and_merge_years():
    old = (b"Fiscal Year,Employer,Initial Approval,Initial Denial,Continuing Approval,"
           b"Continuing Denial,NAICS,Tax ID,State,City,ZIP\n"
           b"2024,ACME HEALTH INC,3,0,10,0,54,1,WA,SEATTLE,98101\n"
           b"2024,ACME HEALTH INC,2,0,1,0,54,1,WA,SEATTLE,98101\n")
    new = ("Line by line\tFiscal Year\tEmployer (Petitioner) Name\tTax ID\t"
           "New Employment Approval\tNew Employment Denial\tContinuation Approval\n"
           "1\t2025\tAcme Health, Inc.\t1\t4\t0\t9\n"
           "2\t2025\tZero Co LLC\t2\t0\t1\t5\n").encode("utf-16")
    a, b = parse_us(old), parse_us(new)
    assert a["acme health"]["years"] == {"2024": 5}      # initial approvals only, rows summed
    assert b["acme health"]["years"] == {"2025": 4}
    merged = merge_us(merge_us({}, a), b)
    assert merged["acme health"]["approvals"] == 4 and merged["acme health"]["latest_year"] == "2025"
    assert merged["zero"]["approvals"] == 0               # no new approvals in any year
    # Re-importing a year replaces it rather than doubling it.
    assert merge_us(merged, b)["acme health"]["years"] == {"2024": 5, "2025": 4}


def test_import_us_saves_and_loads(tmp_path):
    f = tmp_path / "h1b.csv"
    f.write_text("Fiscal Year,Employer,Initial Approval\n2025,Acme Inc,7\n")
    sponsors.import_us([str(f)], str(tmp_path / "d"))
    reg = sponsors.load_registers(str(tmp_path / "d"))["US"]
    assert reg.lookup("Acme")[0]["approvals"] == 7


def test_refresh_downloads_uk_and_nl(tmp_path, monkeypatch):
    rows = "".join(f'<tr><th scope="row">Firm {i} B.V.</th><td>{i}</td></tr>' for i in range(1200))

    def handler(request):
        url = str(request.url)
        if "api/content" in url:
            return httpx.Response(200, json={"details": {"attachments": [
                {"url": "https://assets.example/register.csv"}]}})
        if url.endswith(".csv"):
            return httpx.Response(200, text="Organisation Name,Town/City,County,Type & Rating,Route\n"
                                             "Acme Ltd,London,,A,Skilled Worker\n")
        return httpx.Response(200, text=f"<table>{rows}</table>")

    real = httpx.Client
    monkeypatch.setattr(sponsors.httpx, "Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    logs = []
    got = sponsors.refresh(["UK", "NL", "US"], str(tmp_path), logs.append)
    assert set(got) == {"UK", "NL"} and len(got["NL"]) == 1200
    regs = sponsors.load_registers(str(tmp_path))
    assert regs["UK"].lookup("Acme")
    # Fresh registers are not downloaded again.
    monkeypatch.setattr(sponsors, "refresh", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert set(sponsors.ensure_fresh(["UK", "NL"], str(tmp_path), log=logs.append)) == {"UK", "NL"}


def test_nl_page_layout_change_is_not_saved(tmp_path, monkeypatch):
    real = httpx.Client
    monkeypatch.setattr(sponsors.httpx, "Client", lambda **kw: real(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<p>moved</p>")), **kw))
    logs = []
    assert sponsors.refresh(["NL"], str(tmp_path), logs.append) == {}
    assert "failed" in logs[-1] and not sponsors.load_registers(str(tmp_path))


# ---- geo, startups, cap-exempt ------------------------------------------------------------

def test_netherlands_locations():
    for loc in ("Amsterdam", "Den Haag", "The Hague, Netherlands", "Eindhoven", "Utrecht, NL"):
        assert resolve_country(loc, "", ALL) == "NL", loc
    assert resolve_country("", "NL", ALL) == "NL"
    assert resolve_country("Amsterdam", "", ["US", "UK"]) is None
    assert resolve_country("Brussels", "", ALL) is None


def test_startup_detection():
    assert looks_like_startup({"description": "We're a Series A startup backed by a16z."})
    assert looks_like_startup({"description": "Join a team of 12 engineers."})
    assert looks_like_startup({"description": "Acme (YC W24) builds agents."})
    assert not looks_like_startup({"description": "Join a team of 4,000 across 30 countries."})
    assert not looks_like_startup({"description": "Bring a startup mindset to a global bank."})


def test_cap_exempt():
    assert cap_exempt({"company": "Stanford University", "tags": ["nonprofit"], "description": ""})
    assert cap_exempt({"company": "Acme", "tags": [], "description": "This role is H-1B cap-exempt."})
    assert not cap_exempt({"company": "Stanford University", "tags": [], "description": ""})


# ---- the batch ----------------------------------------------------------------------------

def test_nl_needs_ind_register_only_when_loaded():
    jobs = [_job("Booking.com", "Amsterdam"), _job("Tiny Shop", "Rotterdam")]
    regs = {"NL": _reg("NL", ["Booking.com B.V."])}
    picked, _, rejected = build_batch(jobs, CFG, set(), now=NOW, sponsors=regs)
    assert [j["company"] for j in picked] == ["Booking.com"]
    assert picked[0]["sponsor"] == "IND recognised sponsor"
    assert rejected["NL: not an IND recognised sponsor"] == 1
    picked, _, _ = build_batch(jobs, CFG, set(), now=NOW, sponsors={})
    assert len(picked) == 2


def test_uk_and_us_sponsor_boosts_and_labels():
    jobs = [_job("UK Sponsor", "London"), _job("UK Other", "London"),
            _job("H1B Co"), _job("No H1B Co"), _job("Approx", "Leeds")]
    regs = {"UK": _reg("UK", ["UK Sponsor Ltd", "Approx Health Ltd"]),
            "US": _reg("US", ["H1B Co Inc"], approvals=12, latest_year="2025")}
    picked, _, _ = build_batch(jobs, CFG, set(), now=NOW, sponsors=regs)
    by = {j["company"]: j for j in picked}
    base = by["UK Other"]["fit"]
    assert by["UK Sponsor"]["fit"] == min(100, base + 10)
    assert by["H1B Co"]["sponsor"] == "sponsors H-1B (12 in FY2025)"
    assert by["H1B Co"]["fit"] == min(100, by["No H1B Co"]["fit"] + 10)
    assert by["Approx"]["sponsor"].endswith("(name match approximate)")
    assert by["Approx"]["fit"] == min(100, base + 5)
    md = render_markdown(picked, "b", {}, 5, 5)
    assert "| Sponsor |" in md and "sponsors H-1B (12 in FY2025)" in md


def test_cap_exempt_label_on_us_nonprofits():
    jobs = [_job("University of Washington", tags=["nonprofit"])]
    picked, _, _ = build_batch(jobs, CFG, set(), now=NOW, sponsors={})
    assert picked[0]["sponsor"] == "H-1B cap-exempt (no lottery)" and picked[0]["cap_exempt"]


def test_startups_only_uses_tags_and_posting_evidence():
    jobs = [_job("Tagged", tags=["size=startup"]), _job("Seed Co", desc=LLM_JD + " Seed-stage startup."),
            _job("Mid Co", tags=["size=mid"], desc=LLM_JD + " Series B."),
            _job("Plain Co")]
    cfg = {**CFG, "batch": {**CFG["batch"], "startups_only": True}}
    picked, _, rejected = build_batch(jobs, cfg, set(), now=NOW, sponsors={})
    assert sorted(j["company"] for j in picked) == ["Seed Co", "Tagged"]
    assert all(j["company_size"] == "startup" for j in picked)
    assert rejected["not a startup"] == 2


def test_parse_us_xlsx_counts_new_and_transfer_approvals(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Line by line", "Fiscal Year   ", "Employer (Petitioner) Name", "Tax ID",
               "New Employment Approval", "Continuation Approval", "Change of Employer Approval"])
    ws.append(["1", "2026", "Acme Health Inc", "1", 2, 50, 3])
    ws.append(["2", "2026", "", "", 0, 0, 1])            # blank name rows are skipped
    f = tmp_path / "Employer Information.xlsx"
    wb.save(f)
    out = parse_us(f.read_bytes())
    assert out == {"acme health": {"name": "Acme Health Inc", "years": {"2026": 5}}}


def test_us_sponsors_only_keeps_h1b_sponsors_and_cap_exempt():
    jobs = [_job("H1B Co"), _job("Zero Co"), _job("Unknown Co"),
            _job("University of Somewhere", tags=["nonprofit"]),
            _job("UK Firm", "London")]
    regs = {"US": Register("US", {
        normalize("H1B Co Inc"): {"name": "H1B Co Inc", "approvals": 4, "latest_year": "2026"},
        normalize("Zero Co LLC"): {"name": "Zero Co LLC", "approvals": 0, "latest_year": "2026"}},
        NOW.isoformat())}
    cfg = {**CFG, "batch": {**CFG["batch"], "us_sponsors_only": True}}
    picked, _, rejected = build_batch(jobs, cfg, set(), now=NOW, sponsors=regs)
    assert sorted(j["company"] for j in picked) == ["H1B Co", "UK Firm", "University of Somewhere"]
    assert rejected["US: no H-1B approvals, not cap-exempt, not a startup"] == 2
    # Startups pass too (unless us_allow_startups is off).
    jobs2 = jobs + [_job("Seed Co", desc=LLM_JD + " Seed-stage startup.")]
    picked, _, _ = build_batch(jobs2, cfg, set(), now=NOW, sponsors=regs)
    assert "Seed Co" in {j["company"] for j in picked}
    cfg_off = {**cfg, "batch": {**cfg["batch"], "us_allow_startups": False}}
    picked, _, _ = build_batch(jobs2, cfg_off, set(), now=NOW, sponsors=regs)
    assert "Seed Co" not in {j["company"] for j in picked}
    # Without the H-1B data loaded, nothing is dropped.
    picked, _, _ = build_batch(jobs, cfg, set(), now=NOW, sponsors={})
    assert len(picked) == 5


def test_your_cap_exempt_list_labels_and_passes_the_us_filter(tmp_path):
    f = tmp_path / "cap_exempt.yaml"
    f.write_text("- {name: Fred Hutchinson Cancer Center, aliases: [Fred Hutch], status: likely}\n"
                 "- {name: Oregon Health & Science University, aliases: [OHSU], status: yes}\n"
                 "- {name: Allen Institute, status: confirm}\n")
    capx = sponsors.load_cap_exempt(str(f))
    assert capx.lookup("OHSU")[0]["status"] == "yes"          # bare `yes` in YAML handled
    jobs = [_job("Fred Hutch"), _job("Oregon Health and Science University"),
            _job("Allen Institute"), _job("Unlisted Lab")]
    regs = {"US": Register("US", {}, NOW.isoformat()), "CAP_EXEMPT": capx}
    cfg = {**CFG, "batch": {**CFG["batch"], "us_sponsors_only": True}}
    picked, _, rejected = build_batch(jobs, cfg, set(), now=NOW, sponsors=regs)
    by = {j["company"]: j["sponsor"] for j in picked}
    assert by == {"Fred Hutch": "likely H-1B cap-exempt (confirm with HR)",
                  "Oregon Health and Science University": "H-1B cap-exempt (no lottery)",
                  "Allen Institute": "possibly H-1B cap-exempt (confirm with HR)"}
    assert rejected["US: no H-1B approvals, not cap-exempt, not a startup"] == 1
