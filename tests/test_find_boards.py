"""find-boards: H-1B employers → verified Greenhouse / Lever / Ashby boards in companies.txt."""
import httpx

from jobrollo.discovery import find_boards
from jobrollo.sponsors import Register, normalize


def _reg(rows):
    return Register("US", {normalize(n): {"name": n, "years": {"2026": a}, "sector": s}
                           for n, a, s in rows})


def test_slugs_from_employer_names():
    assert find_boards.slugs_for("Hippocratic AI Inc") == ["hippocraticai", "hippocratic-ai"]
    assert find_boards.slugs_for("ACME, LLC") == ["acme"]


def test_find_verifies_boards_and_appends_new_ones(tmp_path, monkeypatch):
    def handler(request):
        url = str(request.url)
        if url == "https://boards-api.greenhouse.io/v1/boards/acmehealth":
            return httpx.Response(200, json={"name": "Acme Health"})
        if url == "https://boards-api.greenhouse.io/v1/boards/box":
            return httpx.Response(200, json={"name": "Box Office Tickets"})   # different company
        if url.startswith("https://api.ashbyhq.com/posting-api/job-board/legoraai"):
            return httpx.Response(200, json={"jobs": []})
        return httpx.Response(404, json={})

    real = httpx.Client
    monkeypatch.setattr(find_boards.httpx, "Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    reg = _reg([("ACME HEALTH INC", 300, "62"), ("BOX INC", 50, "51"), ("LEGORA AI INC", 12, "54"),
                ("TINY CO", 3, "54"), ("FARM CO", 40, "11")])
    companies = tmp_path / "companies.txt"
    companies.write_text("ashby existing\n")
    cache = str(tmp_path / "probe.json")
    lines = find_boards.find(reg, str(companies), min_approvals=10, cache_path=cache,
                             log=lambda m: None)
    assert lines == ["greenhouse acmehealth h1b health size=large | Acme Health",
                     "ashby legoraai h1b | Legora Ai"]
    text = companies.read_text()
    assert "From USCIS H-1B data" in text and "greenhouse acmehealth" in text
    # A second run uses the cache and adds nothing new.
    monkeypatch.setattr(find_boards, "probe", lambda *a: (_ for _ in ()).throw(AssertionError))
    assert find_boards.find(reg, str(companies), cache_path=cache, log=lambda m: None) == []


def test_display_names_drop_legal_suffixes():
    assert find_boards.display_name("SPOTIFY USA INC") == "Spotify"
    assert find_boards.display_name("Otter.Ai, Inc.") == "Otter.Ai"
    assert find_boards.display_name("Jane Street Group Llc") == "Jane Street"
