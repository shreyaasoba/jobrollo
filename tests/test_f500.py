from openpyxl import load_workbook

from jobrollo import f500


def _reg(tmp_path):
    p = tmp_path / "f500.csv"
    p.write_text("rank,name,industry,sector,city,state,year\n"
                 "1,Walmart,General Merchandisers,Retailing,Bentonville,AR,2024\n"
                 "13,JPMorgan Chase,Commercial Banks,Financials,New York,NY,2024\n"
                 "8,Alphabet,Internet Services,Technology,Mountain View,CA,2024\n")
    return f500.load(str(p))


def test_keeps_only_fortune_500_employers_including_aliases(tmp_path):
    reg = _reg(tmp_path)
    jobs = [{"company": "Walmart Inc.", "tags": ["via=adzuna"]},
            {"company": "JPMorganChase", "tags": []},
            {"company": "Google LLC", "tags": ["size=mid"]},
            {"company": "Walmart Pharmacy Staffing Partners", "tags": []},
            {"company": "Acme AI", "tags": []}]
    kept = f500.keep_f500(jobs, reg)
    assert [j["f500"]["name"] for j in kept] == ["Walmart", "JPMorgan Chase", "Alphabet"]
    assert all("size=large" in j["tags"] and "size=mid" not in j["tags"] for j in kept)


def test_excel_has_links_and_status_column(tmp_path):
    rows = [{"company": "Walmart", "f500": {"rank": 1}, "title": "AI Engineer II",
             "url": "https://careers.walmart.com/x", "fit": 70, "track": "ai",
             "resume_path": "resumes/r.pdf", "location": "Bentonville, AR",
             "posted_at": "2026-12-01T00:00:00Z", "years": "2-4 yrs", "sponsor": "H-1B"}]
    path = f500.write_xlsx(rows, str(tmp_path / "out.xlsx"), {"title not in any track": 3}, 10)
    ws = load_workbook(path)["Fortune 500 roles"]
    head = [c.value for c in ws[1]]
    link = ws.cell(2, head.index("Link") + 1)
    assert link.hyperlink.target == "https://careers.walmart.com/x"
    assert ws.cell(2, head.index("Status") + 1).value == "To apply"
    assert ws.cell(2, head.index("Years asked") + 1).value == "2-4 yrs"


def test_defense_contractors_skipped_by_default(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("rank,name,industry,sector,city,state,year\n"
                 "50,Lockheed Martin,Aerospace,Defense,Bethesda,MD,2024\n")
    reg = f500.load(str(p))
    dropped = {}
    assert f500.keep_f500([{"company": "Lockheed Martin", "tags": []}], reg, dropped=dropped) == []
    assert dropped
    assert len(f500.keep_f500([{"company": "Lockheed Martin", "tags": []}], reg,
                              skip_defense=False)) == 1
