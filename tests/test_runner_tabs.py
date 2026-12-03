"""The tab board: forms wait in their own tabs; submitted / closed tabs are recorded."""
from jobrollo import learned, runner
from jobrollo.answers import salary_for
from jobrollo.runner import Tab, TabBoard


class FakeTracker:
    def __init__(self):
        self.rows = []

    def record(self, job, status, **extra):
        self.rows.append((job["company"], status))


class FakePage:
    def __init__(self, body="Apply for this job"):
        self.body, self.closed = body, False
        self.url = "https://jobs.example.com/apply"

    def is_closed(self):
        return self.closed

    def inner_text(self, sel, timeout=None):
        return self.body

    def query_selector(self, sel):
        return object() if getattr(self, "has_form", False) and "file" in sel else None

    def close(self):
        self.closed = True


def test_board_records_submitted_and_closed_tabs_and_saves_typed_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(learned, "PATH", str(tmp_path / "learned.yaml"))
    saved = []
    monkeypatch.setattr(runner.learned, "save",
                        lambda snap, country, company: saved.append(snap) or list(snap))
    monkeypatch.setattr(runner, "_capture", lambda page, labels: {"Notice period": "1 week"})
    tracker = FakeTracker()
    board = TabBoard(tracker)
    a, b, c = FakePage(), FakePage(), FakePage()
    board.add(Tab({"company": "A", "country": "US"}, a, watch=["Notice period"], n=1))
    board.add(Tab({"company": "B", "country": "US"}, b, n=2))
    board.add(Tab({"company": "C"}, c, manual=True, n=3))
    board.poll()                                   # nothing done yet; A's answer captured
    assert tracker.rows == [] and len(board.tabs) == 3
    a.body = "Thank you for applying! We have received your application."
    b.closed = True
    board.poll()
    assert ("A", "submitted_by_user") in tracker.rows and ("B", "closed_by_user") in tracker.rows
    assert saved == [{"Notice period": "1 week"}] and a.closed
    assert [t.job["company"] for t in board.tabs] == ["C"]
    c.closed = True
    board.poll()
    assert ("C", "manual_closed") in tracker.rows and board.tabs == []


def test_wait_returns_when_a_slot_frees(monkeypatch):
    monkeypatch.setattr(runner, "_capture", lambda page, labels: {})
    board = TabBoard(FakeTracker(), interval=0.01)
    pages = [FakePage(), FakePage()]
    for i, pg in enumerate(pages):
        board.add(Tab({"company": f"C{i}"}, pg, n=i))
    calls = {"n": 0}
    real_poll = board.poll

    def poll():
        calls["n"] += 1
        if calls["n"] == 3:
            pages[0].closed = True
        real_poll()

    board.poll = poll
    board.wait(until_below=2)
    assert len(board.tabs) == 1


def test_salary_by_location_rules():
    rules = [{"country": "US", "match": ["San Francisco", "New York"], "answer": "$170,000 - $220,000"},
             {"country": "US", "match": ["Remote"], "answer": "$150,000 - $200,000"},
             {"country": "US", "answer": "$130,000 - $170,000"}]
    assert salary_for(rules, "US", "San Francisco, CA") == "$170,000 - $220,000"
    assert salary_for(rules, "US", "Remote - US") == "$150,000 - $200,000"
    assert salary_for(rules, "US", "Austin, TX") == "$130,000 - $170,000"
    assert salary_for(rules, "UK", "London") is None


def test_thank_you_for_your_interest_above_a_form_is_not_a_submission():
    page = FakePage("Thank you for your interest in Acme! Apply below.")
    page.has_form = True
    assert runner._looks_submitted(page) is False
    page.has_form = False
    assert runner._looks_submitted(page) is True


def test_browser_is_left_open_while_tabs_remain(monkeypatch):
    class Ctx:
        def __init__(self):
            self.calls = 0

        @property
        def pages(self):
            self.calls += 1
            return [FakePage()] if self.calls < 3 else []   # she closes the window

    ctx = Ctx()
    runner.keep_open_until_closed(ctx, interval=0)
    assert ctx.calls >= 3
