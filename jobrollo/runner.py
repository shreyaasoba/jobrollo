"""The human-gated apply loop.

Drives the autonomous Agent over each job: open the page, let the agent perceive/decide/act
until the form is complete or a submit step appears, then STOP. The runner prints what the
agent filled and what it left for you (and why), and waits for you to review + submit. No code
path here or in the agent clicks submit.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlparse

from rich.console import Console
from rich.panel import Panel

from . import learned, my_answers
from .agent import Agent
from .answers import salary_for
from .tracker import Tracker

console = Console()


@dataclass
class Tab:
    """An application left open in its own tab, waiting for the person."""
    job: dict
    page: object
    watch: list[str] = field(default_factory=list)      # flagged labels to capture answers from
    snapshot: dict[str, str] = field(default_factory=dict)
    manual: bool = False
    n: int = 0


def run(jobs: list[dict], profile: dict, answers: dict, llm, cfg: dict,
        one_at_a_time: bool = False, auto_submit: str = "off") -> None:
    """Fill every job, each in its own tab, without waiting for the person between jobs.

    While she finishes flagged questions and submits in one tab, the next form is filled in
    another. Open tabs are checked every couple of seconds: a thank-you page records the job
    as submitted (and saves the answers she typed); a closed tab records it as closed.
    `runner.max_open_tabs` (default 5) caps how many wait at once; `one_at_a_time` restores
    the old fill → wait → next flow.
    """
    # Imported lazily so `discover`/`check` work without Playwright installed.
    from playwright.sync_api import sync_playwright

    b = cfg.get("browser", {})
    r_cfg = cfg.get("runner", {})
    max_tabs = 1 if one_at_a_time else max(1, int(r_cfg.get("max_open_tabs", 5)))
    tracker = Tracker(cfg.get("tracker_path", "tracker.json"))
    if any(j.get("apply_mode") != "manual" for j in jobs):
        warm_up(llm)
    agent = Agent(llm, resume_path=profile.get("resume_path", ""),
                  step_budget=r_cfg.get("step_budget", 60),
                  log=lambda m: console.print(m, highlight=False),
                  ai_for_optional=r_cfg.get("ai_for_optional", False))
    mine = my_answers.load(cfg.get("my_answers_file", my_answers.PATH))
    if mine:
        console.print(f"[dim]{len(mine)} answers from {cfg.get('my_answers_file', my_answers.PATH)}[/]")
    answers = {**answers, "_mine_all": mine}
    upload_name = (cfg.get("batch") or {}).get("upload_filename")
    gh_slugs = _greenhouse_slugs(cfg)
    board = TabBoard(tracker)

    with sync_playwright() as p:
        context = open_browser(p, b)
        starter = [pg for pg in context.pages]       # the blank tab a profile opens with
        # A field that can't be clicked fails in seconds instead of Playwright's 30 s default.
        context.set_default_timeout(r_cfg.get("action_timeout_ms", 4000))

        for i, job in enumerate(jobs, 1):
            if len(board.tabs) >= max_tabs:
                console.print(f"[yellow]{len(board.tabs)} application(s) are waiting for you "
                              f"(limit {max_tabs}). Finish or close one to continue.[/]")
                board.wait(until_below=max_tabs)
            console.rule(f"[bold]{i}/{len(jobs)}  {job.get('company','')} — {job.get('title','')}")
            tab = _fill_one(job, i, context, agent, profile, answers, cfg, upload_name, gh_slugs,
                            tracker, auto_submit)
            if tab:
                board.add(tab)
            for pg in starter:                      # tidy the empty start tab away
                try:
                    if pg.url in BLANK and len(context.pages) > 1:
                        pg.close()
                except Exception:  # noqa: BLE001
                    pass
            starter = []
            board.poll()
            if i < len(jobs):
                board.wait(seconds=b.get("throttle_between_jobs_s", 2))

        if board.tabs:
            console.print("\n[bold cyan]All forms are filled.[/] Finish and submit the open tabs in "
                          "any order; each is recorded when its thank-you page appears.")
            board.wait()
        keep_open_until_closed(context)
        try:
            context.close()
        except Exception:  # noqa: BLE001
            pass
    console.print(f"\n[green]Done. Tracker: {tracker.path}[/]")


BLANK = ("about:blank", "chrome://newtab/", "chrome://new-tab-page/")


def open_browser(p, b: dict):
    """Google Chrome with JobRollo's own profile (browser.profile_dir), so sign-ins (Gmail,
    LinkedIn, Workday accounts) are remembered between runs. Chrome won't let automation use
    your everyday profile, so this is a separate one: sign in once in its window."""
    profile = os.path.abspath(os.path.expanduser(b.get("profile_dir", ".jobrollo_browser")))
    os.makedirs(profile, exist_ok=True)
    opts = dict(headless=b.get("headless", False), slow_mo=b.get("slow_mo_ms", 0),
                accept_downloads=True, no_viewport=True,
                ignore_default_args=["--enable-automation"],
                args=["--disable-blink-features=AutomationControlled"])
    channel = b.get("channel", "chrome")
    try:
        return p.chromium.launch_persistent_context(profile, channel=channel or None, **opts)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if "ProcessSingleton" in msg or "already in use" in msg or "SingletonLock" in msg:
            raise SystemExit("The JobRollo browser profile is already open (another `jobrollo "
                             "apply`?). Close that browser window first.") from e
        console.print(f"[yellow]Couldn't start Google Chrome ({msg.splitlines()[0][:120]}); "
                      "using Playwright's Chromium instead.[/]")
        return p.chromium.launch_persistent_context(profile, **opts)


def keep_open_until_closed(context, interval: float = 2.0) -> None:
    """Never close the browser while tabs are still open: wait until she closes the window."""
    def open_pages():
        try:
            return [pg for pg in context.pages if not pg.is_closed() and pg.url not in BLANK]
        except Exception:  # noqa: BLE001 — browser already gone
            return []
    left = open_pages()
    if not left:
        return
    console.print(f"\n[bold cyan]The browser stays open ({len(left)} tab(s)).[/] Finish what you "
                  "like, then close the browser window — JobRollo ends when it's closed "
                  "(or press Ctrl+C here).")
    try:
        while open_pages():
            time.sleep(interval)
    except KeyboardInterrupt:
        pass


def _fill_one(job, n, context, agent, profile, answers, cfg, upload_name, gh_slugs,
              tracker, auto_submit: str = "off") -> Tab | None:
    resume = upload_copy(job.get("resume_path") or profile.get("resume_path", ""),
                         upload_name, job.get("track", "default"))
    agent.resume_path = resume
    page = context.new_page()
    if job.get("apply_mode") == "manual":
        try:
            page.goto(job["url"], wait_until="domcontentloaded", timeout=45000)
        except Exception as e:  # noqa: BLE001
            console.print(f"[red]Couldn't open the page ({e}). URL: {job['url']}")
        console.print(f"[yellow]Not a Greenhouse/Lever/Ashby form — apply by hand in tab {n}[/] "
                      f"with:\n  {resume}")
        tracker.record(job, status="manual_opened", resume=resume)
        return Tab(job, page, manual=True, n=n)

    country = job.get("country", "")
    job_profile = {**profile, "applying_to": {
        "company": job.get("company", ""), "title": job.get("title", ""),
        "country": country, "location": job.get("location", ""),
        "description": job.get("description", "")[:3000]}}
    job_answers = {**answers,
                   **(cfg.get("answers_by_country") or {}).get(country, {}),
                   "_learned": learned.for_country(learned.load(), country),
                   "_mine": my_answers.for_country(answers.get("_mine_all") or [], country)}
    salary = salary_for(cfg.get("salary_by_location") or [], country, job.get("location", ""))
    if salary:
        job_answers["salary_expectation"] = salary
    try:
        page.goto(form_url(job, gh_slugs), wait_until="domcontentloaded", timeout=45000)
        _dismiss_cookies(page)
        # Wait for the (often client-side-rendered) form before the agent looks.
        try:
            page.wait_for_selector("input, textarea, select", timeout=15000)
            page.wait_for_timeout(800)
        except Exception:
            pass
        console.print("[dim]Filling the form (one line per field; answers the AI drafts "
                      "take ~10-60s each)…[/]")
        result = agent.run(page, job_profile, job_answers)
    except Exception as e:  # noqa: BLE001
        if _looks_submitted(page):
            console.print("[green]Looks like you already submitted this one — recorded.[/]")
            tracker.record(job, status="submitted_by_user", note="submitted mid-fill")
            page.close()
            return None
        console.print(f"[red]Error: {e}[/] — finish it by hand in tab {n} if you like.")
        tracker.record(job, status="error", note=str(e))
        return Tab(job, page, n=n)

    _report(result)
    if auto_submit in ("on", "dry_run"):
        from . import submit
        why_not = submit.ready(page, result)
        if why_not:
            console.print("[dim]Not auto-submitted: " + "; ".join(why_not) + "[/]")
        elif auto_submit == "dry_run":
            console.print(f"[bold magenta]Would auto-submit tab {n}[/] (dry run) — everything "
                          "came from your answers. Submit it yourself to check.")
            tracker.record(job, status="filled_parked", note="auto-submit dry run: ready")
        else:
            if submit.click_submit(page, _looks_submitted):
                console.print(f"[bold green]✔ Auto-submitted[/] {job.get('company', '')} — "
                              f"{job.get('title', '')} (every answer came from your files).")
                tracker.record(job, status="submitted_auto", steps=result.steps,
                               filled=result.filled)
                page.close()
                return None
            console.print(f"[yellow]Tried to submit tab {n}, but no thank-you page appeared "
                          "(a hidden question or an error?) — please check that tab.[/]")
    tracker.record(job, status="filled_parked", steps=result.steps, filled=result.filled,
                   flagged=[f.label for f in result.flagged], resume=result.resume_attached,
                   stopped=result.stopped_reason)
    left = len(result.flagged)
    console.print(f"[bold cyan]✅ Tab {n} ready[/] — "
                  + (f"{left} question(s) left for you. " if left else "nothing left for you. ")
                  + "Review and submit it whenever you like; JobRollo moves on to the next job.")
    return Tab(job, page, watch=[f.label for f in result.flagged], n=n)


class TabBoard:
    """Watches the open application tabs and records what the person did in each."""

    def __init__(self, tracker, interval: float = 2.0):
        self.tracker, self.interval, self.tabs = tracker, interval, []

    def add(self, tab: Tab) -> None:
        self.tabs.append(tab)

    def poll(self) -> None:
        """One pass over the tabs: capture typed answers, record submitted / closed ones."""
        for tab in list(self.tabs):
            job, page = tab.job, tab.page
            name = f"tab {tab.n} ({job.get('company', '')})"
            if page.is_closed():
                status = "manual_closed" if tab.manual else "closed_by_user"
                self.tracker.record(job, status=status)
                console.print(f"[dim]{name} closed — recorded as {status.replace('_', ' ')}.[/]")
                self.tabs.remove(tab)
                continue
            if _looks_submitted(page):
                self.tracker.record(job, status="submitted_by_user")
                msg = f"[green]✔ {name} submitted — recorded.[/]"
                if tab.snapshot:
                    saved = learned.save(tab.snapshot, job.get("country", ""),
                                         job.get("company", ""))
                    if saved:
                        msg += f" Saved {len(saved)} of your answers for next time."
                console.print(msg)
                try:
                    page.close()
                except Exception:  # noqa: BLE001
                    pass
                self.tabs.remove(tab)
                continue
            if tab.watch:
                tab.snapshot.update(_capture(page, tab.watch))

    def wait(self, until_below: int | None = None, seconds: float | None = None) -> None:
        """Keep polling: until fewer than `until_below` tabs are open, for `seconds`, or (with
        neither) until every tab is done. Typing `q` + Enter stops waiting early."""
        import select
        import sys

        deadline = time.monotonic() + seconds if seconds is not None else None
        interactive = sys.stdin.isatty() and hasattr(select, "select")
        if seconds is None and self.tabs:
            console.print("[dim]Waiting for you… (press Enter for status, q + Enter to stop "
                          "waiting)[/]")
        while self.tabs:
            self.poll()
            if until_below is not None and len(self.tabs) < until_below:
                return
            if deadline is not None and time.monotonic() >= deadline:
                return
            if not self.tabs:
                return
            if interactive:
                ready, _, _ = select.select([sys.stdin], [], [], self.interval)
                if ready:
                    typed = sys.stdin.readline().strip().lower()
                    if typed == "q":
                        self._stop_waiting()
                        return
                    self.status()
            else:
                time.sleep(self.interval)

    def status(self) -> None:
        for tab in self.tabs:
            what = "apply by hand" if tab.manual else f"{len(tab.watch)} question(s) for you"
            console.print(f"  tab {tab.n}: {tab.job.get('company', '')} — "
                          f"{tab.job.get('title', '')} ({what})")

    def _stop_waiting(self) -> None:
        console.print(f"[yellow]Stopped tracking {len(self.tabs)} tab(s); they stay open in the "
                      "browser (not recorded as submitted).[/]")
        self.tabs.clear()


def _capture(page, watch_labels: list[str]) -> dict[str, str]:
    """The answers currently typed into the watched (flagged) fields."""
    from .agent.perception import perceive

    wanted = {learned.norm(label): label for label in watch_labels if label.strip()}
    out: dict[str, str] = {}
    try:
        for f in perceive(page).fields:
            key = learned.norm(f.label)
            if key in wanted and f.value.strip():
                out[wanted[key]] = f.value.strip()
    except Exception:  # noqa: BLE001 — page navigating or closed; keep what we had
        pass
    return out


def available_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return None


def warm_up(llm) -> None:
    """Load the model BEFORE the browser opens, so the first form doesn't sit for minutes."""
    if getattr(llm, "provider", "") != "ollama":
        return
    gb = available_gb()
    if gb is not None and gb < 6.5:
        console.print(f"[yellow]Only {gb:.1f} GB of memory free — {llm.model} needs about 5.5 GB. "
                      "Close Chrome tabs/apps, or set llm.model: qwen2.5:3b in secret.yaml.[/]")
    console.print(f"[dim]Loading the local AI model ({llm.model})…[/]")
    t0 = time.monotonic()
    try:
        llm.generate("Reply with OK.", system="Reply with OK.")
        console.print(f"[dim]Model ready in {time.monotonic() - t0:.0f}s.[/]")
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]The local AI didn't answer ({type(e).__name__}). Typed answers will "
                      "be left for you. Check `jobrollo check`.[/]")


def form_url(job: dict, gh_slugs: dict[str, str] | None = None) -> str:
    """The page that holds the application form, which is often not the job's link:
      * Lever and Ashby job links open the description; the form is at /apply, /application.
      * Greenhouse boards embedded on a company's own site (…/careers?gh_jid=123) put the form
        in an iframe; Greenhouse's embed page shows the same form on its own.
    """
    url = job.get("url", "")
    ats = job.get("ats", "")
    base = url.split("?")[0].split("#")[0].rstrip("/")
    if ats == "lever" and re.match(r"https?://jobs(\.eu)?\.lever\.co/", url):
        return base if base.endswith("/apply") else base + "/apply"
    if ats == "ashby" and "jobs.ashbyhq.com/" in url:
        return base if base.endswith("/application") else base + "/application"
    if ats == "greenhouse" and "greenhouse.io" not in urlparse(url).netloc:
        jid = (parse_qs(urlparse(url).query).get("gh_jid") or [""])[0]
        slug = job.get("board_slug") or (gh_slugs or {}).get(job.get("company", "").lower())
        if jid and slug:
            return f"https://boards.greenhouse.io/embed/job_app?for={slug}&token={jid}"
    return url


def _greenhouse_slugs(cfg: dict) -> dict[str, str]:
    """Company display name → Greenhouse slug, from companies.txt (for older batch files)."""
    from .discovery import load_companies
    try:
        comps = load_companies(cfg.get("search", {}).get("companies", "companies.txt"))
    except OSError:
        return {}
    return {c.display.lower(): c.slug for c in comps if c.ats == "greenhouse"}


def upload_copy(path: str, name: str | None, track: str) -> str:
    """Copy the résumé to `.jobrollo_upload/<track>/<name>` so the employer sees a neutral
    filename (no "FDE" or "Clinical" in it). Returns the path to upload."""
    if not name or not path or not os.path.exists(path):
        return path
    dest_dir = os.path.join(".jobrollo_upload", track)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, name)
    shutil.copyfile(path, dest)
    return os.path.abspath(dest)


SUBMITTED_TEXT = re.compile(
    r"thank(s| you) for (applying|your application|your interest)|application (has been |was )?"
    r"(submitted|received)|we('ve| have) received your application|successfully submitted",
    re.IGNORECASE)


def _looks_submitted(page) -> bool:
    """True when the page is an ATS 'thank you' page (the person submitted while we worked)."""
    try:
        if not SUBMITTED_TEXT.search(page.inner_text("body", timeout=3000)):
            return False
        # "Thank you for your interest in …" also appears ABOVE many forms: a page that still
        # has the résumé upload is the form, not the thank-you page.
        return not page.query_selector("input[type=file]")
    except Exception:  # noqa: BLE001
        return False


def _dismiss_cookies(page):
    import re
    for name in ("Deny", "Decline", "Reject", "Accept all", "Accept"):
        try:
            btn = page.get_by_role("button", name=re.compile(name, re.I))
            if btn.count():
                btn.first.click(timeout=1200)
                return
        except Exception:
            continue


def _report(result) -> None:
    body = [
        f"[green]Résumé attached:[/] {result.resume_attached}",
        f"[green]Filled ({len(result.filled)}) in {result.steps} agent steps:[/] "
        + ", ".join(result.filled[:20]),
    ]
    if result.skipped:
        body.append(f"[dim]Skipped optional ({len(result.skipped)}): "
                    + ", ".join(s[:40] for s in result.skipped[:8]) + "[/]")
    if result.flagged:
        body.append("\n[bold yellow]Left for you (couldn't answer honestly):[/]")
        body += [f"  • {f.label} — {f.reason}" for f in result.flagged]
    else:
        body.append("[dim]Nothing flagged — still review before submitting.[/]")
    body.append(f"[dim]Stopped: {result.stopped_reason}[/]")
    console.print(Panel("\n".join(body), title="agent result", expand=False))
