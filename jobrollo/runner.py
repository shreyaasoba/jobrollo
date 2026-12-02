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
from urllib.parse import parse_qs, urlparse

from rich.console import Console
from rich.panel import Panel

from . import learned
from .agent import Agent
from .tracker import Tracker

console = Console()


def run(jobs: list[dict], profile: dict, answers: dict, llm, cfg: dict) -> None:
    # Imported lazily so `discover`/`check` work without Playwright installed.
    from playwright.sync_api import sync_playwright

    b = cfg.get("browser", {})
    tracker = Tracker(cfg.get("tracker_path", "tracker.json"))
    if any(j.get("apply_mode") != "manual" for j in jobs):
        warm_up(llm)
    agent = Agent(llm, resume_path=profile.get("resume_path", ""),
                  step_budget=cfg.get("runner", {}).get("step_budget", 60),
                  log=lambda m: console.print(m, highlight=False))
    upload_name = (cfg.get("batch") or {}).get("upload_filename")
    gh_slugs = _greenhouse_slugs(cfg)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=b.get("headless", False),
                                    slow_mo=b.get("slow_mo_ms", 250))
        context = browser.new_context(accept_downloads=True)

        for i, job in enumerate(jobs, 1):
            console.rule(f"[bold]{i}/{len(jobs)}  {job.get('company','')} — {job.get('title','')}")
            resume = upload_copy(job.get("resume_path") or profile.get("resume_path", ""),
                                 upload_name, job.get("track", "default"))
            agent.resume_path = resume
            page = context.new_page()
            if job.get("apply_mode") == "manual":
                try:
                    page.goto(job["url"], wait_until="domcontentloaded", timeout=45000)
                except Exception as e:  # noqa: BLE001
                    console.print(f"[red]Couldn't open the page ({e}). URL: {job['url']}")
                console.print("[yellow]Not a Greenhouse/Lever/Ashby form — JobRollo can't fill "
                              f"this one.[/] Apply by hand with:\n  {resume}")
                tracker.record(job, status="manual_opened", resume=resume)
                console.print("Press [bold]Enter[/] when done (or 's' to skip)…")
                if input("> ").strip().lower() == "s":
                    tracker.record(job, status="skipped_by_user")
                page.close()
                continue
            job_profile = {**profile, "applying_to": {
                "company": job.get("company", ""), "title": job.get("title", ""),
                "country": job.get("country", ""),
                "description": job.get("description", "")[:3000]}}
            job_answers = {**answers,
                           **(cfg.get("answers_by_country") or {}).get(job.get("country"), {}),
                           "_learned": learned.for_country(learned.load(), job.get("country"))}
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
                    console.print("[green]Looks like you already submitted this one — recorded "
                                  "as submitted.[/] (Next time, wait for the result box first.)")
                    tracker.record(job, status="submitted_by_user", note="submitted mid-fill")
                else:
                    console.print(f"[red]Error: {e}")
                    tracker.record(job, status="error", note=str(e))
                    console.print("Finish this one by hand in the browser if you like, then "
                                  "press [bold]Enter[/] to continue…")
                    input("> ")
                page.close()
                continue

            _report(result)
            tracker.record(job, status="filled_parked", steps=result.steps,
                           filled=result.filled,
                           flagged=[f.label for f in result.flagged],
                           resume=result.resume_attached,
                           stopped=result.stopped_reason)

            console.print(
                "\n[bold cyan]✅ READY — review the form in the browser, then submit it yourself.[/]\n"
                "Press [bold]Enter[/] when done (or 's' to skip)…\a"
            )
            typed, snapshot = _wait_for_enter(page, [f.label for f in result.flagged])
            if typed.lower() == "s":
                tracker.record(job, status="skipped_by_user")
            else:
                tracker.record(job, status="submitted_by_user")
                saved = learned.save(snapshot, job.get("country", ""), job.get("company", ""))
                if saved:
                    console.print(f"[green]Saved {len(saved)} of your answers for next time:[/] "
                                  + "; ".join(saved) + f"  [dim]({learned.PATH})[/]")
            page.close()

            if i < len(jobs):
                time.sleep(b.get("throttle_between_jobs_s", 30))

        browser.close()
    console.print(f"\n[green]Done. Tracker: {tracker.path}[/]")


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


def _wait_for_enter(page, watch_labels: list[str]) -> tuple[str, dict[str, str]]:
    """Wait for Enter while re-reading the form every couple of seconds, so the answers the
    person types into flagged fields are captured before Submit navigates the page away."""
    import select
    import sys

    from .agent.perception import perceive

    wanted = {learned.norm(label): label for label in watch_labels if label.strip()}
    snapshot: dict[str, str] = {}
    if not wanted or not sys.stdin.isatty() or not hasattr(select, "select"):
        return input("> ").strip(), snapshot
    print("> ", end="", flush=True)
    while True:
        try:
            ready, _, _ = select.select([sys.stdin], [], [], 2.0)
        except (OSError, ValueError):
            return input().strip(), snapshot
        if ready:
            return sys.stdin.readline().strip(), snapshot
        try:
            for f in perceive(page).fields:
                key = learned.norm(f.label)
                if key in wanted and f.value.strip():
                    snapshot[wanted[key]] = f.value.strip()
        except Exception:  # noqa: BLE001 — page navigated (submitted) or closed; keep last snapshot
            pass


SUBMITTED_TEXT = re.compile(
    r"thank(s| you) for (applying|your application|your interest)|application (has been |was )?"
    r"(submitted|received)|we('ve| have) received your application|successfully submitted",
    re.IGNORECASE)


def _looks_submitted(page) -> bool:
    """True when the page is an ATS 'thank you' page (the person submitted while we worked)."""
    try:
        return bool(SUBMITTED_TEXT.search(page.inner_text("body", timeout=3000)))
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
    if result.flagged:
        body.append("\n[bold yellow]Left for you (couldn't answer honestly):[/]")
        body += [f"  • {f.label} — {f.reason}" for f in result.flagged]
    else:
        body.append("[dim]Nothing flagged — still review before submitting.[/]")
    body.append(f"[dim]Stopped: {result.stopped_reason}[/]")
    console.print(Panel("\n".join(body), title="agent result", expand=False))
