"""JobRollo CLI.

    jobrollo check                      # verify Ollama + config
    jobrollo discover --keywords ...    # build queue.json from public ATS boards
    jobrollo apply --queue queue.json   # fill each job, stop at submit (human-gated)
    jobrollo batch                      # discover → screen → score → the best 20, per résumé
    jobrollo verify-companies           # check every companies.txt board answers
    jobrollo sponsors status|refresh|import-us|check   # visa-sponsor registers (UK, NL, US)
    jobrollo f500                       # Fortune 500 roles → Excel of links to apply by hand
    jobrollo browser                    # open JobRollo's Chrome profile to sign in once
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone

import typer
from rich.console import Console
from rich.table import Table

from .answers import load_json
from .batch import batch_settings, build_batch, next_batch_path, render_markdown
from .batch.pipeline import enrich
from .discovery.aggregators import search_all
from .batch.scoring import read_resume_text
from .config import load_config
from .discovery import discover, load_companies
from .discovery.ats_search import FETCHERS, LAST_ERROR, board_urls, learn_companies
from .llm import load_llm
from .runner import run
from . import sponsors as sponsor_data
from .tracker import Tracker

app = typer.Typer(add_completion=False, help="The honest, local-first job-application copilot.")
console = Console()


@app.command()
def check(config: str = "secret.yaml"):
    """Verify the local LLM is reachable and config loads."""
    cfg = load_config(config)
    llm = load_llm(cfg)
    console.print(f"LLM: [cyan]{llm.provider}[/] · model [cyan]{llm.model}[/] @ {llm.base_url}")
    try:
        out = llm.generate("Reply with the single word: ok", system="You are a health check.")
        console.print(f"[green]LLM reachable.[/] Response: {out[:40]}")
    except Exception as e:
        console.print(f"[red]LLM not reachable:[/] {e}\nIs `ollama serve` running and the model pulled?")


def _resolve_search(cfg: dict, keywords: str | None, location: str | None):
    """Everything is configurable. Precedence: CLI flag > config.search > profile.job_targets."""
    search = cfg.get("search", {})
    titles = keywords or search.get("titles")
    if not titles:  # fall back to the profile's job targets, if present
        jt = cfg.get("profile", {}).get("job_targets", {})
        titles = (jt.get("titles") or []) + (jt.get("keywords") or [])
    locations = location or search.get("locations")
    remote_ok = bool(search.get("remote_ok", True))
    companies = search.get("companies", "companies.txt")
    return titles, locations, remote_ok, companies


@app.command()
def discover_jobs(
    keywords: str = typer.Option(None, "--keywords",
                                 help="Titles as OR-list or 'A OR B'. Omit to use config/profile."),
    location: str = typer.Option(None, "--location", help="OR-list of locations. Omit to use config."),
    companies: str = typer.Option(None, help="File of 'ats slug' lines. Omit to use config."),
    out: str = typer.Option("queue.json", help="Where to write the queue"),
    config: str = "secret.yaml",
):
    """Search public ATS boards for matching roles and write a reviewable queue.

    With no flags at all, this reads titles/locations/companies entirely from your
    secret.yaml (the `search:` section). Flags are optional overrides.
    """
    cfg = load_config(config)
    titles, locations, remote_ok, comp_file = _resolve_search(cfg, keywords, location)
    companies = companies or comp_file
    if not titles:
        console.print("[red]No search titles found. Set search.titles in secret.yaml.")
        raise typer.Exit(1)
    comps = load_companies(companies)
    jobs = discover(comps, titles, locations=locations, remote_ok=remote_ok,
                    max_per_source=cfg.get("discovery", {}).get("max_per_source", 50))
    json.dump([j.as_dict() for j in jobs], open(out, "w"), indent=2)

    table = Table(title=f"{len(jobs)} matching roles → {out}")
    for c in ("Company", "Title", "ATS", "Location"):
        table.add_column(c)
    for j in jobs:
        table.add_row(j.company, j.title, j.ats, j.location)
    console.print(table)
    console.print("[dim]Review/cull queue.json, then: jobrollo apply[/]")


# expose as `jobrollo discover`
app.command(name="discover")(discover_jobs)


@app.command()
def apply(
    queue: str = typer.Option("queue.json", help="Queue file from `discover`"),
    one_at_a_time: bool = typer.Option(False, "--one-at-a-time",
                                       help="Wait for you after each form before the next"),
    auto_submit: bool = typer.Option(None, "--auto-submit/--no-auto-submit",
                                     help="Submit forms where EVERY answer came from your files "
                                          "(nothing for you, no AI-drafted text, no captcha). "
                                          "Default: runner.auto_submit in secret.yaml"),
    submit_dry_run: bool = typer.Option(False, "--submit-dry-run",
                                        help="Show which forms --auto-submit would submit, "
                                             "without submitting"),
    config: str = "secret.yaml",
):
    """Fill each job in its own tab and stop before submit (unless you pass --auto-submit).

    Forms are filled one after another without waiting for you; finish and submit the open
    tabs in any order (runner.max_open_tabs caps how many wait at once)."""
    cfg = load_config(config)
    profile = cfg.get("profile", {})
    answers = cfg.get("answers", {})

    llm = load_llm(cfg)
    jobs = load_json(queue)
    missing = {j.get("resume_path") or profile.get("resume_path", "") for j in jobs}
    missing = {r for r in missing if not r or not os.path.exists(r)}
    if missing:
        console.print(f"[red]Résumé not found: {', '.join(sorted(missing)) or '(none set)'}[/]\n"
                      "Set profile.resume_path (or each track's `resume`) in secret.yaml.")
        raise typer.Exit(1)
    if auto_submit is None:
        auto_submit = bool((cfg.get("runner") or {}).get("auto_submit", False))
    mode = "dry_run" if submit_dry_run else "on" if auto_submit else "off"
    if mode == "on":
        console.print("[bold yellow]Auto-submit is ON:[/] a form is submitted only when nothing "
                      "is left for you, no answer was drafted by the AI, the résumé is attached "
                      "and there's no captcha. Every other form waits for you.\n")
    elif mode == "dry_run":
        console.print("[bold magenta]Auto-submit dry run:[/] JobRollo says which forms it WOULD "
                      "submit, and submits none.\n")
    else:
        console.print(
            "[bold]JobRollo is human-gated.[/] It fills each form in its own tab and stops "
            "before submit.\nYou review and submit every application yourself, in any order.\n")
    run(jobs, profile, answers, llm, cfg, one_at_a_time=one_at_a_time, auto_submit=mode)


def apply_preset(cfg: dict, p: dict) -> None:
    """Merge a preset: `batch` overrides batch settings; `jsearch_queries` / `adzuna_queries`
    replace those services' queries (an empty mapping turns the service off for the run)."""
    cfg.setdefault("batch", {}).update(p.get("batch") or {})
    agg = cfg.setdefault("aggregators", {})
    for svc in ("jsearch", "adzuna"):
        if f"{svc}_queries" in p and svc in agg:
            agg[svc] = {**agg[svc], "queries": p[f"{svc}_queries"] or {}}


def _score_progress(i: int, n: int) -> None:
    if i < 0:
        console.print("[bold red]AI fit scoring failed for the first 3 roles — using keyword scores "
                      "only.[/] Is Ollama running? Check with `jobrollo check`.")
    elif i % 5 == 0 or i == n:
        console.print(f"  [dim]AI-scored {i}/{n} roles[/]")


@app.command()
def batch(
    size: int = typer.Option(None, help="Roles per batch (default: batch.size, 20)"),
    no_llm: bool = typer.Option(False, "--no-llm", help="Keyword scoring only (fast)"),
    no_market: bool = typer.Option(False, "--no-market",
                                   help="Skip JSearch/Adzuna; only companies.txt boards"),
    companies: str = typer.Option(None, help="File of companies. Omit to use config."),
    preset: str = typer.Option(None, "--preset",
                               help="A batch_presets entry in secret.yaml, e.g. us, intl, nonprofit"),
    config: str = "secret.yaml",
):
    """Find roles for every résumé track, screen them, score fit, and write the best N.

    Writes batches/batch_NNN.json (feed it to `jobrollo apply --queue`) and a readable
    batch_NNN.md. Roles in a batch are marked in tracker.json so later batches skip them.
    """
    cfg = load_config(config)
    if preset:
        presets = cfg.get("batch_presets") or {}
        if preset not in presets:
            console.print(f"[red]No preset '{preset}'. Available: {', '.join(presets) or 'none'}")
            raise typer.Exit(1)
        apply_preset(cfg, presets[preset])
        console.print(f"Preset [bold]{preset}[/]: countries {cfg['batch'].get('countries')}"
                      + (", nonprofits only" if cfg["batch"].get("nonprofit_only") else ""))
    if size:
        cfg.setdefault("batch", {})["size"] = size
    b = batch_settings(cfg)
    tracks = cfg.get("tracks") or []
    if not tracks:
        console.print("[red]No `tracks:` in secret.yaml — see secret.example.yaml.")
        raise typer.Exit(1)
    titles = [t for tr in tracks for key in ("titles", "titles_if_health", "conditional_titles")
              for t in tr.get(key, [])]
    comp_path = companies or cfg.get("search", {}).get("companies", "companies.txt")
    comps = load_companies(comp_path)

    console.print(f"Searching {len(comps)} boards for {len(titles)} title terms…")
    found = discover(comps, titles, max_per_source=cfg.get("discovery", {})
                     .get("max_per_source", 200),
                     on_company=lambda c, n: console.print(f"  [dim]{c.ats:10} {c.display}: {n}[/]"))
    jobs = [j.as_dict() for j in found]
    agg = cfg.get("aggregators") or {}
    if not no_market and agg:
        console.print("Searching the whole market (JSearch / Adzuna)…")
        market = search_all(agg, b["countries"], log=lambda m: console.print(f"[dim]{m}[/]"))
        market_jobs = enrich([j.as_dict() for j in market], comps, cfg)
        jobs += market_jobs
        console.print(f"  {len(market)} roles from job-search services")
        if agg.get("learn_companies", True):
            learned = learn_companies(comp_path, market_jobs, comps)
            if learned:
                console.print(f"  Added {len(learned)} new company boards to {comp_path} "
                              "(searched directly from the next batch)")
    tracker = Tracker(cfg.get("tracker_path", "tracker.json"))
    regs = sponsor_data.ensure_fresh(b["countries"], b["sponsor_data_dir"],
                                     b["sponsor_max_age_days"],
                                     log=lambda m: console.print(f"[dim]{m}[/]"))
    capx = sponsor_data.load_cap_exempt(cfg.get("cap_exempt_file", sponsor_data.CAP_EXEMPT_FILE))
    if capx:
        regs["CAP_EXEMPT"] = capx
    if "US" in b["countries"] and "US" not in regs and b["us_sponsors_only"]:
        console.print("[yellow]No US H-1B data: US roles are NOT filtered to H-1B sponsors / "
                      "cap-exempt employers this run. Run `jobrollo sponsors import-us FILE`.[/]")
    if "NL" in b["countries"] and "NL" not in regs and b["nl_require_sponsor"]:
        console.print("[yellow]No IND sponsor register: NL roles are NOT filtered by sponsor "
                      "this run. Try `jobrollo sponsors refresh`.[/]")

    llm, texts = None, {}
    if not no_llm and b["llm_scoring"]:
        llm = load_llm(cfg)
        console.print(f"AI fit scoring with {llm.model} (up to {b['llm_candidates']} roles, "
                      "~30-60s each on a laptop CPU)…")
        texts = {t["name"]: read_resume_text(t.get("resume", "")) for t in tracks}
    picked, cands, rejected = build_batch(
        jobs, cfg, tracker.seen(), llm, texts,
        on_progress=_score_progress, sponsors=regs)

    path = next_batch_path(b.get("out_dir", "batches"), preset or "")
    name = os.path.splitext(os.path.basename(path))[0]
    json.dump(picked, open(path, "w"), indent=2)
    md = path[:-5] + ".md"
    open(md, "w").write(render_markdown(picked, name, rejected, len(jobs), len(cands)))
    for j in picked:
        tracker.record(j, status="batched", batch=name, fit=j["fit"], track=j["track"],
                       at=datetime.now(timezone.utc).isoformat())

    table = Table(title=f"{name}: {len(picked)} of {len(cands)} screened roles ({len(jobs)} found)")
    for col in ("Fit", "Company", "Title", "Where", "Age", "Résumé", "Apply", "Sponsor"):
        table.add_column(col)
    for j in picked:
        table.add_row(str(j["fit"]), j["company"] + (" ♥" if j["nonprofit"] else "")
                      + (" 🚀" if j.get("company_size") == "startup" else "")
                      + (f" [contract: {j['contract']}]" if j.get("contract") else ""),
                      j["title"] + (f" [dim]({j['years']})[/]" if j.get("years") else ""),
                      j["country"], f"{j['age_hours']:.0f}h", j["track"], j["apply_mode"],
                      j.get("sponsor") or "")
    console.print(table)
    if rejected:
        console.print("[dim]Screened out: " + "; ".join(f"{n} {r}" for r, n in
                                                        rejected.most_common()) + "[/]")
    console.print(f"Review [bold]{md}[/] (delete rows from {path} you don't want), then:\n"
                  f"  jobrollo apply --queue {path}")


@app.command(name="verify-companies")
def verify_companies(
    companies: str = typer.Option(None),
    prune: bool = typer.Option(False, "--prune",
                               help="Comment out boards that don't exist (HTTP 404)"),
    config: str = "secret.yaml",
):
    """Check that every board in companies.txt answers, and how many roles it lists."""
    cfg = load_config(config)
    path = companies or cfg.get("search", {}).get("companies", "companies.txt")
    comps = load_companies(path)
    bad, dead = 0, set()
    for c in comps:
        fetch = FETCHERS.get(c.ats)
        # An empty-string term matches every title, so this counts all open roles.
        n = len(fetch(c, [""])) if fetch else -1
        if n <= 0:
            bad += 1
        errors = [LAST_ERROR[u] for u in board_urls(c) if u in LAST_ERROR]
        if n < 0:
            status = "[red]unknown ATS"
        elif n > 0:
            status = f"[green]{n} roles"
        elif errors:
            status = f"[red]{errors[-1]}"
            if all("404" in e for e in errors):
                dead.add((c.ats, c.slug))
        else:
            status = "[yellow]board exists, 0 open roles"
        console.print(f"{c.ats:10} {c.slug:45} {status}[/]")
    console.print(f"\n{len(comps) - bad}/{len(comps)} boards OK.")
    if prune and dead:
        lines = open(path).read().splitlines()
        out = []
        for line in lines:
            parts = line.split()
            if len(parts) >= 2 and (parts[0].lower(), parts[1]) in dead:
                line = f"# [not found] {line}"
            out.append(line)
        open(path, "w").write("\n".join(out) + "\n")
        console.print(f"Commented out {len(dead)} boards that don't exist.")
    elif dead:
        console.print(f"{len(dead)} boards don't exist (404). Run with --prune to comment them out.")


if __name__ == "__main__":
    app()


sponsors_app = typer.Typer(help="Visa-sponsor registers: UK and NL download, US H-1B import.")
app.add_typer(sponsors_app, name="sponsors")


def _sponsor_dir(config: str) -> str:
    try:
        return batch_settings(load_config(config))["sponsor_data_dir"]
    except FileNotFoundError:
        return sponsor_data.DATA_DIR


@sponsors_app.command("status")
def sponsors_status(config: str = "secret.yaml"):
    """How many employers each register holds and how old it is."""
    regs = sponsor_data.load_registers(_sponsor_dir(config))
    for cc in ("US", "UK", "NL"):
        r = regs.get(cc)
        if not r:
            console.print(f"{cc}: [yellow]not loaded[/]")
            continue
        age = r.age_days()
        console.print(f"{cc}: {len(r):,} employers · {age:.0f} days old · {r.source}")
    if "US" not in regs:
        console.print(f"US data: export from {sponsor_data.US_HUB}, then "
                      "`jobrollo sponsors import-us FILE`")


@sponsors_app.command("refresh")
def sponsors_refresh(config: str = "secret.yaml"):
    """Download the UK and NL registers now."""
    got = sponsor_data.refresh(["UK", "NL"], _sponsor_dir(config), log=console.print)
    if len(got) < 2:
        raise typer.Exit(1)


@sponsors_app.command("import-us")
def sponsors_import_us(files: list[str] = typer.Argument(..., help="H-1B Employer Data Hub export(s)"),
                       config: str = "secret.yaml"):
    """Import USCIS H-1B Employer Data Hub exports (one or more fiscal years)."""
    reg = sponsor_data.import_us(files, _sponsor_dir(config))
    years = sorted({y for e in reg.employers.values() for y in e["years"]})
    console.print(f"US H-1B register: {len(reg):,} employers, fiscal years {', '.join(years)}")


@sponsors_app.command("check")
def sponsors_check(company: str, config: str = "secret.yaml"):
    """Look one employer up in every register, e.g. `jobrollo sponsors check "Hippocratic AI"`."""
    regs = sponsor_data.load_registers(_sponsor_dir(config))
    for cc in ("US", "UK", "NL"):
        r = regs.get(cc)
        hit = r.lookup(company) if r else None
        if not r:
            console.print(f"{cc}: register not loaded")
        elif not hit:
            console.print(f"{cc}: not found")
        else:
            info, exact = hit
            extra = (f", {info.get('approvals', 0)} new + transfer H-1B approvals in FY{info.get('latest_year')}"
                     if cc == "US" else "")
            console.print(f"{cc}: {info['name']}{extra}" + ("" if exact else " (approximate match)"))


@app.command(name="find-boards")
def find_boards_cmd(
    min_approvals: int = typer.Option(10, help="Only employers with at least this many H-1B approvals"),
    sectors: str = typer.Option("54,51,62,61,52",
                                help="USCIS industry sectors (54 tech/consulting, 51 software/"
                                     "info, 62 health, 61 education, 52 finance); '' = all"),
    limit: int = typer.Option(None, help="Look up only the top N sponsors"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be added"),
    from_cap_exempt: bool = typer.Option(False, "--from-cap-exempt",
                                         help="Look up the employers in cap_exempt.yaml instead"),
    companies: str = typer.Option(None),
    config: str = "secret.yaml",
):
    """Add Greenhouse/Lever/Ashby boards of H-1B-sponsoring (or your cap-exempt) employers
    to companies.txt."""
    from .discovery.find_boards import find

    cfg = load_config(config)
    regs = sponsor_data.load_registers(batch_settings(cfg)["sponsor_data_dir"])
    if "US" not in regs:
        console.print("[red]No US H-1B data. Run `jobrollo sponsors import-us FILE` first.[/]")
        raise typer.Exit(1)
    path = companies or cfg.get("search", {}).get("companies", "companies.txt")
    employers = None
    if from_cap_exempt:
        import yaml
        capx_path = cfg.get("cap_exempt_file", sponsor_data.CAP_EXEMPT_FILE)
        rows = yaml.safe_load(open(capx_path)) or [] if os.path.exists(capx_path) else []
        health = re.compile(r"health|hospital|medic|clinic|cancer|children", re.I)
        employers = [{"name": r["name"], "aliases": r.get("aliases") or [],
                      "tags": ["nonprofit"] + (["health"] if health.search(r["name"]) else [])}
                     for r in rows if isinstance(r, dict) and r.get("name")]
        console.print(f"{len(employers)} employers from {capx_path}")
    lines = find(regs["US"], path, min_approvals=min_approvals,
                 sectors=[s.strip() for s in sectors.split(",") if s.strip()],
                 limit=limit, dry_run=dry_run, log=console.print, employers=employers)
    for line in lines[:40]:
        console.print(f"  {line}", highlight=False)
    if len(lines) > 40:
        console.print(f"  … and {len(lines) - 40} more")
    console.print(f"{len(lines)} new boards " + ("found (dry run, nothing written)." if dry_run
                                                else f"added to {path}."))


F500_ADZUNA = ["AI Engineer", "Applied AI", "LLM", "GenAI", "Generative AI",
               "Machine Learning Engineer", "ML Engineer", "NLP Engineer", "Forward Deployed",
               "AI Solutions", "AI Architect", "AI Consultant", "Clinical AI", "Healthcare AI",
               "AI Agent", "Evals", "Evaluation Engineer", "Information Extraction",
               "Document AI", "Clinical NLP", "Clinical Data Engineer", "Health Data Engineer",
               "GenAI Solutions", "AI Deployment", "AI Implementation", "Customer Engineer AI"]


@app.command(name="f500")
def f500_cmd(
    days: int = typer.Option(14, help="Only roles posted in the last N days"),
    pages: int = typer.Option(4, help="Adzuna result pages per search (50 roles each)"),
    jsearch: bool = typer.Option(True, "--jsearch/--no-jsearch",
                                 help="Also use JSearch (~8 of your monthly requests)"),
    max_per_company: int = typer.Option(5, help="At most this many roles per company"),
    include_defense: bool = typer.Option(False, "--include-defense",
                                         help="Keep defense contractors (Lockheed, Northrop…): "
                                              "their roles usually need US citizenship"),
    include_senior: bool = typer.Option(False, "--include-senior",
                                        help="Keep Senior titles too (normally skipped at "
                                             "large companies)"),
    refresh_list: bool = typer.Option(False, "--refresh-list",
                                      help="Re-download the Fortune 500 company list"),
    out: str = typer.Option(None, help="Excel file to write (default batches/f500_DATE.xlsx)"),
    config: str = "secret.yaml",
):
    """Fortune 500 roles that fit your résumé tracks, as an Excel file of links to apply to by
    hand (their Workday / iCIMS / own career sites can't be auto-filled). US only."""
    from . import f500
    from .batch.pipeline import score, screen

    cfg = load_config(config)
    if refresh_list or not os.path.exists(f500.LIST_PATH):
        console.print("Downloading the Fortune 500 list…")
        console.print(f"  {f500.refresh()} companies saved to {f500.LIST_PATH}")
    reg = f500.load()
    console.print(f"Fortune {len({e['name'] for e in reg.employers.values()})} "
                  f"(list year {reg.fetched_at})")

    agg = dict(cfg.get("aggregators") or {})
    fcfg = cfg.get("f500") or {}
    adz = {**(agg.get("adzuna") or {}), "enabled": True, "pages": pages, "max_days_old": days,
           "max_requests_per_batch": fcfg.get("max_adzuna_requests", 100),
           "queries": {"US": fcfg.get("adzuna_queries", F500_ADZUNA)}}
    js = {**(agg.get("jsearch") or {}), "enabled": jsearch and bool(agg.get("jsearch")),
          "date_posted": "week" if days <= 7 else "month",
          "queries": {"US": fcfg.get("jsearch_queries")
                      or ((agg.get("jsearch") or {}).get("queries") or {}).get("US", [])}}
    agg.update(adzuna=adz, jsearch=js)
    # Staffing agencies post on behalf of big companies; never list them as the company.
    agg["exclude_employers"] = agg.get("exclude_employers") or []
    console.print(f"Searching the job services (US, last {days} days)…")
    market = search_all(agg, ["US"], log=lambda m: console.print(f"[dim]{m}[/]"))
    jobs = enrich([j.as_dict() for j in market], [], cfg)
    dropped: dict = {}
    big = f500.keep_f500(jobs, reg, skip_defense=not include_defense, dropped=dropped)
    console.print(f"  {len(market)} roles found; {len(big)} at Fortune 500 companies")
    if include_senior:
        for j in big:
            j["tags"] = [t for t in j["tags"] if t != "size=large"] + ["size=mid"]

    cfg.setdefault("batch", {}).update(countries=["US"], windows_hours=[days * 24],
                                       lenient_titles=True)
    tracker = Tracker(cfg.get("tracker_path", "tracker.json"))
    regs = sponsor_data.ensure_fresh(["US"], batch_settings(cfg)["sponsor_data_dir"],
                                     batch_settings(cfg)["sponsor_max_age_days"],
                                     log=lambda m: console.print(f"[dim]{m}[/]"))
    cands, rejected = screen(big, cfg, tracker.seen(), datetime.now(timezone.utc), sponsors=regs)
    rejected.update(dropped)
    score(cands, cfg)
    cands.sort(key=lambda c: (-c["fit"], c["age_hours"]))
    per: dict[str, int] = {}
    capped = []
    for c in cands:
        key = c["f500"]["name"]
        per[key] = per.get(key, 0) + 1
        if per[key] <= max_per_company:
            capped.append(c)
    if len(capped) < len(cands):
        rejected[f"more than {max_per_company} at one company"] += len(cands) - len(capped)
    cands = capped
    f500.first_seen(cands)
    path = out or os.path.join(batch_settings(cfg).get("out_dir", "batches"),
                               f"f500_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.xlsx")
    f500.write_xlsx(cands, path, dict(rejected.most_common()), len(market))

    table = Table(title=f"{len(cands)} Fortune 500 roles for you")
    for col in ("Fit", "Company", "Rank", "Title", "Yrs", "Posted", "Résumé", "New"):
        table.add_column(col)
    for c in cands[:25]:
        table.add_row(str(c["fit"]), c["company"], str(c["f500"]["rank"]), c["title"],
                      c.get("years", ""), f"{c['age_hours'] / 24:.0f}d", c["track"],
                      "new" if c.get("new") else "")
    console.print(table)
    if len(cands) > 25:
        console.print(f"[dim]…and {len(cands) - 25} more in the file.[/]")
    if rejected:
        console.print("[dim]Screened out: " + "; ".join(f"{n} {r}" for r, n in
                                                        rejected.most_common()) + "[/]")
    console.print(f"\n[bold green]Excel:[/] {os.path.abspath(path)}\n"
                  "Open it, click [bold]Open[/] on a row to go to the job, and set Status as you "
                  "apply. These aren't added to the tracker, so rerunning lists them again "
                  "('New' marks roles first seen today).")


@app.command(name="browser")
def browser_cmd(url: str = typer.Argument("https://accounts.google.com/",
                                          help="Page to open (default: Google sign-in)"),
                config: str = "secret.yaml"):
    """Open JobRollo's own Chrome profile so you can sign in (Gmail, LinkedIn, Workday…) once.
    Sign-ins are remembered for every `jobrollo apply`. Close the window when you're done."""
    from playwright.sync_api import sync_playwright
    from .runner import keep_open_until_closed, open_browser

    cfg = load_config(config)
    with sync_playwright() as p:
        context = open_browser(p, cfg.get("browser") or {})
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(url)
        console.print("Sign in to whatever you like in this window (Gmail, LinkedIn, Workday "
                      "accounts). Close the window when you're done — it's all remembered.")
        keep_open_until_closed(context)
        try:
            context.close()
        except Exception:  # noqa: BLE001
            pass
