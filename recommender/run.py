"""Update profiles from the jobs-feed checkout and Tech Jobs for Good, then write this run's suggestions.

    JOBS_FEED=path/to/jobs-feed python -m recommender.run        (OFFLINE=1 skips the board fetch)
"""
import csv
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import corpus, ctfg, evaluate, feed, rank, tjfg

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TOP = 8          # best-scoring suggestions
EXPLORE = 2      # plus suggestions where the two views disagree most: the labels that teach the weight fastest
EXPLORE_FROM = 30
DIRECTORY_TOP = 5  # Civic Tech Field Guide organizations with no postings, reported in their own list
SNOOZE_AFTER_WEEKS = 2   # suggested in this many earlier weeks with no yes or no...
SNOOZE_WEEKS = 8         # ...sets the employer aside for this many weeks (not counted as a no)


def load_labels(path=ROOT / "labels.csv"):
    """{employer key: {"name", "label": "yes"|"no", "date", "note", "reason"}} from Dev's decisions. reason is "work"
    or "hard_line" on a no; a no without one counts as "work"."""
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {feed.key(r["employer"]): {"name": r["employer"], "label": r["label"].strip().lower(),
                                          "date": r.get("date"), "note": r.get("note"),
                                          "reason": (r.get("reason") or "").strip().lower() or None}
                for r in csv.DictReader(f) if r.get("employer")}


def describe(row, prof, why):
    posts = sorted(prof["postings"].items(), key=lambda kv: kv[1].get("last_seen", ""), reverse=True)
    platform = next((p for p in (feed.platform_from_url(u) for u, _ in posts) if p[0]), (None, None))
    return {**row, "why": why, "postings": len(posts),
            "readable": f"{platform[0]}|{platform[1]}" if platform[0] else None,
            "examples": [{"title": p["title"], "location": p.get("location"), "url": u} for u, p in posts[:3]]}


def workable_from_here(prof):
    """Whether any of the employer's postings is in NYC, Nassau, the DC area, or remote, by the collector's rule."""
    return any(feed.location_is_ok(p.get("location") or "", "remote" in (p.get("location") or "").lower() or None)
               for p in prof["postings"].values())


def week_of(day):
    y, w, _ = date.fromisoformat(day).isocalendar()
    return f"{y}-W{w:02d}"


def snoozed(history, labels, today):
    """Employers suggested in SNOOZE_AFTER_WEEKS earlier weeks without a label, set aside until SNOOZE_WEEKS after
    the last of those weeks. history maps employer key -> sorted ISO weeks it was suggested in."""
    this_week = week_of(today)
    out = set()
    for k, weeks in history.items():
        earlier = [w for w in weeks if w < this_week]
        if k in labels or len(earlier) < SNOOZE_AFTER_WEEKS:
            continue
        y, w = map(int, earlier[-1].split("-W"))
        until = date.fromisocalendar(y, w, 1) + timedelta(weeks=SNOOZE_WEEKS)
        if date.fromisoformat(today) < until:
            out.add(k)
    return out


def remember(history, suggestions, today):
    week = week_of(today)
    for s in suggestions:
        weeks = history.setdefault(s["key"], [])
        if week not in weeks:
            weeks.append(week)
    return history


def pick_directory(rows, profiles):
    """The best-scoring directory organizations (no postings) based where Dev can work, or US-wide."""
    out = []
    for r in rows:
        prof = profiles[r["key"]]
        if not r["directory_only"] or r["excluded"] or not feed.location_is_ok(prof.get("place") or ""):
            continue
        out.append({**r, "why": "Civic Tech Field Guide directory", "website": prof.get("website"),
                    "place": prof.get("place") or "US-wide", "about": (prof.get("about") or "")[:300]})
        if len(out) == DIRECTORY_TOP:
            break
    return out


def pick(rows, profiles):
    """TOP by score, then EXPLORE from the next EXPLORE_FROM where role and mission ranks disagree most.
    Employers whose postings are all somewhere Dev can't work are left out, and so are directory organizations
    with no postings (pick_directory lists those)."""
    ok = [r for r in rows if not r["excluded"] and not r["directory_only"] and workable_from_here(profiles[r["key"]])]
    chosen = [describe(r, profiles[r["key"]], "top score") for r in ok[:TOP]]
    rest = ok[TOP:TOP + EXPLORE_FROM]
    rest = [r for r in rest if r["role"] is not None]  # disagreement needs both views
    if rest:
        both = [r for r in ok if r["role"] is not None]
        by_role = {r["key"]: i for i, r in enumerate(sorted(both, key=lambda r: -r["role"]))}
        by_mission = {r["key"]: i for i, r in enumerate(sorted(both, key=lambda r: -r["mission"]))}
        rest.sort(key=lambda r: -abs(by_role[r["key"]] - by_mission[r["key"]]))
        chosen += [describe(r, profiles[r["key"]], "views disagree: a label here teaches the weight")
                   for r in rest[:EXPLORE]]
    # Employers scored on mission alone can't disagree with themselves; fill any explore slot left by score.
    picked = {c["key"] for c in chosen}
    for r in ok[TOP:]:
        if len(chosen) >= TOP + EXPLORE:
            break
        if r["key"] not in picked:
            chosen.append(describe(r, profiles[r["key"]], "top score"))
    return chosen


def markdown(out):
    ev = out["evaluation"]
    loo = ", ".join(f"{r['model']} MRR {r.get('mrr')}" for r in ev["leave_one_out"])
    lines = [f"# Employer suggestions ({out['generated_at'][:10]})", "",
             f"{out['candidates']} job-board candidates and {out['directory_organizations']} directory organizations "
             f"compared with {out['targets']} targets. Vectorizer: "
             f"{out['model']} (leave-one-out: {loo}). Role weight {ev['w_role']}, {ev['chosen_by']}. "
             f"Set aside after two unanswered weeks: {out['set_aside']}.", ""]
    if not out["suggestions"]:
        lines.append("No candidates this run.")
    for i, s in enumerate(out["suggestions"], 1):
        lines.append(f"{i}. **{s['name']}**: score {s['score']} (role {s['role']}, mission {s['mission']}), "
                     f"{s['postings']} postings" + (f", readable as {s['readable']}" if s["readable"] else "")
                     + f". Most like {', '.join(s['like'])}." + ("" if s["why"] == "top score" else f" *{s['why']}*"))
        for e in s["examples"]:
            lines.append(f"   - [{e['title']}]({e['url']}) ({e.get('location') or 'location not listed'})")
    if out.get("directory_suggestions"):
        lines += ["", "## From the Civic Tech Field Guide directory (no postings yet)", ""]
        for i, s in enumerate(out["directory_suggestions"], 1):
            lines.append(f"{i}. **[{s['name']}]({s['website']})** ({s['place']}): mission score {s['mission']}. "
                         f"Most like {', '.join(s['like'])}.")
            if s.get("about"):
                lines.append(f"   - {s['about']}")
        lines += ["", "Directory data: Civic Tech Field Guide (civictech.guide), CC BY 4.0."]
    if out["excluded"]:
        lines += ["", "Excluded by a hard line: " + "; ".join(f"{e['name']} ({e['excluded']})" for e in out["excluded"])]
    return "\n".join(lines) + "\n"


def main():
    orgs = feed.load_orgs()
    jobs = feed.load_jobs()
    if os.environ.get("OFFLINE") != "1":
        try:
            details = tjfg.load_cache()
            board = tjfg.fetch(cache=details, today=date.today().isoformat())
            tjfg.save_cache(details, date.today().isoformat())
            print(f"Tech Jobs for Good: {len(board)} postings, {sum(j['url'] in details for j in board)} with full text")
            jobs += board
        except Exception as exc:  # one board failing shouldn't stop the run
            print(f"Tech Jobs for Good failed: {exc}")
    profiles = corpus.update(corpus.load(), jobs, orgs, date.today().isoformat())
    corpus.save(profiles)
    directory = ctfg.load(refresh=os.environ.get("CTFG_REFRESH") == "1") if os.environ.get("OFFLINE") != "1" \
        else ctfg.load(refresh=False) if (DATA / "ctfg_directory.json").exists() else {}
    profiles = corpus.with_directory(profiles, directory, orgs)
    labels = load_labels()
    space, w_role, report = evaluate.choose(profiles, labels)
    today = date.today().isoformat()
    history = json.loads((DATA / "history.json").read_text()) if (DATA / "history.json").exists() else {}
    resting = snoozed(history, labels, today)
    rows = [r for r in rank.rank(profiles, space, labels, w_role) if r["key"] not in resting]
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": space.model,
           "targets": sum(1 for p in profiles.values() if p.get("kind") == "target"),
           "candidates": sum(1 for p in profiles.values() if p.get("kind") == "candidate" and p["postings"]),
           "directory_organizations": len(directory),
           "evaluation": report, "suggestions": pick(rows, profiles),
           "directory_suggestions": pick_directory(rows, profiles), "set_aside": len(resting),
           "excluded": [{"name": r["name"], "excluded": r["excluded"]} for r in rows
                        if r["excluded"] and not r["directory_only"]]}
    (DATA / "history.json").write_text(json.dumps(remember(history, out["suggestions"] + out["directory_suggestions"], today), indent=1,
                                                  sort_keys=True) + "\n")
    (DATA / "suggestions.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (DATA / "suggestions.md").write_text(markdown(out), encoding="utf-8")
    print(markdown(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
