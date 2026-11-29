"""The running employer profiles: every employer's recent postings, kept across runs.

jobs.json only holds postings that are open today, so a target organization with nothing open this week would have
no text to compare against. Each run folds today's postings into data/profiles.json and keeps them for
KEEP_DAYS, so profiles fill in as the weeks go by.
"""
import json
from datetime import date, timedelta
from pathlib import Path

from . import feed

DATA = Path(__file__).resolve().parent.parent / "data"
KEEP_DAYS = 180
MAX_POSTINGS = 25        # per employer, newest kept
TEXT_CHARS = 3000        # of each posting's description
# Postings from these feeds come from agencies that the collector already reads through the feed itself.
AGENCY_CATEGORIES = {"NYC Government", "NYS Government", "Federal Government"}


def load(path=None):
    path = Path(path or DATA / "profiles.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save(profiles, path=None):
    path = Path(path or DATA / "profiles.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(sorted(profiles.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def kind_of(job, targets_by_key):
    """'target' when the posting came from an orgs.csv employer, 'candidate' when the employer isn't listed,
    None for agency feeds and multi-employer boards' listed employers."""
    source = job.get("collected_from") or job.get("org") or ""
    if feed.key(source) in targets_by_key:
        return "target", targets_by_key[feed.key(source)]["name"]
    if job.get("category") in AGENCY_CATEGORIES:
        return None, None
    if job.get("category") == "Discovered":
        listed = feed.listed_org(job.get("org"), targets_by_key.values())  # e.g. Recidiviz posting on a board
        return ("target", listed["name"]) if listed else ("candidate", job.get("org"))
    return None, None


def update(profiles, jobs, orgs, today=None):
    """Fold today's postings into the profiles and drop postings older than KEEP_DAYS."""
    today = today or date.today().isoformat()
    targets_by_key = {feed.key(o["name"]): o for o in feed.target_orgs(orgs)}
    for job in jobs:
        kind, name = kind_of(job, targets_by_key)
        if not kind or not name or not job.get("url"):
            continue
        k = feed.key(name)
        prof = profiles.setdefault(k, {"name": name, "postings": {}})
        prof["kind"] = kind
        prof["name"] = name
        if kind == "target":
            prof["category"] = targets_by_key[k].get("category")
        post = prof["postings"].setdefault(job["url"], {"first_seen": job.get("first_seen") or today})
        post.update(title=job.get("title") or "", text=(job.get("description") or "")[:TEXT_CHARS],
                    location=job.get("location"), last_seen=today, source=job.get("source"))
        if job.get("impact_areas"):
            post["impact_areas"] = job["impact_areas"]
    # Orgs Dev later adds to orgs.csv turn from candidates into targets.
    for k, prof in profiles.items():
        if k in targets_by_key:
            prof["kind"], prof["category"] = "target", targets_by_key[k].get("category")
    cutoff = (date.fromisoformat(today) - timedelta(days=KEEP_DAYS)).isoformat()
    for k in list(profiles):
        posts = {u: p for u, p in profiles[k]["postings"].items() if p.get("last_seen", today) >= cutoff}
        newest = sorted(posts.items(), key=lambda kv: kv[1].get("last_seen", ""), reverse=True)[:MAX_POSTINGS]
        profiles[k]["postings"] = dict(newest)
        if not newest:
            del profiles[k]
    return profiles



def with_directory(profiles, directory, orgs):
    """A copy of the profiles with Civic Tech Field Guide organizations folded in, for ranking only (never saved).

    A directory entry that matches a target or a job-board candidate adds its "about" text and website to that
    profile; any other entry becomes a candidate with no postings."""
    targets = list(feed.target_orgs(orgs))
    merged = {k: {**p, "postings": dict(p["postings"])} for k, p in profiles.items()}
    for name, entry in directory.items():
        listed = feed.listed_org(name, targets)
        k = feed.key(listed["name"] if listed else name)
        if k not in merged:
            merged[k] = {"name": listed["name"] if listed else name, "kind": "target" if listed else "candidate",
                         "postings": {}}
            if listed:
                merged[k]["category"] = listed.get("category")
        merged[k].update(about=entry["about"], website=entry["website"], place=entry.get("place"),
                         directory=True)
    return merged
