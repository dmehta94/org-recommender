"""Civic Tech Field Guide directory: a large, curated pool of civic and public-interest organizations.

The Field Guide (civictech.guide) publishes its directory through a public, read-only API with no key, under
CC BY 4.0. Its bulk export returns about 13,500 projects; this module keeps the active US organizations of the
kinds Dev could work for (nonprofits, government, research groups, think tanks, advocacy groups) and gives each a
short "about" text from its one-line and longer descriptions and its categories.

Those organizations have no postings, so they are ranked on the mission view alone and reported separately from
the job-board candidates (run.py), each with its website.
"""
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from collector import http

EXPORT = "https://civictech.guide/api/v1/projects/export"
PAGE = 1000
PAUSE = 4.5              # the export allows 15 requests a minute
REFRESH_DAYS = 7
DATA = Path(__file__).resolve().parent.parent / "data"
ORG_TYPES = {"Non-profit / charity / foundation", "Government / public sector", "Academic / research organization",
             "Think tanks", "Advocacy organization"}
US = "United States"
ABOUT_CHARS = 1500
FILTER_VERSION = 2       # bump when is_employer or about changes, so the cache is rebuilt


def fetch_all():
    """Every project in the export, page by page."""
    rows, offset = [], 0
    while True:
        page = http.get_json(EXPORT, params={"limit": PAGE, "offset": offset, "include": "raw_fields"})
        data = page.get("data") or []
        rows += data
        offset += len(data)
        if not data or offset >= (page.get("meta") or {}).get("total", 0):
            return rows
        time.sleep(PAUSE)


def place(row):
    loc = row.get("location") or {}
    return ", ".join(x for x in (loc.get("city") or loc.get("name"), loc.get("region") or loc.get("state")) if x)


def is_employer(row):
    """An active US organization of a kind Dev could work for."""
    loc = row.get("location") or {}
    types = set(row.get("organizationType") or [])
    return (str(loc.get("country") or "").startswith(US)
            and (row.get("status") or "").lower() == "active"
            and "Organization" in (row.get("projectTypes") or [])
            and bool(types & ORG_TYPES)
            and bool(row.get("url"))
            and not ("Government / public sector" in types and _NY_AGENCY.search(row.get("title") or "")))


def about(row):
    """The entry's descriptions and categories, each distinct passage once (descriptions are often repeated)."""
    raw = row.get("raw_data") or {}
    parts = [row.get("description") or raw.get("1-liner") or "", raw.get("Longer description") or "",
             row.get("introduction") or "", " ".join(row.get("categories") or [])]
    kept = []
    for p in (p.strip() for p in parts if p):
        if not p or any(p in k for k in kept):
            continue
        kept = [k for k in kept if k not in p] + [p]  # a longer passage replaces one it contains
    return " ".join(kept)[:ABOUT_CHARS]


# New York City and State agencies are already collected through NYC Jobs and StateJobsNY.
_NY_AGENCY = re.compile(r"\b(new york city|nyc|new york state|nys)\b", re.I)


def employers(rows):
    """{name: {"website", "place", "about", "categories", "org_type", "slug"}} for the rows that pass is_employer."""
    out = {}
    for row in rows:
        if not is_employer(row):
            continue
        out[row["title"].strip()] = {"website": row.get("url"), "place": place(row), "about": about(row),
                                     "categories": row.get("categories") or [],
                                     "org_type": (row.get("organizationType") or [None])[0], "slug": row.get("slug")}
    return out


def load(refresh=None, path=None):
    """The filtered directory, from data/ctfg_directory.json when it is under REFRESH_DAYS old, else fetched.
    A failed fetch keeps the old copy."""
    path = Path(path or DATA / "ctfg_directory.json")
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    fresh = (cached and cached.get("filter_version") == FILTER_VERSION
             and datetime.fromisoformat(cached["fetched_at"]) > datetime.now(timezone.utc) - timedelta(days=REFRESH_DAYS))
    if cached and fresh and not refresh:
        return cached["employers"]
    try:
        rows = fetch_all()
    except Exception as exc:
        print(f"Civic Tech Field Guide fetch failed: {exc}")
        return cached["employers"] if cached else {}
    found = employers(rows)
    path.write_text(json.dumps({"fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "filter_version": FILTER_VERSION,
                                "source": "Civic Tech Field Guide (civictech.guide), CC BY 4.0",
                                "projects_read": len(rows), "employers": found}, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"Civic Tech Field Guide: {len(found)} US organizations from {len(rows)} projects")
    return found
