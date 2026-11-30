"""Access to the jobs-feed checkout: its orgs.csv, its current postings, and its own filters."""
import csv
import json
import os
import sys
from pathlib import Path

FEED = Path(os.environ.get("JOBS_FEED", Path(__file__).resolve().parent.parent / "jobs-feed"))
if str(FEED) not in sys.path:
    sys.path.insert(0, str(FEED))

from collector import screen as feed_screen  # noqa: E402  (the collector's own hard filters)
from collector.fit import CURRICULUM  # noqa: E402,F401  (the collector's own title rules)
from collector.collect import _listed_org as listed_org, _norm_key  # noqa: E402,F401
from collector.sources import detect_in_html  # noqa: E402
from collector.text import location_is_ok, title_is_relevant  # noqa: E402,F401

# orgs.csv rows that are boards listing many employers, not employers Dev chose.
BOARD_PLATFORMS = {"statejobsny", "cuny_rss", "jobboard_rss", "nys_ag"}


def key(name):
    """One spelling per employer: lowercase letters and digits only."""
    return _norm_key(name, "")[0]


def load_orgs(path=None):
    with open(path or FEED / "orgs.csv", newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("name", "").strip()]


def target_orgs(orgs):
    """The employers Dev picked: every orgs.csv row except multi-employer boards."""
    return [o for o in orgs if o.get("category") != "Discovered" and (o.get("ats") or "") not in BOARD_PLATFORMS]


def load_jobs(path=None):
    return json.loads(Path(path or FEED / "data" / "jobs.json").read_text(encoding="utf-8")).get("jobs", [])


def platform_from_url(url):
    """(platform, token) when a posting's own URL shows a hiring platform the collector reads, else (None, None)."""
    platform, token = detect_in_html(url or "")
    return (platform, token) if platform and not platform.startswith("unsupported") else (None, None)
