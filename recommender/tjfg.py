"""Tech Jobs for Good search results: a mission-filtered board, read as a second source of candidate employers.

The search page lists up to 24 cards per query with the employer, title, location, pay, impact areas, and a short
snippet (usually about the employer). Several targeted queries cover the board's data and research roles.

A card's snippet is only a couple of hundred characters, while other boards give the full posting, so each card's
posting page (techjobsforgood.com/jobs/<id>/) is read for its description. Descriptions are cached by URL in
data/tjfg_details.json, so a daily run only reads cards it hasn't seen. A card whose page can't be read keeps its
card text and is tried again on the next run.
"""
import html
import json
import re
import time
from datetime import date, timedelta
from pathlib import Path

from .corpus import KEEP_DAYS, TEXT_CHARS  # first: importing corpus puts the jobs-feed checkout on the path

from collector import http  # noqa: E402
from collector.text import html_to_text  # noqa: E402

BASE = "https://techjobsforgood.com"
QUERIES = ["data scientist", "data analyst", "research analyst", "research scientist", "research associate",
           "quantitative", "statistician", "policy analyst", "evaluation", "GIS", "spatial", "data"]
CACHE = Path(__file__).resolve().parent.parent / "data" / "tjfg_details.json"
PAUSE = 1.0              # seconds between posting-page reads
MAX_NEW_PAGES = 150      # posting pages read per run at most; the rest wait for the next run
_CARD_START = 'class="content card-inner"'
_HREF = re.compile(r'href="(/jobs/\d+/)')
_TITLE = re.compile(r'job-title"\s+title="([^"]*)"')
_ORG = re.compile(r'class="company_name"[^>]*>([^<]*)<')
_LOC = re.compile(r'class="location" title="([^"]*)"')
_PAY = re.compile(r'class="loc-and-sal" title="([^"]*)"')
_TAG = re.compile(r'color: #F1F1F1;margin-top: 4px;">([^<]+)<')
_SNIPPET = re.compile(r'job-snippet"[^>]*>(.*?)</div>', re.S)
_DESCRIPTION = re.compile(r'<div[^>]*itemprop="description"[^>]*>')
_DIV = re.compile(r"<(/?)div\b", re.I)


def _card_text(tags, snippet_html):
    return (" ".join(tags) + ". " + html_to_text(snippet_html)) if snippet_html else " ".join(tags)


def parse(raw):
    jobs, seen = [], set()
    for card in (raw or "").split(_CARD_START)[1:]:
        href, title, org = _HREF.search(card), _TITLE.search(card), _ORG.search(card)
        if not href or not title or not org or href.group(1) in seen:
            continue
        path = href.group(1)
        seen.add(path)
        loc = _LOC.search(card)
        pay = _PAY.search(card)
        location = html.unescape(loc.group(1)) if loc else ""
        pay_text = html.unescape(pay.group(1))[len(location):].strip() if pay else ""
        tags = [html.unescape(t).strip() for t in _TAG.findall(card)]
        snippet = _SNIPPET.search(card)
        jobs.append({"org": html.unescape(org.group(1)).strip(), "title": html.unescape(title.group(1)).strip(),
                     "location": location, "salary_text": pay_text or None, "impact_areas": tags,
                     "description": _card_text(tags, snippet.group(1) if snippet else ""),
                     "url": BASE + path, "category": "Discovered", "source": "techjobsforgood",
                     "collected_from": "Tech Jobs for Good"})
    return jobs


def parse_detail(raw):
    """The posting's description from its page, as plain text capped at TEXT_CHARS, or None when the page has no
    description block (a closed posting or a changed layout)."""
    m = _DESCRIPTION.search(raw or "")
    if not m:
        return None
    depth, end = 1, len(raw)
    for tag in _DIV.finditer(raw, m.end()):  # the block ends at the </div> that closes its opening <div>
        depth += -1 if tag.group(1) else 1
        if depth == 0:
            end = tag.start()
            break
    text = html_to_text(raw[m.end():end]).strip()
    return text[:TEXT_CHARS] or None


def load_cache(path=CACHE):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_cache(cache, today, path=CACHE):
    """Write the cache, dropping descriptions of postings not seen in KEEP_DAYS (the profiles drop them too)."""
    cutoff = (date.fromisoformat(today) - timedelta(days=KEEP_DAYS)).isoformat()
    kept = {u: v for u, v in cache.items() if v.get("last_seen", today) >= cutoff}
    Path(path).write_text(json.dumps(dict(sorted(kept.items())), indent=1, ensure_ascii=False) + "\n",
                          encoding="utf-8")


def add_details(jobs, cache, today, get=None, pause=PAUSE, max_new=MAX_NEW_PAGES):
    """Replace each card's snippet with its posting's full description, reading pages not already in the cache.
    Card fields (tags, pay, location) are kept, and the impact-area tags stay at the front of the text."""
    get = get or http.get_text
    read = 0
    for job in jobs:
        url = job["url"]
        if url not in cache and read < max_new:
            if read:
                time.sleep(pause)
            read += 1
            try:
                text = parse_detail(get(url))
            except http.FetchError:
                text = None
            if text:
                cache[url] = {"text": text}
        if url in cache:
            cache[url]["last_seen"] = today
            job["description"] = ((" ".join(job["impact_areas"]) + ". ") if job["impact_areas"] else "") \
                + cache[url]["text"]
    return jobs


def fetch(queries=QUERIES, cache=None, today=None):
    """Cards from every query, with full descriptions when a cache dict is given (run.py passes one)."""
    jobs, seen = [], set()
    for q in queries:
        for job in parse(http.get_text(f"{BASE}/jobs/", params={"q": q})):
            if job["url"] not in seen:
                seen.add(job["url"])
                jobs.append(job)
    if cache is not None:
        add_details(jobs, cache, today or date.today().isoformat())
    return jobs
