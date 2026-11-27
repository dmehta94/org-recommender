"""Tech Jobs for Good search results: a mission-filtered board, read as a second source of candidate employers.

The search page lists up to 24 cards per query with the employer, title, location, pay, impact areas, and a short
snippet (usually about the employer). Several targeted queries cover the board's data and research roles.
"""
import html
import re

from collector import http
from collector.text import html_to_text

BASE = "https://techjobsforgood.com"
QUERIES = ["data scientist", "data analyst", "research analyst", "research scientist", "research associate",
           "quantitative", "statistician", "policy analyst", "evaluation", "GIS", "spatial", "data"]
_CARD_START = 'class="content card-inner"'
_HREF = re.compile(r'href="(/jobs/\d+/)')
_TITLE = re.compile(r'job-title"\s+title="([^"]*)"')
_ORG = re.compile(r'class="company_name"[^>]*>([^<]*)<')
_LOC = re.compile(r'class="location" title="([^"]*)"')
_PAY = re.compile(r'class="loc-and-sal" title="([^"]*)"')
_TAG = re.compile(r'color: #F1F1F1;margin-top: 4px;">([^<]+)<')
_SNIPPET = re.compile(r'job-snippet"[^>]*>(.*?)</div>', re.S)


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
                     "description": (" ".join(tags) + ". " + html_to_text(snippet.group(1))) if snippet else " ".join(tags),
                     "url": BASE + path, "category": "Discovered", "source": "techjobsforgood",
                     "collected_from": "Tech Jobs for Good"})
    return jobs


def fetch(queries=QUERIES):
    jobs, seen = [], set()
    for q in queries:
        for job in parse(http.get_text(f"{BASE}/jobs/", params={"q": q})):
            if job["url"] not in seen:
                seen.add(job["url"])
                jobs.append(job)
    return jobs
