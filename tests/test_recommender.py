from pathlib import Path

from recommender import corpus, evaluate, rank, run, tjfg

FIXTURES = Path(__file__).parent / "fixtures"
ORGS = [{"name": "Recidiviz", "category": "Civic Tech", "tier": "2", "ats": "greenhouse", "token": "recidiviz"},
        {"name": "Mathematica", "category": "Research & Policy", "tier": "2", "ats": "", "token": ""},
        {"name": "StateJobsNY", "category": "NYS Government", "tier": "2", "ats": "statejobsny", "token": "all"},
        {"name": "NYN Jobs", "category": "Discovered", "tier": "3", "ats": "jobboard_rss", "token": "x"}]


def job(org, title, text, url, category="Discovered", collected_from=None, location="Remote"):
    return {"org": org, "title": title, "description": text, "url": url, "category": category,
            "collected_from": collected_from or org, "location": location}


def test_tjfg_cards_keep_their_own_link():
    jobs = tjfg.parse((FIXTURES / "tjfg_search.html").read_text())
    assert len(jobs) == 24
    first = jobs[0]
    assert (first["org"], first["url"]) == ("University of Georgia", "https://techjobsforgood.com/jobs/38092/")
    assert first["salary_text"] == "$50K - $55K" and first["impact_areas"] == ["Education"]
    recidiviz = next(j for j in jobs if j["org"] == "Recidiviz")
    assert recidiviz["title"] == "Impact Analytics Data Analyst"


def test_profiles_sort_targets_candidates_and_agencies():
    jobs = [job("Recidiviz", "Data Analyst", "decarceration data", "https://a/1", "Civic Tech"),
            job("Recidiviz", "Data Analyst", "posted on a board", "https://tj/1"),  # board posting by a target
            job("Pure Earth", "Data Scientist", "pollution health", "https://tj/2"),
            job("NYS Dept of Health", "Analyst", "state", "https://s/1", "NYS Government", "StateJobsNY")]
    p = corpus.update({}, jobs, ORGS, "2026-11-27")
    assert p["recidiviz"]["kind"] == "target" and len(p["recidiviz"]["postings"]) == 2
    assert p["pureearth"]["kind"] == "candidate"
    assert "nysdeptofhealth" not in p and "statejobsny" not in p


def test_profiles_expire_old_postings_and_promote_new_targets():
    p = corpus.update({}, [job("Pure Earth", "Data Scientist", "x", "https://tj/2")], ORGS, "2026-01-01")
    p = corpus.update(p, [], ORGS, "2026-11-27")
    assert "pureearth" not in p
    p = corpus.update({}, [job("Pure Earth", "Data Scientist", "x", "https://tj/2")], ORGS, "2026-11-27")
    orgs = ORGS + [{"name": "Pure Earth", "category": "Research & Policy", "tier": "2"}]
    assert corpus.update(p, [], orgs, "2026-11-27")["pureearth"]["kind"] == "target"


def test_hard_lines():
    assert rank.excluded("Booz Allen Hamilton") == "defense contractor"
    assert rank.excluded("JPMorgan Chase") == "finance employer"
    assert rank.excluded("OpenAI") == "frontier AI or big-tech AI employer"
    assert rank.excluded("Google DeepMind") is None
    assert rank.excluded("Pure Earth") is None


def _profiles():
    texts = {"Recidiviz": "criminal justice decarceration data analysis policy reform prisons sentencing",
             "Vera": "criminal justice reform incarceration research data policy sentencing",
             "Mathematica": "policy research evaluation data analysis public programs evidence",
             "Measures": "criminal justice data measures county prosecutors sentencing policy",
             "Shoe Store": "retail sneakers fashion store sales footwear customers",
             "Bakery Co": "bread pastries bakery cafe retail customers food"}
    jobs = []
    for i, (org, text) in enumerate(texts.items()):
        cat = "Civic Tech" if org in ("Recidiviz", "Vera", "Mathematica") else "Discovered"
        for n in range(2):
            jobs.append(job(org, "Analyst", f"{text} {text}", f"https://x/{i}/{n}", cat))
    orgs = [{"name": n, "category": "Civic Tech", "tier": "2"} for n in ("Recidiviz", "Vera", "Mathematica")]
    return corpus.update({}, jobs, orgs, "2026-11-27")


def test_similar_mission_ranks_first_and_a_no_pushes_down():
    p = _profiles()
    space = rank.Space(p, rank.Tfidf)
    rows = rank.rank(p, space, {}, 0.5)
    assert rows[0]["name"] == "Measures"
    no = {"measures": {"label": "no"}}
    assert "Measures" not in [r["name"] for r in rank.rank(p, space, no, 0.5)]


def test_leave_one_out_and_auc():
    p = _profiles()
    space = rank.Space(p, rank.Tfidf)
    assert evaluate.leave_one_out(p, space, {}, 0.5) is None  # fewer than 4 targets
    assert evaluate.auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert evaluate.auc([0.1], [0.9]) == 0.0


def test_labels_and_location_filter(tmp_path):
    f = tmp_path / "labels.csv"
    f.write_text("employer,label,date,note\nPew Research Center,No,2026-03-21,cut\n")
    assert run.load_labels(f) == {"pewresearchcenter": {"name": "Pew Research Center", "label": "no",
                                                        "date": "2026-03-21", "note": "cut", "reason": None}}
    far = {"postings": {"u": {"location": "St. Louis, MO"}}}
    near = {"postings": {"u": {"location": "St. Louis, MO"}, "v": {"location": "Remote (US)"}}}
    assert not run.workable_from_here(far) and run.workable_from_here(near)


def test_two_unanswered_weeks_set_an_employer_aside_for_eight():
    history = {}
    for day in ("2026-11-30", "2026-12-01", "2026-12-07"):  # two weeks (the 1st repeats week one)
        run.remember(history, [{"key": "pureearth"}], day)
    assert history["pureearth"] == ["2026-W49", "2026-W50"]
    assert run.snoozed(history, {}, "2026-12-08") == set()          # second week not over yet
    assert run.snoozed(history, {}, "2026-12-14") == {"pureearth"}
    assert run.snoozed(history, {}, "2027-01-31") == {"pureearth"}
    assert run.snoozed(history, {}, "2027-02-01") == set()           # 8 weeks after the Monday of the second week
    assert run.snoozed(history, {"pureearth": {"label": "no"}}, "2026-12-14") == set()  # labeled: handled by labels


def _ctfg_row(title, country="United States of America 🇺🇸", city="New York", types=("Organization",),
              org=("Non-profit / charity / foundation",), status="active", desc="x", url="https://x.org"):
    return {"title": title, "url": url, "status": status, "projectTypes": list(types), "organizationType": list(org),
            "location": {"city": city, "country": country}, "description": desc, "categories": ["Civic data"],
            "raw_data": {"Longer description": ""}}


def test_ctfg_keeps_active_us_organizations_dev_could_work_for():
    from recommender import ctfg
    rows = [_ctfg_row("Keep Me"),
            _ctfg_row("Abroad", country="United Kingdom"),
            _ctfg_row("A Tool", types=("Tool or platform",)),
            _ctfg_row("Startup", org=("For-profit business / social enterprise / B Corp",)),
            _ctfg_row("Dormant", status="inactive"),
            _ctfg_row("No Site", url=None),
            _ctfg_row("New York City Civic Engagement Commission", org=("Government / public sector",))]
    found = ctfg.employers(rows)
    assert list(found) == ["Keep Me"]
    assert found["Keep Me"]["place"] == "New York" and "Civic data" in found["Keep Me"]["about"]


def test_directory_entries_join_targets_or_become_candidates_without_postings():
    p = _profiles()
    directory = {"Mathematica Policy Research": {"about": "policy research evaluation", "website": "https://m.org",
                                                 "place": "Princeton, NJ"},
                 "Data Justice Lab": {"about": "criminal justice data sentencing policy reform research",
                                      "website": "https://djl.org", "place": "New York"},
                 "Sneaker Club": {"about": "retail sneakers fashion footwear", "website": "https://s.com",
                                  "place": "Chicago"}}
    orgs = [{"name": n, "category": "Civic Tech", "tier": "2"} for n in ("Recidiviz", "Vera", "Mathematica")]
    merged = corpus.with_directory(p, directory, orgs)
    assert merged["mathematica"]["about"] == "policy research evaluation" and merged["mathematica"]["kind"] == "target"
    assert merged["datajusticelab"]["kind"] == "candidate" and merged["datajusticelab"]["postings"] == {}
    assert "about" not in p["mathematica"]  # the saved profiles are untouched
    space = rank.Space(merged, rank.Tfidf)
    rows = rank.rank(merged, space, {}, 0.5)
    lab = next(r for r in rows if r["name"] == "Data Justice Lab")
    assert lab["directory_only"] and lab["role"] is None
    picks = run.pick_directory(rows, merged)
    assert [x["name"] for x in picks][0] == "Data Justice Lab"
    assert "Sneaker Club" not in [x["name"] for x in picks]           # Chicago: not somewhere Dev can work
    assert "Data Justice Lab" not in [x["name"] for x in run.pick(rows, merged)]  # kept out of the job-board list


def test_ctfg_about_drops_repeated_descriptions():
    from recommender import ctfg
    row = _ctfg_row("Repeats", desc="Connects volunteers with nonprofits.")
    row["raw_data"]["Longer description"] = "Connects volunteers with nonprofits. Since 2017."
    assert ctfg.about(row) == "Connects volunteers with nonprofits. Since 2017. Civic data"


# ---------- Tech Jobs for Good posting pages ----------

def test_tjfg_posting_page_gives_the_full_description():
    text = tjfg.parse_detail((FIXTURES / "tjfg_posting.html").read_text())
    assert text.startswith("About Zipline") and "AI tooling engineer on the Autonomy team" in text
    assert "Related Jobs" not in text and "Report an Issue" not in text   # only the description block
    assert len(text) <= corpus.TEXT_CHARS
    assert tjfg.parse_detail("<html><body>This job is closed.</body></html>") is None


def _card(url="https://techjobsforgood.com/jobs/1/"):
    return {"org": "Pure Earth", "title": "Data Scientist", "location": "Remote", "salary_text": "$90K",
            "impact_areas": ["Health"], "description": "Health. A short card snippet.", "url": url}


def test_tjfg_details_fall_back_to_the_card_and_cache_by_url():
    from collector.http import FetchError

    def broken(url):
        raise FetchError("404 Not Found")
    cache = {}
    [job] = tjfg.add_details([_card()], cache, "2026-11-30", get=broken, pause=0)
    assert job["description"] == "Health. A short card snippet." and cache == {}   # kept, retried next run

    [job] = tjfg.add_details([_card()], cache, "2026-11-30", get=lambda u: "<p>no description block</p>", pause=0)
    assert job["description"] == "Health. A short card snippet." and cache == {}

    page = '<div itemprop="description" class="f5"><div><p>Full posting about pollution data.</p></div></div>'
    calls = []
    [job] = tjfg.add_details([_card()], cache, "2026-11-30", get=lambda u: calls.append(u) or page, pause=0)
    assert job["description"] == "Health. Full posting about pollution data."
    assert (job["salary_text"], job["location"], job["impact_areas"]) == ("$90K", "Remote", ["Health"])
    [job] = tjfg.add_details([_card()], cache, "2026-12-01", get=lambda u: calls.append(u) or page, pause=0)
    assert len(calls) == 1 and cache[job["url"]]["last_seen"] == "2026-12-01"      # second run reads the cache


def test_tjfg_detail_reads_are_capped_per_run(tmp_path):
    cards = [_card(f"https://techjobsforgood.com/jobs/{i}/") for i in range(5)]
    page = '<div itemprop="description"><p>Full text.</p></div>'
    cache = {}
    tjfg.add_details(cards, cache, "2026-11-30", get=lambda u: page, pause=0, max_new=2)
    assert len(cache) == 2
    cache["https://old/"] = {"text": "x", "last_seen": "2026-01-01"}
    f = tmp_path / "details.json"
    tjfg.save_cache(cache, "2026-11-30", f)
    assert "https://old/" not in tjfg.load_cache(f) and len(tjfg.load_cache(f)) == 2


# ---------- role view from relevant postings ----------

def test_role_view_keeps_only_titles_that_look_like_the_work():
    for t in ("Data Analyst", "Senior Policy Analyst", "GIS Specialist", "Housing Budget and Policy Analyst",
              "Research Associate", "Monitoring, Evaluation, and Learning (MEL) Manager"):
        assert rank.relevant_title(t), t
    for t in ("Instructional Designer", "Curriculum Analyst", "Curriculum Specialist, K-12 Math",
              "Data Center Mechanical Engineer", "Senior Software Engineer", "Account Executive", None):
        assert not rank.relevant_title(t), t


def test_employer_with_no_relevant_postings_is_scored_on_mission_alone():
    p = _profiles()
    for n in range(2):
        p.setdefault("lessonco", {"name": "Lesson Co", "kind": "candidate", "postings": {}})["postings"][f"u{n}"] = {
            "title": "Instructional Designer", "text": "criminal justice data sentencing policy reform lessons"}
    space = rank.Space(p, rank.Tfidf)
    assert not space.has("role", "lessonco") and space.has("mission", "lessonco")
    assert space.has("role", "recidiviz")
    row = next(r for r in rank.rank(p, space, {}, 0.5) if r["name"] == "Lesson Co")
    assert row["role"] is None and row["score"] == row["mission"]


def test_pick_fills_explore_slots_when_candidates_lack_a_role_view():
    rows = [{"key": f"k{i}", "name": f"Org {i}", "score": 1 - i / 100, "role": None, "mission": 1 - i / 100,
             "like": [], "directory_only": False, "excluded": None} for i in range(12)]
    profiles = {r["key"]: {"name": r["name"], "postings": {"u": {"title": "t", "location": "Remote"}}} for r in rows}
    picks = run.pick(rows, profiles)
    assert len(picks) == run.TOP + run.EXPLORE and all(p["why"] == "top score" for p in picks)


# ---------- hard-line no's ----------

def test_hard_line_no_stays_out_but_does_not_push_lookalikes_down(tmp_path):
    f = tmp_path / "labels.csv"
    f.write_text("employer,label,date,note,reason\nVera,no,2026-11-30,ideology,hard_line\n"
                 "Mathematica,no,2026-11-30,not my work,work\nPure Earth,yes,2026-11-30,,\n")
    labels = run.load_labels(f)
    assert labels["vera"]["reason"] == "hard_line" and labels["pureearth"]["reason"] is None
    p = _profiles()
    for k in ("vera", "mathematica"):
        p[k]["kind"] = "candidate"
    space = rank.Space(p, rank.Tfidf)
    targets, negatives, pool = rank.split(p, labels, space)
    assert negatives == ["mathematica"]                      # only the work no feeds the penalty
    assert "vera" not in pool and "mathematica" not in pool  # both stay out of the suggestions
    as_hard_line = next(r for r in rank.rank(p, space, labels, 0.5) if r["name"] == "Measures")
    unlabeled_vera = {k: v for k, v in labels.items() if k != "vera"}
    without = next(r for r in rank.rank(p, space, unlabeled_vera, 0.5) if r["name"] == "Measures")
    as_work = {**labels, "vera": {**labels["vera"], "reason": "work"}}
    pushed = next(r for r in rank.rank(p, space, as_work, 0.5) if r["name"] == "Measures")
    assert as_hard_line["score"] == without["score"] > pushed["score"]
