"""Scoring candidate employers by how much they resemble the target organizations.

Two views of each employer, both built from its postings:
  - role:    the full postings whose titles look like Dev's work (data, research, analyst, evaluation, policy,
             GIS...), which mostly describe the work (titles weighted double). An employer with no such postings
             has no role vector and is scored on the mission view alone;
  - mission: the first LEAD_CHARS of each posting plus any impact-area tags, which mostly describe the employer.
Each employer is the mean of its postings' unit vectors in a view. A candidate's view score is the mean cosine
similarity to its K nearest targets, minus PENALTY times its similarity to the nearest employer Dev turned down for
its work (a "work" no). Employers turned down on a hard line stay out of the suggestions but don't push down
employers that resemble them.
The final score mixes the two views with weight W_ROLE (role) and 1 - W_ROLE (mission); evaluate.py sets W_ROLE
from Dev's labels once there are enough of them.
"""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import feed

K = 3
PENALTY = 0.5
LEAD_CHARS = 600
# Titles that read as Dev's work, for the role view: the collector's own keep rule (data, research, analyst,
# evaluation, policy...; senior, sales, clinical and software-engineering titles left out), minus its curriculum and
# instructional-design titles, plus GIS and spatial work. "Data center" facilities roles aren't data work.
ROLE_EXTRA = re.compile(r"\b(gis|geospatial|spatial)\b", re.I)
ROLE_DROP = re.compile(r"\bdata cent(?:er|re)s?\b", re.I)
VIEWS = ("role", "mission")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Employer-level hard lines, from the collector's own filters plus large finance firms.
FINANCE_ORG = re.compile(r"\b(bank|bancorp|capital one|jpmorgan|goldman sachs|morgan stanley|citigroup|citi|"
                         r"wells fargo|blackrock|hedge fund|asset management|securities|brokerage)\b", re.I)


def excluded(name):
    """Why an employer is out regardless of similarity, or None."""
    s = feed.feed_screen
    if s.FORCE_ORG.search(name):
        return "policing, corrections, intelligence, or military employer"
    if s.DEFENSE_CONTRACTOR.search(name):
        return "defense contractor"
    if s.AI_EMPLOYER.search(name) and not re.search(r"deepmind", name, re.I):
        return "frontier AI or big-tech AI employer"
    if s.CHARTER.search(name):
        return "charter or private school"
    if FINANCE_ORG.search(name):
        return "finance employer"
    return None


def relevant_title(title):
    """Whether a posting's title looks like Dev's kind of work (curriculum and instructional design don't count)."""
    title = title or ""
    return bool((feed.title_is_relevant(title) or ROLE_EXTRA.search(title))
                and not feed.CURRICULUM.search(title) and not ROLE_DROP.search(title))


def documents(prof, view):
    """One text per posting. The role view keeps only postings with relevant titles. The mission view takes every
    posting, plus the employer's own "about" text (from the Civic Tech Field Guide directory) when there is one, so
    directory organizations with no postings can still be compared."""
    posts = prof["postings"].values()
    if view == "role":
        return [f"{p['title']}. {p['title']}. {p.get('text', '')}" for p in posts if relevant_title(p.get("title"))]
    docs = [" ".join(p.get("impact_areas") or []) + " " + (p.get("text") or "")[:LEAD_CHARS] for p in posts]
    return docs + ([prof["about"]] if prof.get("about") else [])


class Tfidf:
    name = "tfidf"

    def fit(self, texts):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.5, sublinear_tf=True,
                                   stop_words="english", max_features=60000).fit(texts)
        return self

    def transform(self, texts):
        return self.vec.transform(texts).toarray()


class Embed:
    name = "embed"
    _model = None

    def fit(self, texts):
        if Embed._model is None:
            from sentence_transformers import SentenceTransformer
            Embed._model = SentenceTransformer(EMBED_MODEL)
        return self

    def transform(self, texts):
        return Embed._model.encode([t[:2000] for t in texts], normalize_embeddings=True, batch_size=32)


def available_models():
    models = [Tfidf]
    try:
        import sentence_transformers  # noqa: F401
        models.append(Embed)
    except ImportError:
        pass
    return models


def _unit(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


class Space:
    """Employer vectors in both views for one vectorizer. An employer appears in a view only if it has text for
    it: directory organizations with no postings have a mission vector but no role vector."""

    def __init__(self, profiles, model_cls):
        self.model = model_cls.name
        self.vecs, self.index = {}, {}
        for view in VIEWS:
            keys, docs, owner = [], [], []
            for k, prof in profiles.items():
                texts = [t for t in documents(prof, view) if t.strip()]
                if texts:
                    docs += texts
                    owner += [len(keys)] * len(texts)
                    keys.append(k)
            X = _unit(np.asarray(model_cls().fit(docs).transform(docs), dtype=float))
            owner = np.array(owner)
            self.index[view] = {k: i for i, k in enumerate(keys)}
            self.vecs[view] = _unit(np.array([X[owner == i].mean(axis=0) for i in range(len(keys))]))
        self.keys = list(self.index["mission"])

    def has(self, view, k):
        return k in self.index[view]

    def view_score(self, view, k, targets, negatives):
        """Score in one view, or (None, [], []) when k or every target has no text in that view."""
        idx, V = self.index[view], self.vecs[view]
        targets = [t for t in targets if t in idx and t != k]
        if k not in idx or not targets:
            return None, [], []
        v = V[idx[k]]
        sims = V[[idx[t] for t in targets]] @ v
        top = np.argsort(-sims)[:K]
        s = float(sims[top].mean())
        negatives = [n for n in negatives if n in idx]
        if negatives:
            s -= PENALTY * max(0.0, float((V[[idx[n] for n in negatives]] @ v).max()))
        return s, [targets[i] for i in top], sims[top]

    def score(self, k, targets, negatives, w_role):
        """Mixed score; mission alone when k has no postings (role is then None)."""
        role, like, _ = self.view_score("role", k, targets, negatives)
        mission, like_m, _ = self.view_score("mission", k, targets, negatives)
        if mission is None:
            mission = 0.0
        mixed = mission if role is None else w_role * role + (1 - w_role) * mission
        return mixed, {"role": None if role is None else round(role, 4), "mission": round(mission, 4),
                       "like_role": like, "like_mission": like_m}


def split(profiles, labels, space):
    yes = {k for k, v in labels.items() if v["label"] == "yes"}
    no = {k for k, v in labels.items() if v["label"] == "no"}
    work_no = {k for k in no if labels[k].get("reason") != "hard_line"}
    targets = [k for k in space.keys if profiles[k].get("kind") == "target" or k in yes]
    negatives = [k for k in space.keys if k in work_no]  # only "work" no's push lookalikes down
    pool = [k for k in space.keys if profiles[k].get("kind") == "candidate" and k not in yes and k not in no]
    return targets, negatives, pool


def rank(profiles, space, labels, w_role):
    """Candidates ranked by mixed score, with the targets each most resembles and any hard-line exclusion."""
    targets, negatives, pool = split(profiles, labels, space)
    rows = []
    for k in pool:
        s, parts = space.score(k, targets, negatives, w_role)
        like = list(dict.fromkeys(parts["like_mission"][:2] + parts["like_role"][:2]))[:3]
        rows.append({"key": k, "name": profiles[k]["name"], "score": round(s, 4), "role": parts["role"],
                     "mission": parts["mission"], "like": [profiles[t]["name"] for t in like],
                     "directory_only": not profiles[k]["postings"],
                     "excluded": excluded(profiles[k]["name"])})
    rows.sort(key=lambda r: -r["score"])
    return rows
