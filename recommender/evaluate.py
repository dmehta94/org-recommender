"""Choosing the vectorizer and the role/mission weight.

Two checks:
  - Leave-one-out: hide one target at a time and see where it lands among the unlabeled candidates. Always
    available, but biased: it rewards resemblance among targets, and some "candidates" are good employers nobody
    has labeled yet (a positive-unlabeled setup). Used only to pick the vectorizer.
  - Labels: once Dev has said yes or no to at least MIN_LABELS suggestions, the weight that best separates his
    yeses from his nos (AUC) wins. Until then the weight stays at DEFAULT_W_ROLE.
"""
import numpy as np

from . import rank

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_W_ROLE = 0.5
MIN_LABELS = 12


def leave_one_out(profiles, space, labels, w_role):
    targets, negatives, pool = rank.split(profiles, labels, space)
    pool = [k for k in pool if profiles[k]["postings"]]  # job-board candidates only, so runs stay comparable
    if len(targets) < 4 or not pool:
        return None
    ranks = []
    for t in targets:
        others = [k for k in targets if k != t]
        held = space.score(t, others, negatives, w_role)[0]
        scores = [space.score(c, others, negatives, w_role)[0] for c in pool]
        ranks.append(1 + sum(s > held for s in scores))
    ranks = np.array(ranks)
    return {"mrr": round(float((1 / ranks).mean()), 3), "recall_at_10": round(float((ranks <= 10).mean()), 3),
            "targets": len(targets), "pool": len(pool)}


def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


def label_auc(profiles, space, labels, w_role):
    """AUC of the mixed score on Dev's yes/no labels, scoring each labeled employer against the orgs.csv targets."""
    targets = [k for k in space.keys if profiles[k].get("kind") == "target"]
    labeled = [(k, v["label"]) for k, v in labels.items() if k in space.index and k not in targets
               and v.get("reason") != "hard_line"]  # a hard-line no says nothing about resemblance
    if len(labeled) < MIN_LABELS:
        return None
    s = {k: space.score(k, targets, [], w_role)[0] for k, _ in labeled}
    return auc([s[k] for k, lab in labeled if lab == "yes"], [s[k] for k, lab in labeled if lab == "no"])


def choose(profiles, labels):
    """(Space, w_role, report). Vectorizer by leave-one-out at the default weight; weight by labels when there
    are enough, else the default."""
    spaces, report = [], {"leave_one_out": [], "labels": []}
    for cls in rank.available_models():
        space = rank.Space(profiles, cls)
        loo = leave_one_out(profiles, space, labels, DEFAULT_W_ROLE)
        report["leave_one_out"].append({"model": space.model, **(loo or {"mrr": None})})
        spaces.append((loo["mrr"] if loo else -1, space))
    best_space = max(spaces, key=lambda x: x[0])[1]
    w_role, best_auc = DEFAULT_W_ROLE, None
    for w in WEIGHTS:
        a = label_auc(profiles, best_space, labels, w)
        report["labels"].append({"w_role": w, "auc": a})
        if a is not None and (best_auc is None or a > best_auc):
            w_role, best_auc = w, a
    report["w_role"] = w_role
    report["chosen_by"] = "labels" if best_auc is not None else "default (not enough labels yet)"
    return best_space, w_role, report
