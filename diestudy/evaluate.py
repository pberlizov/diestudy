"""Metrics for die-link pairs and die clusterings."""
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import adjusted_rand_score, average_precision_score, roc_auc_score


def pair_labels(keys_a, keys_b, die_of):
    return np.array([die_of[a] == die_of[b] for a, b in zip(keys_a, keys_b)], bool)


def pair_metrics(y, score):
    y = np.asarray(y, bool)
    out = {"pairs": int(len(y)), "links": int(y.sum())}
    if 0 < y.sum() < len(y):
        out["roc_auc"] = float(roc_auc_score(y, score))
        out["pr_auc"] = float(average_precision_score(y, score))
    return out


def prf_at(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def bcubed(true, pred):
    """BCubed precision, recall and F1 over items (dicts or aligned lists of labels)."""
    items = list(true.keys()) if isinstance(true, dict) else list(range(len(true)))
    t = true if isinstance(true, dict) else dict(enumerate(true))
    p = pred if isinstance(pred, dict) else dict(enumerate(pred))
    by_t, by_p = defaultdict(set), defaultdict(set)
    for i in items:
        by_t[t[i]].add(i)
        by_p[p[i]].add(i)
    prec = np.mean([len(by_p[p[i]] & by_t[t[i]]) / len(by_p[p[i]]) for i in items])
    rec = np.mean([len(by_p[p[i]] & by_t[t[i]]) / len(by_t[t[i]]) for i in items])
    return {"bcubed_p": float(prec), "bcubed_r": float(rec), "bcubed_f1": float(2 * prec * rec / (prec + rec))}


def cluster_metrics(true, pred):
    items = list(true.keys())
    tl = [true[i] for i in items]
    pl = [pred[i] for i in items]
    out = bcubed(true, pred)
    out.update({"ari": float(adjusted_rand_score(tl, pl)), "dies_true": len(set(tl)), "dies_pred": len(set(pl)),
                "singletons_true": sum(1 for v in Counter(tl).values() if v == 1),
                "singletons_pred": sum(1 for v in Counter(pl).values() if v == 1)})
    return out
