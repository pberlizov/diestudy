"""Learning from the reviewer (tested 2026-11-06 and left out of the defaults: no gain on synthetic studies, whose
true links scored below 0.01 were never asked; BCubed F1 -0.02 on RRDP development groups, where the review's hard
pairs bias the fit).

The shipped models were fitted on other coins; on photographs unlike theirs the link
probabilities drift (true links scored too low, say). The reviewer's answers are labels for exactly those pairs:
after enough of them, the probabilities are recalibrated by a logistic fit on the model's own logit (two parameters,
so a few dozen answers suffice and the order of the pairs is kept). Answers bind as before; recalibration moves the
pairs nobody has answered yet.
"""
import numpy as np

MIN_ANSWERS = 30


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def recalibration(p_answered, same, min_answers=MIN_ANSWERS):
    """(slope, intercept) of the logistic fit of the answers on the logit of their probabilities, or None when there
    are too few answers, only one kind of answer, or the fit would reverse the model's order."""
    same = np.asarray(same, bool)
    if len(same) < min_answers or same.all() or not same.any():
        return None
    from sklearn.linear_model import LogisticRegression
    x = _logit(p_answered).reshape(-1, 1)
    m = LogisticRegression(C=1.0).fit(x, same.astype(int))
    a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
    return (a, b) if a > 0 else None


def apply(p, fit):
    """Probabilities after recalibration; unchanged without a fit."""
    if fit is None:
        return np.asarray(p, float)
    a, b = fit
    return 1 / (1 + np.exp(-(a * _logit(p) + b)))
