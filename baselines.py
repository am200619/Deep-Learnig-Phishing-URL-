"""Classical baselines tuned on Validation PR-AUC (Part B)."""
import itertools
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

LR_GRID = {"C": [0.01, 0.1, 1.0, 10.0]}
HGB_GRID = {"max_depth": [6, None], "learning_rate": [0.05, 0.15], "min_samples_leaf": [20, 200]}


def make_lr(C, seed=0):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed)


def make_hgb(max_depth, learning_rate, min_samples_leaf, seed=0):
    return HistGradientBoostingClassifier(
        max_depth=max_depth, learning_rate=learning_rate, min_samples_leaf=min_samples_leaf,
        max_iter=300, l2_regularization=1.0, class_weight="balanced",
        early_stopping=False, random_state=seed)


def tune(make, grid, Xtr, ytr, Xva, yva):
    """Fit every grid point on Train, score PR-AUC on Validation, return the table and best params."""
    rows = []
    for vals in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), vals))
        t0 = time.perf_counter()
        m = make(**params).fit(Xtr, ytr)
        rows.append({**params, "val_PR-AUC": average_precision_score(yva, m.predict_proba(Xva)[:, 1]),
                     "fit_s": time.perf_counter() - t0})
    best = max(rows, key=lambda r: r["val_PR-AUC"])
    return rows, {k: best[k] for k in grid}
