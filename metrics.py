"""Metrics and validation-locked operating thresholds."""
import time

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

MAX_FPR = 0.01  # alarm budget used when choosing the operating point


def choose_threshold(y_val, s_val, max_fpr=MAX_FPR):
    """Pick the cutoff on Validation: best F1 among thresholds whose FPR <= max_fpr.

    If no threshold meets the budget, fall back to the best-F1 threshold overall.
    """
    order = np.argsort(-s_val)
    s, y = s_val[order], y_val[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    P, N = y.sum(), len(y) - y.sum()
    last = np.r_[np.diff(s) != 0, True]  # one candidate per distinct score
    tp, fp, s = tp[last], fp[last], s[last]
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(P, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    fpr = fp / max(N, 1)
    ok = fpr <= max_fpr
    i = np.argmax(np.where(ok, f1, -1)) if ok.any() else np.argmax(f1)
    return float(s[i])


def binary_report(y, s, thr):
    p = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    out = {
        "PR-AUC": average_precision_score(y, s),
        "Precision": precision_score(y, p, zero_division=0),
        "Recall": recall_score(y, p, zero_division=0),
        "Macro F1": f1_score(y, p, average="macro", zero_division=0),
        "Weighted F1": f1_score(y, p, average="weighted", zero_division=0),
        "FPR": fp / max(fp + tn, 1),
    }
    if len(np.unique(y)) == 2:
        out["ROC-AUC"] = roc_auc_score(y, s)
    return out


def ms_per_1000(predict_fn, X, repeats=3):
    """Median wall-clock inference time in ms per 1,000 flows (batch scoring)."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - t0)
    return 1000 * np.median(times) / len(X) * 1000
