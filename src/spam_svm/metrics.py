"""Metrics shared by CV, the frozen-test evaluation and the tests.

All functions take plain arrays. `scores` are continuous ranking scores
(LinearSVC `decision_function`, or `predict_proba[:, 1]` for estimators without one).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import binomtest, norm
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = float(norm.ppf(1 - (1 - confidence) / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def proportion(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_ci(k, n)
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else float("nan"), "wilson95": [lo, hi]}


def mcnemar_exact(y_true, pred_a, pred_b) -> dict[str, Any]:
    """Exact (binomial) McNemar test on paired predictions.

    b = A correct & B wrong, c = A wrong & B correct. Two-sided p from Binomial(b + c, 0.5).
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
    return {"b_a_correct_b_wrong": b, "c_a_wrong_b_correct": c, "n_discordant": b + c,
            "p_value_exact": p}


def classification_metrics(y_true, y_pred, scores, source3) -> dict[str, Any]:
    """Every per-run metric the study records. Positive class = spam (1)."""
    y_true, y_pred, scores, source3 = map(np.asarray, (y_true, y_pred, scores, source3))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], average=None,
                                                 zero_division=0)
    ham = y_true == 0
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "spam_precision": float(p[0]),
        "spam_recall": float(r[0]),
        "spam_f1": float(f[0]),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(set(y_true)) == 2 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, scores)) if len(set(y_true)) == 2 else float("nan"),
        "fpr": float(np.mean(y_pred[ham] == 1)) if ham.any() else float("nan"),
        "n": int(len(y_true)),
    }
    for src in ("easy_ham", "hard_ham"):
        m = source3 == src
        out[f"{src}_fp"] = int(np.sum(y_pred[m] == 1))
        out[f"{src}_n"] = int(m.sum())
        out[f"{src}_fpr"] = float(out[f"{src}_fp"] / out[f"{src}_n"]) if m.any() else float("nan")
    m = source3 == "spam"
    out["spam_fn"] = int(np.sum(y_pred[m] == 0))
    out["spam_n"] = int(m.sum())
    return out


def confusion(y_true, y_pred) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


SUMMARY_KEYS = ("accuracy", "macro_f1", "spam_precision", "spam_recall", "spam_f1", "roc_auc",
                "pr_auc", "fpr", "hard_ham_fpr", "easy_ham_fpr", "fit_seconds", "train_accuracy",
                "train_macro_f1", "coef_l2", "geometric_margin")


def summarize_folds(folds: list[dict[str, Any]]) -> dict[str, Any]:
    """mean +/- sample std (ddof=1) per metric, plus pooled hard_ham / easy_ham FP counts.

    Each training email is in exactly one validation fold, so the pooled hard_ham count is
    "k of the 194 training hard_ham emails were misclassified as spam" (for one CV repeat).
    """
    out: dict[str, Any] = {}
    for key in SUMMARY_KEYS:
        vals = np.array([f[key] for f in folds if key in f], dtype=float)
        if len(vals):
            out[key] = {"mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    for src in ("hard_ham", "easy_ham"):
        k = sum(f[f"{src}_fp"] for f in folds)
        n = sum(f[f"{src}_n"] for f in folds)
        out[f"{src}_fp_pooled"] = {"k": int(k), "n": int(n), "rate": k / n if n else float("nan")}
    out["selection_score"] = out["macro_f1"]["mean"] - out["macro_f1"]["std"]
    out["n_folds"] = len(folds)
    return out
