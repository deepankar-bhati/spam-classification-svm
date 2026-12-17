"""Cross-validation engine with per-fold feature caching.

For each fold the learned feature pipeline (`features.build_features`) is fitted on that
fold's training part only, then every classifier "head" is fitted on the same matrices.
This is exactly what `Pipeline(features + head)` does inside `cross_validate`, but the
vectorizer is fitted once per fold instead of once per (fold, hyper-parameter) pair.
Equivalence with the plain sklearn route is asserted in tests/test_pipeline.py.

Input is the *cleaned* DataFrame produced by the stateless `TextCleaner`.
"""

from __future__ import annotations

import warnings
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from spam_svm.features import build_features
from spam_svm.metrics import classification_metrics, summarize_folds


def make_folds(source3: np.ndarray, n_splits: int, seed: int, n_repeats: int = 1) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified on the 3-way source label (easy_ham / hard_ham / spam)."""
    if n_repeats == 1:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    dummy = np.zeros(len(source3))
    return [(tr, va) for tr, va in cv.split(dummy, source3)]


def scores_of(est, X) -> np.ndarray:
    """Continuous spam score: decision_function if the model has one, else P(spam)."""
    if hasattr(est, "decision_function"):
        return np.asarray(est.decision_function(X), dtype=float)
    return np.asarray(est.predict_proba(X)[:, 1], dtype=float)


def _fold_job(fold_id, tr, va, clean: pd.DataFrame, y, src, feat_spec, heads, train_metrics):
    t0 = perf_counter()
    feats = build_features(feat_spec)
    Xtr = feats.fit_transform(clean.iloc[tr])
    feat_seconds = perf_counter() - t0
    Xva = feats.transform(clean.iloc[va])
    stats = {"n_features": int(Xtr.shape[1]), "nnz": int(Xtr.nnz),
             "density": float(Xtr.nnz / (Xtr.shape[0] * Xtr.shape[1])), "n_train": int(Xtr.shape[0]),
             "feature_fit_seconds": feat_seconds}
    out = {}
    for name, head in heads.items():
        est = clone(head)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t1 = perf_counter()
            est.fit(Xtr, y[tr])
            clf_seconds = perf_counter() - t1
            s = scores_of(est, Xva)
            pred = est.predict(Xva)
        m = classification_metrics(y[va], pred, s, src[va])
        m["fit_seconds"] = feat_seconds + clf_seconds
        m["clf_fit_seconds"] = clf_seconds
        if hasattr(est, "coef_"):
            coef = est.coef_
            coef = coef.toarray() if hasattr(coef, "toarray") else np.asarray(coef)   # SVC(linear) on sparse X
            w_norm = float(np.linalg.norm(coef.ravel()))
            m["coef_l2"] = w_norm
            m["geometric_margin"] = 1.0 / w_norm if w_norm > 0 else float("inf")
        m["convergence_warnings"] = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        m["other_warnings"] = sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in caught
                                      if not issubclass(w.category, ConvergenceWarning)})
        if train_metrics:
            tr_pred = est.predict(Xtr)
            tm = classification_metrics(y[tr], tr_pred, scores_of(est, Xtr), src[tr])
            m["train_accuracy"], m["train_macro_f1"] = tm["accuracy"], tm["macro_f1"]
        out[name] = (m, s)
    return fold_id, va, stats, out


def run_cv(clean: pd.DataFrame, y: np.ndarray, src: np.ndarray, folds, feat_spec: dict[str, Any],
           heads: dict[str, Any], n_jobs: int = 5, train_metrics: bool = False) -> dict[str, Any]:
    """Run every head on the same folds. Returns {"feature_stats", "heads": {name: result}}.

    result = {"folds": [per-fold metrics], "summary": summarize_folds(...),
              "oof_scores": array (only meaningful when folds partition the data once),
              "convergence_warnings": int, "other_warnings": [...]}.
    """
    jobs = Parallel(n_jobs=min(n_jobs, len(folds)), backend="loky")(
        delayed(_fold_job)(i, tr, va, clean, y, src, feat_spec, heads, train_metrics)
        for i, (tr, va) in enumerate(folds))
    jobs.sort(key=lambda j: j[0])
    feature_stats = [j[2] for j in jobs]
    res: dict[str, Any] = {}
    for name in heads:
        fold_metrics, oof = [], np.full(len(y), np.nan)
        for _, va, _, out in jobs:
            m, s = out[name]
            fold_metrics.append(m)
            oof[va] = s
        res[name] = {
            "folds": fold_metrics,
            "summary": summarize_folds(fold_metrics),
            "oof_scores": oof,
            "convergence_warnings": int(sum(m["convergence_warnings"] for m in fold_metrics)),
            "other_warnings": sorted({w for m in fold_metrics for w in m["other_warnings"]}),
        }
    return {"feature_stats": feature_stats, "heads": res}


def summarize_feature_stats(stats: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("n_features", "nnz", "density", "feature_fit_seconds")
    return {k: {"mean": float(np.mean([s[k] for s in stats])),
                "std": float(np.std([s[k] for s in stats], ddof=1)) if len(stats) > 1 else 0.0}
            for k in keys}
