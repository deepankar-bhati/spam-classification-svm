"""Fit the locked pipelines on the full training split and save them.

Reads the locked configuration from configs/config.yaml (`model:` and `baseline_model:`),
checks it matches what the CV study selected (reports/metrics.json["cv"]["selected"]),
fits on all 4,552 training emails, and saves:

  models/final_pipeline.joblib       LinearSVC pipeline (raw DataFrame -> label)
  models/baseline_pipeline.joblib    strongest CV baseline, same features (for McNemar)
  models/calibrated_pipeline.joblib  CalibratedClassifierCV(sigmoid) copy of the final
                                     pipeline, calibrated on the 5 CV folds of the
                                     training split; used only for Brier / reliability

Each saved model is reloaded and must reproduce the in-memory predictions exactly.

Usage:  python -m spam_svm.train [--allow-config-mismatch]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import warnings
from time import perf_counter
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC

from spam_svm.config import load_config, path
from spam_svm.cv import make_folds
from spam_svm.data_loader import load_split
from spam_svm.experiments import baseline_estimator
from spam_svm.features import build_pipeline, feature_names, labels, records_to_frame, vectorizer_of
from spam_svm.results import load_metrics, update_metrics

MODEL_FILES = {"final": "final_pipeline.joblib", "baseline": "baseline_pipeline.joblib",
               "calibrated": "calibrated_pipeline.joblib"}


def linear_svc(clf: dict[str, Any], cfg: dict[str, Any]) -> LinearSVC:
    loss = clf.get("loss", "squared_hinge")
    return LinearSVC(C=float(clf["C"]), loss=loss, dual=True if loss == "hinge" else "auto",
                     class_weight=clf.get("class_weight"), max_iter=cfg["cv"]["linear_svc_max_iter"],
                     random_state=cfg["seed"])


def final_pipeline(cfg: dict[str, Any]):
    m = cfg["model"]
    return build_pipeline(m["pre"], m["feat"], linear_svc(m["clf"], cfg))


def baseline_pipeline(cfg: dict[str, Any]):
    m, b = cfg["model"], cfg["baseline_model"]
    return build_pipeline(m["pre"], m["feat"], baseline_estimator(b["model"], b["params"], cfg["seed"]))


def _check_against_cv(cfg: dict[str, Any]) -> list[str]:
    cv = load_metrics().get("cv")
    if not cv:
        return ["reports/metrics.json has no 'cv' section (run spam-svm-experiments first)"]
    problems = []
    sel = cv["selected"]
    for key in ("pre", "feat", "clf"):
        if cfg["model"][key] != sel[key]:
            problems.append(f"config model.{key} = {cfg['model'][key]} but CV selected {sel[key]}")
    strongest = cv["baselines"]["strongest"]
    if cfg["baseline_model"] != strongest:
        problems.append(f"config baseline_model = {cfg['baseline_model']} but CV strongest = {strongest}")
    return problems


def _fit(pipe, X, y) -> tuple[Any, float, list[str], int]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = perf_counter()
        pipe.fit(X, y)
        seconds = perf_counter() - t0
    conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    other = sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in caught
                    if not issubclass(w.category, ConvergenceWarning)})
    return pipe, seconds, other, conv


def _sha256(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(allow_mismatch: bool = False) -> dict[str, Any]:
    cfg = load_config()
    problems = _check_against_cv(cfg)
    if problems and not allow_mismatch:
        raise SystemExit("Refusing to train:\n  " + "\n  ".join(problems))

    train = load_split("train")                                      # TRAINING SPLIT ONLY
    X = records_to_frame(train)
    _, y, src = labels(train)
    models_dir = path("models_dir")
    models_dir.mkdir(parents=True, exist_ok=True)

    out: dict[str, Any] = {"config": {"model": cfg["model"], "baseline_model": cfg["baseline_model"]},
                           "n_train": int(len(y)), "config_matches_cv_selection": not problems,
                           "config_mismatches": problems, "models": {}}

    folds = make_folds(src, cfg["cv"]["n_splits"], cfg["seed"])
    candidates = {
        "final": final_pipeline(cfg),
        "baseline": baseline_pipeline(cfg),
        "calibrated": CalibratedClassifierCV(estimator=final_pipeline(cfg), method="sigmoid", cv=folds),
    }
    for name, pipe in candidates.items():
        pipe, seconds, other, conv = _fit(pipe, X, y)
        dest = models_dir / MODEL_FILES[name]
        joblib.dump(pipe, dest)
        reloaded = joblib.load(dest)
        pred_a, pred_b = pipe.predict(X), reloaded.predict(X)
        if hasattr(pipe, "decision_function"):
            sa, sb = pipe.decision_function(X), reloaded.decision_function(X)
        else:
            sa, sb = pipe.predict_proba(X)[:, 1], reloaded.predict_proba(X)[:, 1]
        identical = bool(np.array_equal(pred_a, pred_b) and np.array_equal(sa, sb))
        info = {"file": dest.relative_to(path("models_dir").parent).as_posix(), "bytes": dest.stat().st_size,
                "sha256": _sha256(dest), "fit_seconds": seconds, "convergence_warnings": conv,
                "other_warnings": other, "reload_identical_predictions_and_scores": identical,
                "train_accuracy": float(np.mean(pred_a == y))}
        if name in ("final", "baseline"):
            feats = pipe.named_steps["features"]
            Xt = feats.transform(pipe.named_steps["clean"].transform(X))
            info.update({"n_features": int(Xt.shape[1]), "train_matrix_nnz": int(Xt.nnz),
                         "train_matrix_density": float(Xt.nnz / (Xt.shape[0] * Xt.shape[1]))})
            if name == "final":
                info["vocabulary_size_by_vectorizer"] = {
                    n: len(vectorizer_of(t).vocabulary_) for n, t, _ in feats.named_steps["union"].transformers_
                    if hasattr(vectorizer_of(t), "vocabulary_")}
                info["n_feature_names"] = int(len(feature_names(feats)))
        out["models"][name] = info
        print(f"{name:<10} fit {seconds:6.1f}s  bytes {info['bytes']:>12,}  conv {conv}  other {len(other)}  "
              f"reload identical: {identical}  train acc {info['train_accuracy']:.4f}")
        if not identical:
            raise SystemExit(f"{name}: reloaded model does not reproduce predictions")
    update_metrics("final_model", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--allow-config-mismatch", action="store_true",
                    help="train even if config.yaml differs from the CV selection (not for reported results)")
    run(ap.parse_args().allow_config_mismatch)


if __name__ == "__main__":
    sys.exit(main())
