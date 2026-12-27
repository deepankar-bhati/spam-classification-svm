"""RBF kernel with gamma tuned: a closer look at the kernel test of the CV study.

`experiments.py` tried the RBF kernel with scikit-learn's default gamma="scale" only. This check
repeats it on the same training subsample, folds and features with gamma in the search as well.
It was added after the test run, reads training data only and changes no choice.

Usage:  python -m spam_svm.rbf_gamma
"""

from __future__ import annotations

import json

from sklearn.svm import SVC

from spam_svm.config import load_config
from spam_svm.cv import run_cv
from spam_svm.experiments import Study, kernel_subsample
from spam_svm.results import update_metrics

GAMMAS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
C_VALUES = (1.0, 10.0, 100.0, 1000.0)


def run() -> dict:
    cfg = load_config()
    st, model = Study(cfg), cfg["model"]
    clean, y, src, folds = kernel_subsample(st, model["pre"])
    grid = [(g, c) for g in GAMMAS for c in C_VALUES]
    heads = {"LinearSVC": st.svc(model["clf"]["C"]), **{gc: SVC(kernel="rbf", gamma=gc[0], C=gc[1]) for gc in grid}}
    res = run_cv(clean, y, src, folds, model["feat"], heads, st.n_jobs)["heads"]

    def brief(name) -> dict:
        s = res[name]["summary"]
        return {k: s[k] for k in ("accuracy", "macro_f1", "selection_score", "hard_ham_fp_pooled")}

    runs = [{"gamma": g, "C": c, **brief((g, c))} for g, c in grid]
    out = {"subsample_n": len(y), "linear": brief("LinearSVC"), "runs": runs,
           "best": max(runs, key=lambda r: r["selection_score"])}
    update_metrics("rbf_gamma", out)
    for r in runs:
        print(f"gamma={r['gamma']:<7g} C={r['C']:<6g} accuracy {r['accuracy']['mean']:.4f}  macro F1 {r['macro_f1']['mean']:.4f}")
    print(json.dumps({"best": out["best"], "linear": out["linear"]}, indent=1))
    return out


if __name__ == "__main__":
    run()
