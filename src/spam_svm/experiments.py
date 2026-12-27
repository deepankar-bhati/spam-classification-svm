"""Training-set cross-validation studies and model selection.

Every number comes from 5-fold StratifiedKFold on the TRAINING split (n = 4,552),
stratified on the 3-way source label, identical folds for every run. The test split
is never loaded here. Selection follows the rule committed in configs/config.yaml
(`selection:`) before this script was first run.

Writes reports/metrics.json["cv"] and the CV figures in reports/figures/.

Usage:  python -m spam_svm.experiments
"""

from __future__ import annotations

import copy
import json
import warnings
from time import perf_counter
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from spam_svm import plots
from spam_svm.config import load_config, path
from spam_svm.cv import make_folds, run_cv, summarize_feature_stats
from spam_svm.data_loader import load_split
from spam_svm.features import TextCleaner, build_features, labels, records_to_frame
from spam_svm.results import update_metrics

LOG: list[str] = []


def log(msg: str) -> None:
    LOG.append(msg)
    print(msg, flush=True)


class Study:
    """Holds the training data, the fixed folds and the cleaned-text cache."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.seed = cfg["seed"]
        self.cvcfg = cfg["cv"]
        self.sel = cfg["selection"]
        train = load_split("train")                                  # TRAINING SPLIT ONLY
        self.X = records_to_frame(train)
        self.ids, self.y, self.src = labels(train)
        self.folds = make_folds(self.src, self.cvcfg["n_splits"], self.seed)
        self.n_jobs = self.cvcfg["n_jobs"]
        self._clean: dict[str, Any] = {}
        lo, hi, n = self.cvcfg["c_grid_log10"]
        self.c_grid = [float(c) for c in np.logspace(lo, hi, n)]

    def cleaned(self, pre: dict[str, Any]):
        key = json.dumps(pre, sort_keys=True)
        if key not in self._clean:
            self._clean[key] = TextCleaner(**pre).fit_transform(self.X)   # stateless: no fitted state
        return self._clean[key]

    def svc(self, C: float, loss: str = "squared_hinge", class_weight=None) -> LinearSVC:
        return LinearSVC(C=C, loss=loss, dual=True if loss == "hinge" else "auto",
                         class_weight=class_weight, max_iter=self.cvcfg["linear_svc_max_iter"],
                         random_state=self.seed)


# ----------------------------------------------------------------------------- selection helpers

def _pick_hyper(results: dict[str, Any], values: list[float], prefer_small: bool) -> int:
    """Index of the best hyper-parameter: max selection score; within min_improvement of the
    best, the most-regularised value (smallest C, or largest alpha)."""
    scores = [results[i]["summary"]["selection_score"] for i in range(len(values))]
    best = max(scores)
    tied = [i for i, s in enumerate(scores) if s >= best - 0.001]
    return min(tied, key=lambda i: values[i]) if prefer_small else max(tied, key=lambda i: values[i])


def _brief(summary: dict[str, Any]) -> str:
    s = summary
    return (f"acc {s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f}  "
            f"macroF1 {s['macro_f1']['mean']:.4f}±{s['macro_f1']['std']:.4f}  "
            f"score {s['selection_score']:.4f}  PR-AUC {s['pr_auc']['mean']:.4f}  "
            f"hard_ham FP {s['hard_ham_fp_pooled']['k']}/{s['hard_ham_fp_pooled']['n']}")


def evaluate(st: Study, name: str, pre: dict, feat: dict, *, loss="squared_hinge", class_weight=None,
             c_values: list[float] | None = None, train_metrics=True) -> dict[str, Any]:
    """LinearSVC over a C grid for one (preprocessing, features) variant; best C by the rule."""
    c_values = c_values or st.c_grid
    t0 = perf_counter()
    heads = {i: st.svc(c, loss, class_weight) for i, c in enumerate(c_values)}
    res = run_cv(st.cleaned(pre), st.y, st.src, st.folds, feat, heads, st.n_jobs, train_metrics)
    hr = res["heads"]
    bi = _pick_hyper(hr, c_values, prefer_small=True)
    best = hr[bi]
    rec = {
        "name": name, "pre": copy.deepcopy(pre), "feat": copy.deepcopy(feat),
        "clf": {"type": "LinearSVC", "loss": loss, "class_weight": class_weight, "C": c_values[bi]},
        "summary": best["summary"],
        "feature_stats": summarize_feature_stats(res["feature_stats"]),
        "c_curve": [{"C": c, **{k: hr[i]["summary"][k] for k in ("accuracy", "macro_f1", "hard_ham_fp_pooled",
                                                                   "pr_auc", "selection_score")},
                     **({"train_macro_f1": hr[i]["summary"]["train_macro_f1"]} if train_metrics else {}),
                     "geometric_margin": hr[i]["summary"].get("geometric_margin"),
                     "convergence_warnings": hr[i]["convergence_warnings"]}
                    for i, c in enumerate(c_values)],
        "convergence_warnings_best_C": best["convergence_warnings"],
        "convergence_warnings_any_C": int(sum(hr[i]["convergence_warnings"] for i in hr)),
        "other_warnings": sorted({w for i in hr for w in hr[i]["other_warnings"]}),
        "wall_seconds": perf_counter() - t0,
        "_oof": best["oof_scores"],
    }
    log(f"  {name:<44} C={c_values[bi]:<9.4g} {_brief(best['summary'])}  "
        f"conv={rec['convergence_warnings_best_C']}  ({rec['wall_seconds']:.0f}s)")
    return rec


def adopt(options: list[dict], sel: dict, stage: str, decisions: list) -> dict:
    """Walk options in parsimony order; a later option replaces the current one only if it
    raises the selection score by >= min_improvement and passes both guardrails."""
    cur = options[0]
    trail = []
    g = sel["guardrails"]
    for cand in options[1:]:
        cs, ks = cand["summary"], cur["summary"]
        gain = cs["selection_score"] - ks["selection_score"]
        hh = cs["hard_ham_fp_pooled"]["k"] - ks["hard_ham_fp_pooled"]["k"]
        pr = ks["pr_auc"]["mean"] - cs["pr_auc"]["mean"]
        ok = gain >= sel["min_improvement"] and hh <= g["hard_ham_fp_increase_max"] and pr <= g["pr_auc_drop_max"]
        trail.append({"candidate": cand["name"], "vs": cur["name"], "score_gain": gain,
                      "hard_ham_fp_change": hh, "pr_auc_drop": pr, "adopted": bool(ok)})
        if ok:
            cur = cand
    decisions.append({"stage": stage, "options": [o["name"] for o in options], "chosen": cur["name"],
                      "comparisons": trail})
    log(f"  -> {stage}: chose {cur['name']}")
    return cur


def strip(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------- studies

def standardisation_benchmark(st: Study, pre: dict, feat: dict) -> tuple[dict, list[dict]]:
    """Prove StandardScaler(with_mean=True) fails on sparse TF-IDF; compare scalers x min_df."""
    feats = build_features(feat)
    Xs = feats.fit_transform(st.cleaned(pre))
    proof: dict[str, Any] = {"matrix_shape": list(Xs.shape), "matrix_format": Xs.format, "nnz": int(Xs.nnz),
                             "density": Xs.nnz / (Xs.shape[0] * Xs.shape[1])}
    try:
        StandardScaler(with_mean=True).fit(Xs)
        proof["with_mean_true_error"] = None
    except ValueError as exc:
        proof["with_mean_true_error"] = f"ValueError: {exc}"
    dense_bytes = Xs.shape[0] * Xs.shape[1] * 8
    sparse_bytes = Xs.data.nbytes + Xs.indices.nbytes + Xs.indptr.nbytes
    proof.update({"dense_float64_bytes": int(dense_bytes), "dense_float64_gib": dense_bytes / 2**30,
                  "csr_bytes": int(sparse_bytes), "dense_to_sparse_ratio": dense_bytes / sparse_bytes,
                  "note": "fitted on the full training split for the footprint only; CV refits per fold"})
    log(f"  StandardScaler(with_mean=True) on CSR -> {proof['with_mean_true_error']!r}")
    log(f"  dense float64 would need {proof['dense_float64_gib']:.2f} GiB vs CSR {sparse_bytes / 2**20:.1f} MiB")

    runs = []
    for min_df in (2, 1, 5):
        for scaler in ("none", "maxabs", "standard"):
            f = copy.deepcopy(feat)
            f["word"]["min_df"] = min_df
            f["scaler"] = scaler
            runs.append(evaluate(st, f"scaler={scaler}, min_df={min_df}", pre, f))
    return proof, runs


def stopword_cue_analysis(st: Study, pre: dict, feat: dict, C: float) -> dict[str, Any]:
    """Fit once on the full TRAINING split with stop words kept; how much weight do they carry?"""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    feats = build_features(feat)
    Xs = feats.fit_transform(st.cleaned(pre))
    clf = st.svc(C).fit(Xs, st.y)
    names = feats.named_steps["union"].get_feature_names_out()
    w = clf.coef_.ravel()
    is_stop = np.array([all(t in ENGLISH_STOP_WORDS for t in n.split("__", 1)[1].split(" ")) for n in names])
    order = np.argsort(-np.abs(w) * is_stop)
    top = [{"feature": names[i].split("__", 1)[1], "weight": float(w[i]),
            "direction": "spam" if w[i] > 0 else "ham"} for i in order[:15] if is_stop[i]]
    cues = {}
    vocab = {n.split("__", 1)[1]: i for i, n in enumerate(names)}
    for cue in ("free", "you", "your", "now", "call", "please", "here", "off", "money", "our"):
        cues[cue] = {"in_sklearn_stop_list": cue in ENGLISH_STOP_WORDS,
                     "weight": float(w[vocab[cue]]) if cue in vocab else None}
    return {"share_of_abs_weight_on_stopword_only_features": float(np.abs(w[is_stop]).sum() / np.abs(w).sum()),
            "n_stopword_only_features": int(is_stop.sum()), "n_features": int(len(w)),
            "top_stopword_features_by_abs_weight": top, "cue_words": cues,
            "note": "single fit on the full training split (no test data), stop words kept, selected C"}


def kernel_subsample(st: Study, pre: dict):
    """The fixed stratified training subsample of the kernel tests: cleaned text, labels, sources, folds."""
    idx = np.arange(len(st.y))
    sub, _ = train_test_split(idx, train_size=st.cvcfg["kernel_subsample"], stratify=st.src, random_state=st.seed)
    sub = np.sort(sub)
    clean = st.cleaned(pre).iloc[sub].reset_index(drop=True)
    y, src = st.y[sub], st.src[sub]
    return clean, y, src, make_folds(src, st.cvcfg["n_splits"], st.seed)


def kernel_test(st: Study, pre: dict, feat: dict, C: float) -> dict[str, Any]:
    clean, y, src, folds = kernel_subsample(st, pre)
    heads = {"LinearSVC (liblinear)": st.svc(C)}
    for c in (0.1, 1.0, 10.0, 100.0):
        heads[f"SVC linear C={c:g}"] = SVC(kernel="linear", C=c)
        heads[f"SVC rbf C={c:g}"] = SVC(kernel="rbf", C=c, gamma="scale")
    t0 = perf_counter()
    res = run_cv(clean, y, src, folds, feat, heads, st.n_jobs)
    out = {"subsample_n": len(y), "subsample_by_source3": {s: int(np.sum(src == s)) for s in np.unique(src)},
           "linear_svc_C": C, "wall_seconds": perf_counter() - t0, "models": {}}
    for name, r in res["heads"].items():
        s = r["summary"]
        out["models"][name] = {"accuracy": s["accuracy"], "macro_f1": s["macro_f1"], "pr_auc": s["pr_auc"],
                               "hard_ham_fp_pooled": s["hard_ham_fp_pooled"], "selection_score": s["selection_score"],
                               "clf_fit_seconds_mean": float(np.mean([f["clf_fit_seconds"] for f in r["folds"]]))}
        log(f"  kernel {name:<24} {_brief(s)}  clf fit {out['models'][name]['clf_fit_seconds_mean']:.2f}s")
    n_tr = int(np.mean([len(tr) for tr, _ in folds]))
    out["memory_note"] = (
        f"libsvm (SVC) works on the kernel matrix: {n_tr} training rows per fold -> a full Gram matrix of "
        f"{n_tr}^2 x 8 B = {n_tr ** 2 * 8 / 2**20:.0f} MiB (cached up to cache_size=200 MB); on all "
        f"{len(st.y)} training emails it would be {len(st.y) ** 2 * 8 / 2**20:.0f} MiB, and fit time grows "
        f"between O(n^2) and O(n^3). liblinear (LinearSVC) works on the sparse feature matrix directly, "
        f"with cost roughly linear in its non-zeros.")
    return out


def baselines(st: Study, pre: dict, feat: dict) -> dict[str, Any]:
    clean = st.cleaned(pre)
    grids = {
        "MultinomialNB": ("alpha", [float(a) for a in np.logspace(-3, 0, 7)], lambda a: MultinomialNB(alpha=a), False),
        "ComplementNB": ("alpha", [float(a) for a in np.logspace(-3, 0, 7)], lambda a: ComplementNB(alpha=a), False),
        # scikit-learn 1.10: C is deprecated in LogisticRegression; alpha = 1/C, C left at its default.
        "LogisticRegression": ("alpha", [float(a) for a in np.logspace(-2, 3, 11)],
                               lambda a: LogisticRegression(alpha=a, solver="lbfgs", max_iter=5000), False),
        "RidgeClassifier": ("alpha", [float(a) for a in np.logspace(-2, 2, 9)], lambda a: RidgeClassifier(alpha=a), False),
        "SGDClassifier(hinge)": ("alpha", [float(a) for a in np.logspace(-7, -3, 9)],
                                 lambda a: SGDClassifier(loss="hinge", alpha=a, max_iter=5000, tol=1e-4,
                                                         random_state=st.seed), False),
        "SGDClassifier(log_loss)": ("alpha", [float(a) for a in np.logspace(-7, -3, 9)],
                                    lambda a: SGDClassifier(loss="log_loss", alpha=a, max_iter=5000, tol=1e-4,
                                                            random_state=st.seed), False),
    }
    heads, index = {"Dummy(most_frequent)": DummyClassifier(strategy="most_frequent")}, {}
    for model, (param, values, make, _) in grids.items():
        for v in values:
            key = f"{model}|{v}"
            heads[key] = make(v)
            index.setdefault(model, []).append((key, v))
    t0 = perf_counter()
    res = run_cv(clean, st.y, st.src, st.folds, feat, heads, st.n_jobs)["heads"]
    out = {"wall_seconds": perf_counter() - t0, "models": {}}
    d = res["Dummy(most_frequent)"]
    out["models"]["Dummy(most_frequent)"] = {"params": {"strategy": "most_frequent"}, "summary": d["summary"],
                                             "convergence_warnings": 0, "other_warnings": d["other_warnings"],
                                             "_oof": d["oof_scores"]}
    for model, entries in index.items():
        param = grids[model][0]
        values = [v for _, v in entries]
        sub = {i: res[k] for i, (k, _) in enumerate(entries)}
        bi = _pick_hyper(sub, values, prefer_small=False)            # most regularised = largest alpha
        out["models"][model] = {
            "params": {param: values[bi]}, "summary": sub[bi]["summary"],
            "grid": [{param: v, "macro_f1": sub[i]["summary"]["macro_f1"],
                      "selection_score": sub[i]["summary"]["selection_score"],
                      "convergence_warnings": sub[i]["convergence_warnings"]} for i, v in enumerate(values)],
            "convergence_warnings": sub[bi]["convergence_warnings"],
            "other_warnings": sub[bi]["other_warnings"], "_oof": sub[bi]["oof_scores"],
        }
    for model, r in out["models"].items():
        log(f"  {model:<26} {r['params']}  {_brief(r['summary'])}  conv={r['convergence_warnings']} "
            f"warn={len(r['other_warnings'])}")
    return out


def baseline_estimator(model: str, params: dict, seed: int):
    if model == "MultinomialNB":
        return MultinomialNB(**params)
    if model == "ComplementNB":
        return ComplementNB(**params)
    if model == "LogisticRegression":
        return LogisticRegression(alpha=params["alpha"], solver="lbfgs", max_iter=5000)
    if model == "RidgeClassifier":
        return RidgeClassifier(**params)
    if model.startswith("SGDClassifier"):
        loss = model[model.index("(") + 1:-1]
        return SGDClassifier(loss=loss, alpha=params["alpha"], max_iter=5000, tol=1e-4, random_state=seed)
    if model.startswith("Dummy"):
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(model)


def repeated_stability(st: Study, pre: dict, feat: dict, models: dict[str, Any]) -> dict[str, Any]:
    folds = make_folds(st.src, st.cvcfg["n_splits"], st.seed, n_repeats=st.cvcfg["repeats_for_stability"])
    res = run_cv(st.cleaned(pre), st.y, st.src, folds, feat, models, st.n_jobs)["heads"]
    out = {"scheme": f"RepeatedStratifiedKFold(n_splits={st.cvcfg['n_splits']}, "
                     f"n_repeats={st.cvcfg['repeats_for_stability']}, random_state={st.seed}) on source3",
           "models": {}}
    for name, r in res.items():
        s = r["summary"]
        out["models"][name] = {"summary": s, "convergence_warnings": r["convergence_warnings"],
                               "per_fold_accuracy": [f["accuracy"] for f in r["folds"]]}
        log(f"  repeated {name:<28} {_brief(s)}  conv={r['convergence_warnings']}")
    return out


def oof_thresholds(scores: np.ndarray, y: np.ndarray, src: np.ndarray, targets=(0.01, 0.005)) -> dict[str, Any]:
    """Decision thresholds chosen on out-of-fold TRAINING scores (never on test).

    Rule: predict spam when score > t. For a target ham FPR f, t is the (floor(f * n_ham)+1)-th
    largest ham score, so at most floor(f * n_ham) training ham emails score above it.
    """
    ham = np.sort(scores[y == 0])[::-1]
    out = {"default": {"threshold": 0.0}}
    for f in targets:
        allowed = int(np.floor(f * len(ham)))
        out[f"ham_fpr_le_{f:g}"] = {"threshold": float(ham[allowed]), "target_ham_fpr": f}
    for v in out.values():
        t = v["threshold"]
        pred = (scores > t).astype(int)
        v["oof_spam_recall"] = float(np.mean(pred[y == 1] == 1))
        v["oof_ham_fpr"] = float(np.mean(pred[y == 0] == 1))
        v["oof_easy_ham_fpr"] = float(np.mean(pred[src == "easy_ham"] == 1))
        v["oof_hard_ham_fpr"] = float(np.mean(pred[src == "hard_ham"] == 1))
    return out


# ----------------------------------------------------------------------------- driver

def _smoke(st: Study, n: int = 600) -> None:
    """Shrink the study to a stratified training subsample for a fast code-path check."""
    keep, _ = train_test_split(np.arange(len(st.y)), train_size=n, stratify=st.src, random_state=0)
    keep = np.sort(keep)
    st.X = st.X.iloc[keep].reset_index(drop=True)
    st.ids, st.y, st.src = st.ids[keep], st.y[keep], st.src[keep]
    st.folds = make_folds(st.src, st.cvcfg["n_splits"], st.seed)
    st.c_grid = [0.1, 1.0, 10.0]
    st.cvcfg = {**st.cvcfg, "kernel_subsample": 300, "c_refine_points": 3}


def run(smoke_dir=None) -> dict[str, Any]:
    cfg = load_config()
    st = Study(cfg)
    if smoke_dir is not None:
        _smoke(st)
    t_start = perf_counter()
    decisions: list[dict] = []
    log(f"Training split n={len(st.y)}, folds={len(st.folds)} (StratifiedKFold on source3, seed {st.seed})")

    pre = {"header_mode": "body_subject_only", "placeholders": True, "stopwords": "none", "stemmer": "none",
           "strip_html_residue": True}
    feat = {"word": {"ngram": [1, 2], "min_df": 2, "max_df": 1.0, "sublinear_tf": True}, "char": None,
            "subject_weight": None, "scaler": "none"}

    log("\n[1] Standardisation vs sparsity")
    proof, std_runs = standardisation_benchmark(st, pre, feat)
    scaler_opts = [r for r in std_runs if r["feat"]["word"]["min_df"] == 2]           # none, maxabs, standard
    cur = adopt(scaler_opts, st.sel, "scaler (min_df=2)", decisions)
    feat = copy.deepcopy(cur["feat"])

    log("\n[2] Header ablation (leakage check; primary mode stays body_subject_only)")
    hdr_runs = [cur, evaluate(st, "header_mode=with_selected_headers", {**pre, "header_mode": "with_selected_headers"}, feat)]
    hdr_runs[0] = {**hdr_runs[0], "name": "header_mode=body_subject_only"}

    log("\n[3] Preprocessing ablations")
    stem_runs = [evaluate(st, f"stemmer={s}", {**pre, "stemmer": s}, feat) for s in ("none", "porter", "snowball")]
    cur = adopt(stem_runs, st.sel, "stemming", decisions)
    pre = copy.deepcopy(cur["pre"])
    stop_runs = [evaluate(st, f"stopwords={s}", {**pre, "stopwords": s}, feat) for s in ("none", "sklearn_english")]
    stop_analysis = stopword_cue_analysis(st, {**pre, "stopwords": "none"}, feat, stop_runs[0]["clf"]["C"])
    cur = adopt(stop_runs, st.sel, "stop words", decisions)
    pre = copy.deepcopy(cur["pre"])
    ph_runs = [evaluate(st, f"placeholders={p}", {**pre, "placeholders": p}, feat) for p in (True, False)]
    cur = adopt(ph_runs, st.sel, "placeholders", decisions)
    pre = copy.deepcopy(cur["pre"])

    log("\n[4] Feature engineering")
    word = feat["word"]
    ngram_runs = [evaluate(st, f"word ngram={lo},{hi}", pre, {**feat, "word": {**word, "ngram": [lo, hi]}})
                  for lo, hi in ((1, 1), (1, 2), (1, 3))]
    cur = adopt(ngram_runs, st.sel, "word n-gram range", decisions)
    feat = copy.deepcopy(cur["feat"])
    tune_runs = []
    for min_df in (1, 2, 3):
        for max_df in (1.0, 0.5):
            for sub in (True, False):
                w = {**feat["word"], "min_df": min_df, "max_df": max_df, "sublinear_tf": sub}
                tune_runs.append(evaluate(st, f"word min_df={min_df} max_df={max_df} sublinear={sub}", pre,
                                          {**feat, "word": w}))
    tune_runs.sort(key=lambda r: (r["feat"]["word"] != feat["word"],))                # current setting first
    word_best = adopt(tune_runs, st.sel, "word vectorizer min_df/max_df/sublinear_tf", decisions)
    char_spec = {"ngram": [3, 5], "min_df": 2, "max_df": 1.0, "sublinear_tf": True}
    char_runs = [evaluate(st, "char_wb 3-5 alone", pre, {**feat, "word": None, "char": char_spec})]
    union_runs = []
    for min_df in (1, 2, 3):
        for max_df in (1.0, 0.5):
            for sub in (True, False):
                spec = {"word": {**word_best["feat"]["word"], "ngram": [1, 2], "min_df": min_df, "max_df": max_df,
                                 "sublinear_tf": sub},
                        "char": {"ngram": [3, 5], "min_df": min_df, "max_df": max_df, "sublinear_tf": sub}}
                union_runs.append(evaluate(st, f"union word1-2+char_wb3-5 min_df={min_df} max_df={max_df} "
                                               f"sublinear={sub}", pre, {**feat, **spec}))
    union_best = max(union_runs, key=lambda r: r["summary"]["selection_score"])
    cur = adopt([word_best, char_runs[0], union_best], st.sel, "word vs char vs union", decisions)
    feat = copy.deepcopy(cur["feat"])
    subj_runs = [cur] + [evaluate(st, f"+ subject vectorizer weight={w}", pre, {**feat, "subject_weight": w})
                         for w in (0.5, 1.0, 2.0)]
    cur = adopt(subj_runs, st.sel, "subject weighting", decisions)
    feat = copy.deepcopy(cur["feat"])
    rescale_runs = [cur] + [evaluate(st, f"final features + scaler={s}", pre, {**feat, "scaler": s})
                            for s in ("none", "maxabs", "standard") if s != feat["scaler"]]
    cur = adopt(rescale_runs, st.sel, "scaler re-check on final features", decisions)
    feat = copy.deepcopy(cur["feat"])

    log("\n[5] LinearSVC deep dive")
    svm_runs = [evaluate(st, f"loss={loss}, class_weight={cw}", pre, feat, loss=loss, class_weight=cw)
                for loss in ("squared_hinge", "hinge") for cw in (None, "balanced")]
    cur = adopt(svm_runs, st.sel, "loss / class_weight", decisions)
    c0 = cur["clf"]["C"]
    refine = [float(c) for c in np.logspace(np.log10(c0) - 0.5, np.log10(c0) + 0.5, st.cvcfg["c_refine_points"])]
    refined = evaluate(st, "refined C grid", pre, feat, loss=cur["clf"]["loss"],
                       class_weight=cur["clf"]["class_weight"], c_values=refine)
    cur = adopt([cur, refined], st.sel, "refined C", decisions)
    winner = cur

    log("\n[6] Kernel test (fixed stratified training subsample)")
    kernel = kernel_test(st, pre, feat, winner["clf"]["C"])

    log("\n[7] Baselines on the locked features")
    base = baselines(st, pre, feat)
    ranked = sorted(((m, r) for m, r in base["models"].items() if not m.startswith("Dummy")),
                    key=lambda kv: -kv[1]["summary"]["selection_score"])
    best_baseline_name, best_baseline = ranked[0]
    log(f"  strongest baseline by selection score: {best_baseline_name} {best_baseline['params']}")

    log("\n[8] Stability: repeated CV on the locked LinearSVC and the strongest baseline")
    lin = st.svc(winner["clf"]["C"], winner["clf"]["loss"], winner["clf"]["class_weight"])
    stability = repeated_stability(st, pre, feat, {
        "LinearSVC (selected)": lin,
        f"{best_baseline_name} (strongest baseline)": baseline_estimator(best_baseline_name, best_baseline["params"],
                                                                         st.seed)})

    thresholds = oof_thresholds(winner["_oof"], st.y, st.src)
    log(f"\nOOF thresholds: {json.dumps(thresholds)}")

    # Convergence audit of the selected configuration
    conv_selected = winner["convergence_warnings_best_C"]
    conv_repeat = stability["models"]["LinearSVC (selected)"]["convergence_warnings"]

    cv_out = {
        "protocol": {"folds": f"StratifiedKFold(n_splits={st.cvcfg['n_splits']}, shuffle=True, "
                              f"random_state={st.seed}) on the 3-way source label",
                     "data": "training split only (n=4552); the test split is not read",
                     "std": "sample standard deviation over folds (ddof=1)",
                     "selection_rule": st.sel, "c_grid": st.c_grid,
                     "hard_ham_fp_pooled": "k of the 194 training hard_ham emails predicted spam across the 5 "
                                           "validation folds (each email validated once)",
                     "optimism_note": "hyper-parameters are chosen on the same CV folds that report them, so CV "
                                      "means are mildly optimistic; repeated CV with new fold seeds shows the "
                                      "dependence on one set of folds, and only the one-shot test evaluation is "
                                      "free of this optimism"},
        "standardisation": {"sparse_proof": proof, "runs": [strip(r) for r in std_runs]},
        "header_ablation": {"runs": [strip(r) for r in hdr_runs],
                            "inflation": {k: hdr_runs[1]["summary"][k]["mean"] - hdr_runs[0]["summary"][k]["mean"]
                                          for k in ("accuracy", "macro_f1", "pr_auc", "hard_ham_fpr", "fpr")},
                            "note": "with_selected_headers adds From / Reply-To / Content-Type only; never selected"},
        "preprocessing": {"stemming": [strip(r) for r in stem_runs], "stopwords": [strip(r) for r in stop_runs],
                          "stopword_cue_analysis": stop_analysis, "placeholders": [strip(r) for r in ph_runs]},
        "features": {"word_ngram": [strip(r) for r in ngram_runs], "word_tuning": [strip(r) for r in tune_runs],
                     "char_wb": [strip(r) for r in char_runs], "union": [strip(r) for r in union_runs],
                     "subject_weighting": [strip(r) for r in subj_runs],
                     "scaler_recheck": [strip(r) for r in rescale_runs]},
        "linear_svc": {"loss_class_weight": [strip(r) for r in svm_runs], "refined": strip(refined)},
        "kernel_test": kernel,
        "baselines": {"wall_seconds": base["wall_seconds"],
                      "models": {m: {k: v for k, v in r.items() if not k.startswith("_")}
                                 for m, r in base["models"].items()},
                      "strongest": {"model": best_baseline_name, "params": best_baseline["params"]}},
        "decisions": decisions,
        "selected": {"pre": pre, "feat": feat, "clf": winner["clf"], "summary": winner["summary"],
                     "feature_stats": winner["feature_stats"],
                     "convergence_warnings_cv": conv_selected, "convergence_warnings_repeated_cv": conv_repeat},
        "stability": stability,
        "thresholds_from_oof": thresholds,
        "wall_seconds_total": perf_counter() - t_start,
        "log": LOG,
    }
    if smoke_dir is not None:
        update_metrics("cv", cv_out, dest=smoke_dir / "metrics_smoke.json")
        figs = _figures(cv_out, smoke_dir)
        return cv_out
    update_metrics("cv", cv_out)
    figs = _figures(cv_out)
    log(f"\nDone in {cv_out['wall_seconds_total'] / 60:.1f} min. Figures: {[f.name for f in figs]}")
    log("Selected: " + json.dumps(cv_out["selected"]["pre"]) + " " + json.dumps(cv_out["selected"]["feat"]) + " "
        + json.dumps(cv_out["selected"]["clf"]))
    return cv_out


# ----------------------------------------------------------------------------- figures

def _figures(cv: dict[str, Any], fig_dir=None):
    import matplotlib.pyplot as plt
    plots.setup()
    fig_dir = fig_dir or path("figures_dir")
    out = []

    def bars(ax, rows, highlight=None, metric="macro_f1", xlabel="CV macro F1 (mean ± std over 5 folds)"):
        names = [r["name"] for r in rows][::-1]
        means = [r["summary"][metric]["mean"] for r in rows][::-1]
        stds = [r["summary"][metric]["std"] for r in rows][::-1]
        colors = [plots.SLOT[1] if (highlight and n == highlight) else plots.NEUTRAL for n in names]
        y = np.arange(len(rows))
        ax.barh(y, means, xerr=stds, color=colors, height=0.6, error_kw={"ecolor": plots.INK2, "elinewidth": 1,
                                                                         "capsize": 2})
        ax.set_yticks(y, names)
        lo = min(m - s for m, s in zip(means, stds))
        ax.set_xlim(max(0.0, lo - 0.01), 1.0)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        for yi, m, s in zip(y, means, stds):
            ax.annotate(f"{m:.4f}", (min(m + s, 1.0), yi), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=7, color=plots.INK2)

    # header ablation
    runs = cv["header_ablation"]["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.2))
    bars(axes[0], runs, highlight="header_mode=body_subject_only")
    hh = [r["summary"]["hard_ham_fp_pooled"] for r in runs][::-1]
    axes[1].barh(range(len(runs)), [h["k"] for h in hh], height=0.6,
                 color=[plots.NEUTRAL, plots.SLOT[1]])
    axes[1].set_yticks(range(len(runs)), ["", ""])
    axes[1].set_xlabel("hard_ham false positives (pooled over folds, of 194)")
    axes[1].grid(axis="y", visible=False)
    for i, h in enumerate(hh):
        axes[1].annotate(f"{h['k']}/{h['n']}", (h["k"], i), xytext=(3, 0), textcoords="offset points",
                         va="center", fontsize=7, color=plots.INK2)
    fig.suptitle("Header ablation (blue = primary benchmark; headers mode is a leakage check only)", x=0.01,
                 ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    out.append(plots.save(fig, fig_dir / "cv_header_ablation.png"))

    # standardisation vs sparsity
    std = cv["standardisation"]["runs"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    labels_ = [r["name"] for r in std]
    y = np.arange(len(std))[::-1]
    sel_name = next(d["chosen"] for d in cv["decisions"] if d["stage"].startswith("scaler (min_df"))
    colors = [plots.SLOT[1] if r["name"] == sel_name else plots.NEUTRAL for r in std]
    m = [r["summary"]["macro_f1"]["mean"] for r in std]
    s = [r["summary"]["macro_f1"]["std"] for r in std]
    axes[0].barh(y, m, xerr=s, color=colors, height=0.6, error_kw={"ecolor": plots.INK2, "elinewidth": 1, "capsize": 2})
    axes[0].set_xlim(max(0, min(np.array(m) - np.array(s)) - 0.01), 1.0)
    axes[0].set_xlabel("CV macro F1 (mean ± std)")
    axes[0].set_yticks(y, labels_)
    axes[1].barh(y, [r["summary"]["hard_ham_fp_pooled"]["k"] for r in std], color=colors, height=0.6)
    axes[1].set_xlabel("hard_ham false positives (of 194)")
    axes[2].barh(y, [r["summary"]["fit_seconds"]["mean"] for r in std], color=colors, height=0.6)
    axes[2].set_xlabel("Fit time per fold (s, vectorizer + SVM)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    for yi, r in zip(y, std):
        axes[1].annotate(f"{r['summary']['hard_ham_fp_pooled']['k']}", (r["summary"]["hard_ham_fp_pooled"]["k"], yi),
                         xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=plots.INK2)
        axes[2].annotate(f"C={r['clf']['C']:.3g}; {r['feature_stats']['n_features']['mean']:,.0f} feats",
                         (r["summary"]["fit_seconds"]["mean"], yi), xytext=(3, 0), textcoords="offset points",
                         va="center", fontsize=6.5, color=plots.INK2)
    axes[2].set_xlim(0, max(r["summary"]["fit_seconds"]["mean"] for r in std) * 2.2)
    proof = cv["standardisation"]["sparse_proof"]
    fig.suptitle(f"Scaling sparse TF-IDF (word 1-2 grams); dense float64 copy would need "
                 f"{proof['dense_float64_gib']:.1f} GiB vs {proof['csr_bytes'] / 2**20:.0f} MiB sparse",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    out.append(plots.save(fig, fig_dir / "cv_standardisation_sparsity.png"))

    # preprocessing ablation
    pp = cv["preprocessing"]
    rows = pp["stemming"] + pp["stopwords"] + pp["placeholders"]
    chosen = {d["chosen"] for d in cv["decisions"]}
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars(ax, rows)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() in chosen:
            lbl.set_fontweight("bold")
    ax.set_title("Preprocessing ablations (bold = kept by the selection rule)", loc="left")
    out.append(plots.save(fig, fig_dir / "cv_preprocessing_ablation.png"))

    # C regularisation curve for the selected configuration
    sel = cv["selected"]
    curve_src = next(r for r in cv["linear_svc"]["loss_class_weight"]
                     if r["clf"]["loss"] == sel["clf"]["loss"] and r["clf"]["class_weight"] == sel["clf"]["class_weight"])
    cs = np.array([p["C"] for p in curve_src["c_curve"]])
    cvm = np.array([p["macro_f1"]["mean"] for p in curve_src["c_curve"]])
    cvs = np.array([p["macro_f1"]["std"] for p in curve_src["c_curve"]])
    trm = np.array([p["train_macro_f1"]["mean"] for p in curve_src["c_curve"]])
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.semilogx(cs, trm, color=plots.SLOT[2], marker="o", markersize=4, label="Training folds (fit data)")
    ax.semilogx(cs, cvm, color=plots.SLOT[1], marker="o", markersize=4, label="Validation folds (CV)")
    ax.fill_between(cs, cvm - cvs, cvm + cvs, color=plots.SLOT[1], alpha=0.18, linewidth=0, label="CV ± 1 std")
    ax.axvline(sel["clf"]["C"], color=plots.AXIS, linewidth=1)
    lo = float(np.floor((min(cvm - cvs) - 0.005) * 100) / 100)
    ax.set_ylim(lo, 1.003)
    ax.annotate(f"selected C = {sel['clf']['C']:.3g}", (sel["clf"]["C"], lo + 0.15 * (1 - lo)), xytext=(4, 0),
                textcoords="offset points", fontsize=7.5, color=plots.INK2)
    ax.set_xlabel("C (log scale; larger = weaker regularisation)")
    ax.set_ylabel("Macro F1 (mean over 5 folds)")
    ax.set_title("LinearSVC regularisation curve, selected features", loc="left")
    ax.legend(loc="lower right")
    out.append(plots.save(fig, fig_dir / "cv_c_regularization_curve.png"))

    # model comparison
    rows = [{"name": "LinearSVC (selected)", "summary": sel["summary"]}]
    for mname, r in cv["baselines"]["models"].items():
        p = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r["params"].items())
        rows.append({"name": f"{mname} ({p})", "summary": r["summary"]})
    rows.sort(key=lambda r: -r["summary"]["macro_f1"]["mean"])
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4), sharey=True)
    nonzero = [r for r in rows if r["summary"]["macro_f1"]["mean"] > 0.6]
    bars(axes[0], nonzero, highlight="LinearSVC (selected)")
    bars(axes[1], nonzero, highlight="LinearSVC (selected)", metric="accuracy",
         xlabel="CV accuracy (mean ± std over 5 folds)")
    axes[1].set_xlim(axes[0].get_xlim())
    dummy = cv["baselines"]["models"]["Dummy(most_frequent)"]["summary"]
    fig.suptitle(f"Model comparison on identical folds and features (not shown: most-frequent dummy, "
                 f"accuracy {dummy['accuracy']['mean']:.3f}, macro F1 {dummy['macro_f1']['mean']:.3f})",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    out.append(plots.save(fig, fig_dir / "cv_model_comparison.png"))

    # feature engineering overview
    fe = cv["features"]
    rows = fe["word_ngram"] + [max(fe["word_tuning"], key=lambda r: r["summary"]["selection_score"])] + fe["char_wb"] \
        + [max(fe["union"], key=lambda r: r["summary"]["selection_score"])] + fe["subject_weighting"][1:]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    bars(ax, rows)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() in chosen:
            lbl.set_fontweight("bold")
    ax.set_title("Feature engineering (best of each tuning grid shown; bold = kept)", loc="left")
    out.append(plots.save(fig, fig_dir / "cv_feature_engineering.png"))
    return out


def rerun_subject_weighting() -> dict[str, Any]:
    """Re-run only the subject-weighting stage after the block-scaling fix.

    In the first full run the scaler was applied after the ColumnTransformer, so MaxAbsScaler
    rescaled the subject block back to max |x| = 1 and the weights 0.5 / 1 / 2 were inert
    (identical results). Scalers now sit inside each block. Unweighted configurations are
    mathematically unchanged (per-column scaling), which is verified here by reproducing the
    stored CV numbers of the selected configuration exactly before anything is replaced.
    """
    from spam_svm.results import load_metrics
    cfg = load_config()
    st = Study(cfg)
    cv = load_metrics()["cv"]
    sel = cv["selected"]
    pre, feat, clf = sel["pre"], sel["feat"], sel["clf"]
    log("Re-running the subject-weighting stage with per-block scaling")
    base = evaluate(st, "selected features (no subject vectorizer)", pre, feat,
                    loss=clf["loss"], class_weight=clf["class_weight"])
    stored = next(r for r in cv["features"]["subject_weighting"] if r["feat"].get("subject_weight") in (None, 0))
    for k in ("accuracy", "macro_f1", "pr_auc", "hard_ham_fpr"):
        if abs(base["summary"][k]["mean"] - stored["summary"][k]["mean"]) > 1e-12:
            raise SystemExit(f"per-block scaling changed the unweighted result for {k}: "
                             f"{base['summary'][k]['mean']} vs stored {stored['summary'][k]['mean']}")
    if base["clf"]["C"] != stored["clf"]["C"]:
        raise SystemExit("per-block scaling changed the chosen C of the unweighted configuration")
    log("  unweighted configuration reproduces the stored CV results exactly")
    runs = [base] + [evaluate(st, f"+ subject vectorizer weight={w}", pre, {**feat, "subject_weight": w},
                              loss=clf["loss"], class_weight=clf["class_weight"]) for w in (0.5, 1.0, 2.0)]
    decisions: list[dict] = []
    chosen = adopt(runs, st.sel, "subject weighting (re-run, per-block scaling)", decisions)
    cv["features"]["subject_weighting_first_run_inert"] = cv["features"]["subject_weighting"]
    cv["features"]["subject_weighting"] = [strip(r) for r in runs]
    cv["features"]["subject_weighting_note"] = (
        "First run: scaler applied after the union, so MaxAbsScaler cancelled the block weights (all three "
        "weights gave identical results). Re-run with the scaler inside each block; unweighted results "
        "reproduced exactly.")
    cv["decisions"] = [decisions[0] if d["stage"] == "subject weighting" else d for d in cv["decisions"]]
    cv["log"] = cv["log"] + LOG
    update_metrics("cv", cv)
    _figures(cv)
    if chosen is not base:
        raise SystemExit("A subject weight was adopted: the later stages (scaler re-check, LinearSVC deep dive, "
                         "kernel test, baselines, stability) must be re-run on the new features.")
    log("Subject weighting not adopted: the selected configuration and all later stages are unchanged.")
    return cv


def main() -> None:
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", type=Path, default=None,
                    help="code-path check on a 600-email training subsample; writes only into this directory")
    ap.add_argument("--rerun-subject-weighting", action="store_true",
                    help="re-run only the subject-weighting stage (after the per-block scaling fix)")
    args = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        if args.rerun_subject_weighting:
            rerun_subject_weighting()
        else:
            run(args.smoke)


if __name__ == "__main__":
    main()
