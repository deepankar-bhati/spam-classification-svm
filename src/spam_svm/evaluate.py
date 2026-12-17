"""Phase F: one-shot evaluation of the locked pipelines on the frozen test split.

Before anything is scored, the sorted test-ID SHA-256 is recomputed and must equal the
manifest's stored digest and the committed data/splits.json digest. The script refuses to
run a second time unless --force is given; every run is counted in metrics.json so a
re-run can never be hidden. Nothing here feeds back into model choice: thresholds come
from training out-of-fold scores, and the model files are loaded as saved by train.py.

Writes reports/metrics.json["test"] and the test-set figures.

Usage:  python -m spam_svm.evaluate [--force]
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (brier_score_loss, precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from spam_svm import plots
from spam_svm.audit import feature_category, is_posthoc, redact
from spam_svm.config import load_config, path
from spam_svm.data_loader import ids_sha256, load_split
from spam_svm.features import feature_names, labels, records_to_frame
from spam_svm.metrics import classification_metrics, confusion, mcnemar_exact, proportion, wilson_ci
from spam_svm.results import load_metrics, update_metrics
from spam_svm.train import MODEL_FILES

EXPECTED_PREFIX, EXPECTED_SUFFIX = "ce14c1c8", "0c298"
TARGET_ACCURACY = 0.985


def verify_frozen_test_split() -> dict[str, Any]:
    manifest = json.loads(path("manifest").read_text(encoding="utf-8"))["split"]
    splits = json.loads(path("splits").read_text(encoding="utf-8"))
    recomputed = ids_sha256(manifest["test_ids"])
    committed = ids_sha256([e["id"] for e in splits["emails"] if e["split"] == "test"])
    checks = {
        "recomputed_from_manifest_ids": recomputed,
        "stored_in_manifest": manifest["test_ids_sha256"],
        "recomputed_from_committed_splits_json": committed,
        "stored_in_splits_json": splits["test_ids_sha256"],
    }
    ok = len(set(checks.values())) == 1 and recomputed.startswith(EXPECTED_PREFIX) and recomputed.endswith(EXPECTED_SUFFIX)
    if not ok:
        raise SystemExit(f"Frozen test split verification FAILED: {checks}")
    return {**checks, "verified": True, "n_test_ids": len(manifest["test_ids"])}


def _scores(model, X) -> np.ndarray:
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]


def _subset_block(y, pred, scores, src, mask) -> dict[str, Any]:
    m = classification_metrics(y[mask], pred[mask], scores[mask], src[mask])
    m["accuracy_wilson95"] = list(wilson_ci(int(np.sum(pred[mask] == y[mask])), int(mask.sum())))
    m["confusion"] = confusion(y[mask], pred[mask])
    return m


# ----------------------------------------------------------------------------- forensics

_URL_N = re.compile(r"<URL>")
MARKETING = {"free", "offer", "save", "discount", "deal", "order", "price", "buy", "sale", "special",
             "click", "subscribe", "unsubscribe", "promotion", "win", "bonus", "limited"}


MAILING_FOOTER = {"unsubscribe", "newsletter", "subscription", "subscribe", "subscribed", "mailing"}


def bucket_tokens(rec) -> list[str]:
    """Unstemmed, placeholder-normalised tokens for bucketing (independent of the model's cleaning)."""
    from spam_svm.preprocessing import clean_tokens
    return clean_tokens(f"{rec.subject}\n{rec.body}")


def failure_bucket(rec, tokens: list[str] | None = None) -> str:
    """Abstract, content-free description of why a message is hard. First matching rule wins.

    `tokens` must be UNSTEMMED (see bucket_tokens): the lexicon checks below use whole words.
    """
    tokens = bucket_tokens(rec) if tokens is None else tokens
    n = len(tokens)
    body_tokens = len(rec.body.split())
    letters = re.sub(r"[^A-Za-z]", "", rec.body)
    non_ascii = sum(1 for ch in rec.body if ord(ch) > 127)
    if body_tokens == 0:
        return "subject-only (no body text)"
    if rec.has_html and body_tokens < 30:
        return "image-heavy or near-empty HTML"
    if non_ascii > 0.3 * max(len(rec.body), 1) or (len(letters) < 0.3 * max(len(rec.body), 1) and body_tokens > 20):
        return "non-English or encoded text"
    if n < 40:
        return "short message"
    if rec.has_html and MAILING_FOOTER & set(tokens):
        return "HTML newsletter / commercial mailing"
    urls = len(_URL_N.findall(" ".join(tokens)))
    if urls >= 5 or urls / max(n, 1) > 0.05:
        return "link-heavy"
    mk = sum(1 for t in tokens if t in MARKETING)
    if mk / max(n, 1) > 0.01 or mk >= 5:
        return "marketing wording (HTML)" if rec.has_html else "marketing wording (plain text)"
    if rec.has_html:
        return "other HTML"
    return "conversational plain text"


# ----------------------------------------------------------------------------- driver

def _dry_run_sample(n: int = 1139):
    """Stratified sample of TRAINING emails standing in for the test set (code-path check only)."""
    from sklearn.model_selection import train_test_split
    train = load_split("train")
    src = [r.source3 for r in train]
    keep, _ = train_test_split(np.arange(len(train)), train_size=n, stratify=src, random_state=0)
    return [train[i] for i in sorted(keep)]


def run(force: bool = False, dry_run_dir=None) -> dict[str, Any]:
    cfg = load_config()
    metrics = load_metrics()
    previous = metrics.get("test", {})
    runs_before = int(previous.get("evaluation_runs", 0))
    if previous and not force and dry_run_dir is None:
        raise SystemExit("The frozen test set has already been evaluated (reports/metrics.json['test']). "
                         "Re-running requires --force and is recorded.")

    verification = verify_frozen_test_split()          # BEFORE any test email is loaded or scored
    print(f"Frozen test split verified: {verification['stored_in_manifest']}")

    if dry_run_dir is not None:
        print("DRY RUN: a training-email sample stands in for the test set; nothing is written to reports/")
        test = _dry_run_sample()
    else:
        test = load_split("test")
    X = records_to_frame(test)
    ids, y, src = labels(test)
    models = {k: joblib.load(path("models_dir") / f) for k, f in MODEL_FILES.items()}
    final, baseline, calibrated = models["final"], models["baseline"], models["calibrated"]

    s_final = _scores(final, X)
    p_final = final.predict(X)
    s_base = _scores(baseline, X)
    p_base = baseline.predict(X)
    prob_cal = calibrated.predict_proba(X)[:, 1]
    assert np.array_equal(p_final, (s_final > 0).astype(int)), "LinearSVC predict must equal decision > 0"

    # 1. overall
    overall = classification_metrics(y, p_final, s_final, src)
    k_correct = int(np.sum(p_final == y))
    overall["accuracy_detail"] = proportion(k_correct, len(y))
    p, r, f, _ = precision_recall_fscore_support(y, p_final, average="macro", zero_division=0)
    overall.update({"macro_precision": float(p), "macro_recall": float(r), "confusion": confusion(y, p_final),
                    "score_source": "LinearSVC.decision_function (signed distance to the hyperplane, "
                                    "scaled by ||w||); LinearSVC has no predict_proba because the hinge loss "
                                    "does not model probabilities. ROC-AUC and PR-AUC only need a ranking."})
    calib = {"method": "CalibratedClassifierCV(method='sigmoid', cv=the 5 training CV folds); reporting only",
             "brier_score": float(brier_score_loss(y, prob_cal)),
             "brier_score_uninformed_prior": float(brier_score_loss(y, np.full(len(y), y.mean()))),
             "accuracy_at_0.5": float(np.mean((prob_cal >= 0.5).astype(int) == y))}
    frac_pos, mean_pred = calibration_curve(y, prob_cal, n_bins=10, strategy="uniform")
    calib["reliability_curve"] = {"mean_predicted": mean_pred, "fraction_spam": frac_pos}

    # 2. subsets (same frozen predictions)
    eh_spam = src != "hard_ham"
    subsets = {
        "full": _subset_block(y, p_final, s_final, src, np.ones(len(y), bool)),
        "easy_ham_plus_spam": _subset_block(y, p_final, s_final, src, eh_spam),
        "hard_ham_fpr": proportion(int(np.sum(p_final[src == "hard_ham"] == 1)), int(np.sum(src == "hard_ham"))),
        "easy_ham_fpr": proportion(int(np.sum(p_final[src == "easy_ham"] == 1)), int(np.sum(src == "easy_ham"))),
        "spam_recall": proportion(int(np.sum(p_final[src == "spam"] == 1)), int(np.sum(src == "spam"))),
        "hard_ham_confusion": {"tn": int(np.sum(p_final[src == "hard_ham"] == 0)),
                               "fp": int(np.sum(p_final[src == "hard_ham"] == 1))},
    }

    # 3. McNemar vs strongest baseline
    base_name = cfg["baseline_model"]["model"]
    baseline_metrics = classification_metrics(y, p_base, s_base, src)
    baseline_metrics["accuracy_detail"] = proportion(int(np.sum(p_base == y)), len(y))
    mcn = {"model_a": "LinearSVC (final)", "model_b": f"{base_name} (strongest CV baseline)",
           **mcnemar_exact(y, p_final, p_base)}

    # 5. coefficient audit
    stemmer = cfg["model"]["pre"].get("stemmer", "none")
    feats = final.named_steps["features"]
    names = feature_names(feats)
    w = final.named_steps["clf"].coef_.ravel()
    order = np.argsort(w)

    def term(i):
        kind, _, text = names[i].partition("__")
        shown, masked = redact(text, "char" if kind == "char" else "word", stemmer)
        cat = feature_category(names[i], stemmer, posthoc=True)
        return {"feature": f"{kind}:{shown}", "weight": float(w[i]), "artifact": cat,
                "artifact_source": None if cat is None else ("post hoc" if is_posthoc(cat) else "a priori"),
                "redacted": masked}

    top_spam = [term(i) for i in order[::-1][:30]]
    top_ham = [term(i) for i in order[:30]]
    cats = np.array([feature_category(n, stemmer, posthoc=True) or "" for n in names])
    Xt = feats.transform(final.named_steps["clean"].transform(X))
    contrib = Xt.multiply(w).tocsr()                           # per-email, per-feature contribution w_j x_ij
    abs_all = np.asarray(abs(contrib).sum(axis=1)).ravel()
    b0 = float(final.named_steps["clf"].intercept_[0])

    def signal(flagged: np.ndarray, label: str) -> dict[str, Any]:
        abs_flag = np.asarray(abs(contrib[:, flagged]).sum(axis=1)).ravel()
        share = np.divide(abs_flag, abs_all, out=np.zeros_like(abs_all), where=abs_all > 0)
        s_noflag = np.asarray(contrib[:, ~flagged].sum(axis=1)).ravel() + b0
        p_noflag = (s_noflag > 0).astype(int)
        return {"lexicon": label, "n_flagged_features": int(flagged.sum()),
                "abs_weight_share": float(np.abs(w[flagged]).sum() / np.abs(w).sum()),
                "decision_signal_share_mean_per_email": float(share.mean()),
                "decision_signal_share_by_class": {c: float(share[src == c].mean())
                                                   for c in ("easy_ham", "hard_ham", "spam")},
                "diagnostic_zero_flagged_weights": {
                    "accuracy": float(np.mean(p_noflag == y)),
                    "predictions_changed": int(np.sum(p_noflag != p_final)),
                    "hard_ham_fp": int(np.sum(p_noflag[src == "hard_ham"] == 1)),
                    "easy_ham_fp": int(np.sum(p_noflag[src == "easy_ham"] == 1)),
                    "spam_recall": float(np.mean(p_noflag[src == "spam"] == 1))}}

    apriori_mask = np.array([c != "" and not is_posthoc(c) for c in cats])
    by_cat = {cat: float(np.asarray(abs(contrib[:, cats == cat]).sum()).item() / abs_all.sum())
              for cat in sorted(set(cats) - {""})}
    coef_audit = {
        "top_spam_terms": top_spam, "top_ham_terms": top_ham, "n_features": int(len(names)),
        "a_priori": signal(apriori_mask, "config artifact_lexicon (fixed before training)"),
        "a_priori_plus_post_hoc": signal(cats != "", "artifact_lexicon + artifact_lexicon_posthoc (added after "
                                                     "inspecting training-fit coefficients, before test scoring)"),
        "decision_signal_share_by_category": by_cat,
        "top30_flagged_counts": {"spam": sum(t["artifact"] is not None for t in top_spam),
                                 "ham": sum(t["artifact"] is not None for t in top_ham)},
        "diagnostic_note": "zero_flagged_weights is a post-hoc diagnostic only (the model is not changed or "
                           "re-selected): flagged features' contributions removed, intercept kept",
        "redaction": "tokens the training text uses >= 90% as capitalised proper nouns are shown as [name]",
    }

    # 6. forensics (no text: IDs are corpus file names, buckets are abstract)
    by_id = {r.id: r for r in test}
    forensics = build_forensics(ids, y, src, p_final, s_final, by_id)

    # 6b. thresholds chosen on training OOF scores, applied once here
    oof_t = metrics["cv"]["thresholds_from_oof"]
    thresholds = {}
    for key, v in oof_t.items():
        t = v["threshold"]
        pr = (s_final > t).astype(int)
        thresholds[key] = {"threshold": t, "chosen_on": "training out-of-fold scores",
                           "test_spam_recall": proportion(int(np.sum(pr[y == 1] == 1)), int(np.sum(y == 1))),
                           "test_ham_fpr": proportion(int(np.sum(pr[y == 0] == 1)), int(np.sum(y == 0))),
                           "test_easy_ham_fpr": proportion(int(np.sum(pr[src == 'easy_ham'] == 1)), int(np.sum(src == 'easy_ham'))),
                           "test_hard_ham_fpr": proportion(int(np.sum(pr[src == 'hard_ham'] == 1)), int(np.sum(src == 'hard_ham'))),
                           "test_accuracy": float(np.mean(pr == y))}

    # 7. efficiency
    fm = metrics["final_model"]["models"]["final"]
    single = []
    for i in range(min(200, len(X))):
        row = X.iloc[[i]]
        t0 = perf_counter()
        final.predict(row)
        single.append(perf_counter() - t0)
    t0 = perf_counter()
    final.predict(X)
    batch = perf_counter() - t0
    efficiency = {"fit_seconds_full_training": fm["fit_seconds"], "n_features": fm["n_features"],
                  "vocabulary_size_by_vectorizer": fm["vocabulary_size_by_vectorizer"],
                  "train_matrix_nnz": fm["train_matrix_nnz"], "train_matrix_density": fm["train_matrix_density"],
                  "test_matrix_nnz": int(Xt.nnz), "test_matrix_density": float(Xt.nnz / (Xt.shape[0] * Xt.shape[1])),
                  "model_bytes": fm["bytes"],
                  "single_email_latency_ms": {"median": float(np.median(single) * 1000),
                                              "p95": float(np.percentile(single, 95) * 1000), "n": len(single)},
                  "batch": {"n": int(len(X)), "seconds": batch, "ms_per_email": batch / len(X) * 1000,
                            "emails_per_second": len(X) / batch},
                  "note": "wall-clock on the machine that ran evaluate.py; full pipeline from raw subject/body text"}

    # 4. CV-claim audit
    cv = metrics["cv"]
    rep = cv["stability"]["models"]["LinearSVC (selected)"]["summary"]
    acc = overall["accuracy"]
    lo, hi = overall["accuracy_detail"]["wilson95"]
    sel_pre, sel_feat = cfg["model"]["pre"], cfg["model"]["feat"]
    stem_runs = {r["pre"]["stemmer"]: r["summary"] for r in cv["preprocessing"]["stemming"]}
    std_runs = {(r["feat"]["scaler"], r["feat"]["word"]["min_df"]): r["summary"] for r in cv["standardisation"]["runs"]}
    errors_by_src = {c: int(np.sum((p_final != y) & (src == c))) for c in ("easy_ham", "hard_ham", "spam")}
    empty_err = int(sum(1 for i in np.where(p_final != y)[0] if not by_id[ids[i]].body.strip()))
    audit = {
        "linear_svm_classifier": {"claim": "Linear SVM classifier",
                                  "verdict": "PASS" if type(final.named_steps["clf"]).__name__ == "LinearSVC" else "FAIL",
                                  "evidence": f"final estimator = {type(final.named_steps['clf']).__name__}"
                                              f"({cfg['model']['clf']})"},
        "test_size": {"claim": "Test set of at least 1,000 emails", "verdict": "PASS" if len(y) >= 1000 else "FAIL",
                      "evidence": f"{len(y)} frozen test emails"},
        "standardisation": {"claim": "Standardisation of features",
                            "in_final_model": sel_feat.get("scaler", "none") != "none",
                            "verdict": "PASS" if sel_feat.get("scaler", "none") != "none" else
                            "NOT IN FINAL MODEL (implemented and evaluated; CV did not justify it)",
                            "evidence": {f"{k[0]}, min_df={k[1]}": {"macro_f1": v["macro_f1"], "hard_ham_fp": v["hard_ham_fp_pooled"]}
                                         for k, v in std_runs.items()},
                            "note": "StandardScaler(with_mean=True) cannot be used on sparse TF-IDF at all: "
                                    + str(cv["standardisation"]["sparse_proof"]["with_mean_true_error"])},
        "stemming": {"claim": "Stemming", "in_final_model": sel_pre.get("stemmer", "none") != "none",
                     "verdict": "PASS" if sel_pre.get("stemmer", "none") != "none" else
                     "NOT IN FINAL MODEL (implemented and evaluated; CV did not justify it)",
                     "evidence": {k: {"macro_f1": v["macro_f1"], "selection_score": v["selection_score"]}
                                  for k, v in stem_runs.items()}},
        "feature_extraction": {"claim": "TF-IDF feature extraction", "verdict": "PASS",
                               "evidence": f"final features: {sel_feat}"},
        "accuracy_98_5": {
            "claim": "98.5% accuracy", "test_accuracy": acc, "delta_vs_claim": acc - TARGET_ACCURACY,
            "wilson95": [lo, hi], "claim_inside_wilson95": bool(lo <= TARGET_ACCURACY <= hi),
            "verdict": ("PASS" if acc >= TARGET_ACCURACY else
                        "NOT MET on the frozen test set (claim inside the 95% CI)" if lo <= TARGET_ACCURACY <= hi else
                        "NOT MET (claim outside the 95% CI)"),
            "cv_5fold_mean_std": cv["selected"]["summary"]["accuracy"],
            "repeated_cv_mean_std": rep["accuracy"],
            "diagnosis_inputs": {
                "errors_by_source": errors_by_src,
                "easy_ham_plus_spam_accuracy": subsets["easy_ham_plus_spam"]["accuracy"],
                "hard_ham_fp": subsets["hard_ham_fpr"],
                "errors_on_subject_only_emails": empty_err,
                "header_ablation_cv_accuracy_gain": cv["header_ablation"]["inflation"]["accuracy"],
                "near_duplicates_removed_before_split": 355},
        },
    }

    runs = runs_before + 1
    out = {
        "evaluation_runs": runs,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verification": verification,
        "n_test": int(len(y)), "test_by_source3": {c: int(np.sum(src == c)) for c in ("easy_ham", "hard_ham", "spam")},
        "overall": overall, "calibration": calib, "subsets": subsets,
        "baseline": {"model": base_name, "params": cfg["baseline_model"]["params"], "metrics": baseline_metrics},
        "mcnemar": mcn, "cv_claim_audit": audit, "coefficient_audit": coef_audit,
        "forensics": forensics, "thresholds": thresholds, "efficiency": efficiency,
    }
    curves = {"roc_final": roc_curve(y, s_final), "roc_base": roc_curve(y, s_base),
              "pr_final": precision_recall_curve(y, s_final), "pr_base": precision_recall_curve(y, s_base)}
    fig_dir = dry_run_dir if dry_run_dir is not None else path("figures_dir")
    out["figures"] = [f.name for f in _figures(out, curves, s_final, y, src, w, names, stemmer, base_name, fig_dir,
                                               prob=prob_cal)]
    if dry_run_dir is not None:
        out["evaluation_runs"] = runs_before
        out["DRY_RUN"] = "training sample, not the test set"
        update_metrics("test", out, dest=dry_run_dir / "metrics_dry.json")
        print(f"dry run ok; accuracy on (in-sample) training sample {overall['accuracy']:.4f}")
        return out
    out["figure_check"] = check_figures()
    update_metrics("test", out)
    print(json.dumps({"accuracy": acc, "wilson95": [lo, hi], "macro_f1": overall["macro_f1"],
                      "hard_ham_fp": subsets["hard_ham_fpr"], "easy_ham_fp": subsets["easy_ham_fpr"],
                      "spam_recall": subsets["spam_recall"], "mcnemar": mcn,
                      "baseline_accuracy": baseline_metrics["accuracy"], "evaluation_runs": runs}, indent=1))
    return out


def build_forensics(ids, y, src, pred, scores, by_id) -> dict[str, Any]:
    def item(i):
        rec = by_id[ids[i]]
        toks = bucket_tokens(rec)
        return {"id": str(ids[i]), "source3": str(src[i]), "score": float(scores[i]),
                "bucket": failure_bucket(rec, toks), "n_tokens": len(toks), "has_html": bool(rec.has_html)}

    fp_idx = np.where((pred == 1) & (y == 0))[0]
    fn_idx = np.where((pred == 0) & (y == 1))[0]
    fps = [item(i) for i in fp_idx[np.argsort(-scores[fp_idx])]]
    fns = [item(i) for i in fn_idx[np.argsort(scores[fn_idx])]]
    hard_fp = [f for f in fps if f["source3"] == "hard_ham"]
    return {
        "all_false_positives": fps, "all_false_negatives": fns, "hard_ham_false_positives": hard_fp,
        "bucket_counts": {"false_positives": _count([f["bucket"] for f in fps]),
                          "false_negatives": _count([f["bucket"] for f in fns]),
                          "hard_ham_false_positives": _count([h["bucket"] for h in hard_fp])},
        "note": "IDs are corpus file names (message number + maintainer hash). No subject, body, address or "
                "URL is stored; buckets come from rule-based structural features on unstemmed tokens "
                "(failure_bucket); n_tokens counts unstemmed cleaned tokens of subject + body.",
    }


def refresh_descriptive(reason: str) -> dict[str, Any]:
    """Recompute ONLY descriptive outputs (forensics buckets, calibration bin counts, figures)
    from the same saved models.

    Every test prediction and score must be bit-identical to the stored evaluation, which is
    checked first; no metric is recomputed and the evaluation-run counter is not changed.
    Each refresh is logged with its reason under test["descriptive_revisions"].
    """
    cfg = load_config()
    metrics = load_metrics()
    t = metrics.get("test")
    if not t:
        raise SystemExit("no stored test evaluation to refresh")
    verify_frozen_test_split()
    test = load_split("test")
    X = records_to_frame(test)
    ids, y, src = labels(test)
    models = {k: joblib.load(path("models_dir") / f) for k, f in MODEL_FILES.items()}
    final = models["final"]
    s = final.decision_function(X)
    p = final.predict(X)
    stored = {f["id"]: f["score"] for f in t["forensics"]["all_false_positives"] + t["forensics"]["all_false_negatives"]}
    now = {str(ids[i]): float(s[i]) for i in np.where(p != y)[0]}
    same = (stored == now and float(np.mean(p == y)) == t["overall"]["accuracy"]
            and float(roc_auc_score(y, s)) == t["overall"]["roc_auc"])
    s_base = _scores(models["baseline"], X)
    prob = models["calibrated"].predict_proba(X)[:, 1]
    same = same and float(brier_score_loss(y, prob)) == t["calibration"]["brier_score"]
    if not same:
        raise SystemExit("saved models no longer reproduce the stored test results; refusing to refresh")

    t["forensics"] = build_forensics(ids, y, src, p, s, {r.id: r for r in test})
    edges = np.linspace(0, 1, 11)
    counts = np.histogram(prob, bins=edges)[0]
    t["calibration"]["reliability_curve"]["bin_edges"] = edges
    t["calibration"]["reliability_curve"]["bin_counts_all_bins"] = counts
    w = final.named_steps["clf"].coef_.ravel()
    names = feature_names(final.named_steps["features"])
    curves = {"roc_final": roc_curve(y, s), "roc_base": roc_curve(y, s_base),
              "pr_final": precision_recall_curve(y, s), "pr_base": precision_recall_curve(y, s_base)}
    t["figures"] = [f.name for f in _figures(t, curves, s, y, src, w, names, cfg["model"]["pre"].get("stemmer", "none"),
                                             cfg["baseline_model"]["model"], path("figures_dir"), prob=prob)]
    t["figure_check"] = check_figures()
    t.setdefault("descriptive_revisions", []).append({
        "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reason": reason,
        "verified_identical": ["all test predictions", "error-set decision scores", "accuracy", "ROC-AUC",
                               "calibrated Brier score"]})
    update_metrics("test", t)
    print(json.dumps(t["forensics"]["bucket_counts"], indent=1))
    return t


def _count(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


# ----------------------------------------------------------------------------- figures

EXPECTED_FIGURES = {  # name -> minimum (width, height) in pixels at 300 DPI
    "eda_class_balance.png": (1200, 500), "eda_length_distributions.png": (1800, 700),
    "eda_zipf.png": (1200, 800), "eda_text_properties.png": (1800, 900),
    "eda_top_unigrams.png": (2500, 1500), "eda_top_bigrams.png": (2500, 1500),
    "cv_header_ablation.png": (1800, 500), "cv_standardisation_sparsity.png": (2500, 700),
    "cv_preprocessing_ablation.png": (1500, 700), "cv_c_regularization_curve.png": (1500, 800),
    "cv_model_comparison.png": (2500, 800), "cv_feature_engineering.png": (1500, 800),
    "test_confusion_matrices.png": (2000, 600), "test_roc_pr_curves.png": (2000, 800),
    "test_calibration_curve.png": (1200, 900), "test_threshold_tradeoff.png": (1500, 800),
    "test_svm_top_weights.png": (2000, 1500),
}


def check_figures() -> dict[str, Any]:
    from PIL import Image
    out, ok = {}, True
    for name, (mw, mh) in EXPECTED_FIGURES.items():
        p = path("figures_dir") / name
        if not p.exists():
            out[name] = {"exists": False}
            ok = False
            continue
        with Image.open(p) as im:
            w, h = im.size
            dpi = im.info.get("dpi", (None, None))[0]
        good = p.stat().st_size > 10_000 and w >= mw and h >= mh
        ok &= good
        out[name] = {"exists": True, "bytes": p.stat().st_size, "width": w, "height": h,
                     "dpi": round(dpi) if dpi else None, "meets_minimum": good}
    return {"all_ok": bool(ok), "figures": out}


def _figures(out, curves, s, y, src, w, names, stemmer, base_name, d, prob=None):
    import matplotlib.pyplot as plt
    plots.setup()
    files = []

    # confusion matrices: overall, easy_ham+spam, hard_ham only
    panels = [("All test emails", out["subsets"]["full"]["confusion"], out["n_test"]),
              ("easy_ham + spam", out["subsets"]["easy_ham_plus_spam"]["confusion"],
               out["subsets"]["easy_ham_plus_spam"]["n"])]
    hh = out["subsets"]["hard_ham_confusion"]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.0), gridspec_kw={"width_ratios": [1, 1, 0.62]})
    for ax, (title, c, n) in zip(axes[:2], panels):
        M = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(M, cmap="Blues", vmin=0, vmax=M.max() * 1.6)
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=10, color=plots.INK)
        ax.set_xticks([0, 1], ["ham", "spam"])
        ax.set_yticks([0, 1], ["ham", "spam"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{title} (n={n:,})", loc="left")
        ax.grid(False)
    ax = axes[2]
    M = np.array([[hh["tn"], hh["fp"]]])
    ax.imshow(M, cmap="Blues", vmin=0, vmax=M.max() * 1.6)
    for j, v in enumerate(M[0]):
        ax.text(j, 0, f"{v:,}", ha="center", va="center", fontsize=10, color=plots.INK)
    ax.set_xticks([0, 1], ["ham", "spam"])
    ax.set_yticks([0], ["hard_ham"])
    ax.set_xlabel("Predicted")
    ax.set_title(f"hard_ham only (n={hh['tn'] + hh['fp']})", loc="left")
    ax.grid(False)
    fig.tight_layout()
    files.append(plots.save(fig, d / "test_confusion_matrices.png"))

    # ROC & PR
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    fpr, tpr, _ = curves["roc_final"]
    bfpr, btpr, _ = curves["roc_base"]
    axes[0].plot(fpr, tpr, color=plots.SLOT[1], label=f"LinearSVC (AUC {out['overall']['roc_auc']:.4f})")
    axes[0].plot(bfpr, btpr, color=plots.SLOT[2], linewidth=1.5,
                 label=f"{base_name} (AUC {out['baseline']['metrics']['roc_auc']:.4f})")
    axes[0].set_xlabel("False positive rate (ham flagged as spam)")
    axes[0].set_ylabel("True positive rate (spam recall)")
    axes[0].set_title(f"ROC, frozen test set (n={out['n_test']:,})", loc="left")
    axes[0].legend(loc="lower right")
    axes[0].set_xlim(-0.01, 1)
    ins = axes[0].inset_axes([0.42, 0.32, 0.52, 0.38])
    ins.plot(fpr, tpr, color=plots.SLOT[1])
    ins.plot(bfpr, btpr, color=plots.SLOT[2], linewidth=1.5)
    ins.set_xlim(0, 0.05)
    ins.set_ylim(0.85, 1.0)
    ins.tick_params(labelsize=6)
    ins.set_title("FPR 0-5%", fontsize=7, loc="left")
    prec, rec, _ = curves["pr_final"]
    bprec, brec, _ = curves["pr_base"]
    axes[1].plot(rec, prec, color=plots.SLOT[1], label=f"LinearSVC (AP {out['overall']['pr_auc']:.4f})")
    axes[1].plot(brec, bprec, color=plots.SLOT[2], linewidth=1.5,
                 label=f"{base_name} (AP {out['baseline']['metrics']['pr_auc']:.4f})")
    axes[1].set_xlabel("Recall (spam)")
    axes[1].set_ylabel("Precision (spam)")
    axes[1].set_title("Precision-recall, frozen test set", loc="left")
    axes[1].set_ylim(0.5, 1.01)
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    files.append(plots.save(fig, d / "test_roc_pr_curves.png"))

    # calibration
    rc = out["calibration"]["reliability_curve"]
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.plot([0, 1], [0, 1], color=plots.AXIS, linewidth=1, label="Perfect calibration")
    ax.plot(rc["mean_predicted"], rc["fraction_spam"], color=plots.SLOT[1], marker="o", markersize=5,
            label=f"Sigmoid-calibrated LinearSVC (Brier {out['calibration']['brier_score']:.4f})")
    if prob is not None:
        counts = np.histogram(prob, bins=np.linspace(0, 1, 11))[0]
        nz = counts[counts > 0]
        if len(nz) == len(rc["mean_predicted"]):
            for xv, yv, n in zip(rc["mean_predicted"], rc["fraction_spam"], nz):
                ax.annotate(f"n={n}", (xv, yv), xytext=(5, -9), textcoords="offset points", fontsize=6.5,
                            color=plots.INK2)
    ax.set_xlabel("Mean predicted P(spam) in bin")
    ax.set_ylabel("Observed fraction spam in bin")
    ax.set_title(f"Reliability, frozen test set (n={out['n_test']:,}, 10 bins)", loc="left")
    ax.set_xlim(-0.03, 1.08)
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="lower right")
    files.append(plots.save(fig, d / "test_calibration_curve.png"))

    # threshold trade-off
    ts = np.quantile(s, np.linspace(0, 1, 400))
    rec_ = [np.mean(s[y == 1] > t) for t in ts]
    eh = [np.mean(s[src == "easy_ham"] > t) for t in ts]
    hhf = [np.mean(s[src == "hard_ham"] > t) for t in ts]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(np.array(eh) * 100, np.array(rec_) * 100, color=plots.SLOT[1], label="vs easy_ham FPR")
    ax.plot(np.array(hhf) * 100, np.array(rec_) * 100, color=plots.SLOT[3], label="vs hard_ham FPR")
    for key, v in out["thresholds"].items():
        x1 = v["test_easy_ham_fpr"]["rate"] * 100
        yv = v["test_spam_recall"]["rate"] * 100
        ax.plot([x1], [yv], marker="o", markersize=6, color=plots.SLOT[1], markeredgecolor="white")
        x2 = v["test_hard_ham_fpr"]["rate"] * 100
        ax.plot([x2], [yv], marker="o", markersize=6, color=plots.SLOT[3], markeredgecolor="white")
        lab = {"default": "t=0 (default)", "ham_fpr_le_0.01": "t for OOF ham FPR≤1%",
               "ham_fpr_le_0.005": "t for OOF ham FPR≤0.5%"}.get(key, key)
        ax.annotate(f"{lab}: recall {yv:.1f}%", (x2, yv), xytext=(8, -3),
                    textcoords="offset points", fontsize=6.5, color=plots.INK2)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 100)
    ax.set_ylim(80, 100.5)
    ax.set_xlabel("False positive rate (%; symlog scale)")
    ax.set_ylabel("Spam recall (%)")
    ax.set_title("Threshold trade-off on decision_function, frozen test set", loc="left")
    ax.legend(loc="lower right")
    files.append(plots.save(fig, d / "test_threshold_tradeoff.png"))

    # top +-25 weights
    order = np.argsort(w)
    top = list(order[::-1][:25]) + list(order[:25][::-1])
    one_kind = len({n.partition("__")[0] for n in names}) == 1
    lab, vals, cols = [], [], []
    for i in top:
        kind, _, text = names[i].partition("__")
        shown, _ = redact(text, "char" if kind == "char" else "word", stemmer)
        cat = feature_category(names[i], stemmer, posthoc=True)
        flag = "" if not cat else (" ‡" if is_posthoc(cat) else " †")
        lab.append(f"{shown}{flag}" if one_kind else f"{kind}: {shown}{flag}")
        vals.append(w[i])
        cols.append(plots.CLASS_COLOR["spam"] if w[i] > 0 else plots.CLASS_COLOR["easy_ham"])
    fig, ax = plt.subplots(figsize=(7.0, 9.0))
    yy = np.arange(len(top))[::-1]
    ax.barh(yy, vals, color=cols, height=0.7)
    ax.set_yticks(yy, [f"'{l}'" if l.startswith("char") else l for l in lab], fontsize=6.5)
    ax.axvline(0, color=plots.AXIS, linewidth=0.8)
    ax.set_xlabel("LinearSVC weight (positive = pushes toward spam)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Top 25 spam (orange) and ham (blue) weights of the final model"
                 + (" (word 1-2-gram features, Porter-stemmed)" if one_kind else ""), loc="left")
    fig.text(0.01, -0.02, "† = corpus-provenance token, a-priori lexicon. ‡ = provenance token found by inspecting the "
             "training-fit weights\n(news-feed template, ISO-timestamp letters). [name] = proper-noun token masked "
             "for privacy.", fontsize=7, color=plots.INK2)
    files.append(plots.save(fig, d / "test_svm_top_weights.png"))
    return files


def main() -> None:
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-evaluate (the run counter in metrics.json increments)")
    ap.add_argument("--dry-run", type=Path, default=None,
                    help="code-path check on a TRAINING sample; writes only into this directory")
    ap.add_argument("--refresh-descriptive", metavar="REASON", default=None,
                    help="recompute only forensics buckets / calibration bin counts / figures, after verifying "
                         "the saved models reproduce the stored test results exactly; REASON is logged")
    args = ap.parse_args()
    if args.refresh_descriptive:
        refresh_descriptive(args.refresh_descriptive)
        return
    run(args.force, args.dry_run)


if __name__ == "__main__":
    main()
