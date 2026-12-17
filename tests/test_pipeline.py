"""Leakage, statelessness, CV-engine equivalence, determinism and model round-trip."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from conftest import requires_model, requires_processed
from spam_svm.config import load_config, path
from spam_svm.cv import make_folds, run_cv
from spam_svm.features import TextCleaner, build_features, build_pipeline
from spam_svm.preprocessing import clean_tokens

HAM = ["Re: build failure on the nightly tree", "Meeting notes for the kernel patch review",
       "Can you check the config file I sent yesterday", "Release candidate tagged in CVS this morning",
       "Thanks for the bug report, fixed in the next version", "Lunch on Thursday to discuss the roadmap"]
SPAM = ["Earn money fast from home, click here now", "Limited time offer: free vacation, order today",
        "Lowest mortgage rates guaranteed, apply now", "You have been selected for a cash prize, claim now",
        "Cheap meds online, no prescription, buy now", "Make $5000 a week, 100% free to join, act now"]


def synthetic(n_per_class: int = 30, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    rows, y, src = [], [], []
    for label, pool in ((0, HAM), (1, SPAM)):
        for i in range(n_per_class):
            a, b = rng.choice(len(pool), 2, replace=False)
            rows.append({"subject": pool[a], "body": f"{pool[b]}. Item {i} number {rng.randint(1000)}.",
                         "headers": "From: someone@example.com\nReply-To: \nContent-Type: text/plain"})
            y.append(label)
            src.append("spam" if label else ("hard_ham" if i % 5 == 0 else "easy_ham"))
    return pd.DataFrame(rows), np.array(y), np.array(src)


FEAT = {"word": {"ngram": [1, 2], "min_df": 1, "max_df": 1.0, "sublinear_tf": True}, "char": None,
        "subject_weight": None, "scaler": "none"}
PRE = {"header_mode": "body_subject_only", "placeholders": True, "stopwords": "none", "stemmer": "none",
       "strip_html_residue": True}


# ----------------------------------------------------------------------------- cleaning

def test_placeholders_and_tokenisation():
    toks = clean_tokens("Visit http://deals.example.com/a?b=12 or mail me@example.org, call 555-1234 NOW!")
    assert "<URL>" in toks and "<EMAIL>" in toks and "<NUM>" in toks and "!" in toks
    assert "now" in toks and "12" not in toks and "example" not in toks
    raw = clean_tokens("Visit http://deals.example.com now", placeholders=False)
    assert "<URL>" not in raw and "deals" in raw


def test_angle_bracket_address_becomes_placeholder_not_stripped_tag():
    toks = clean_tokens("From: Bob Smith <bob@example.com> wrote:")
    assert "<EMAIL>" in toks and "wrote" in toks
    # a URL inside a real tag is removed with the tag; the visible link text stays
    assert clean_tokens('<a href="http://x.example.com/p">link text</a>') == ["link", "text"]


def test_stopwords_and_stemming_options():
    assert "the" not in clean_tokens("the running dogs", stopwords="sklearn_english")
    assert clean_tokens("running dogs", stemmer="porter") == ["run", "dog"]
    assert clean_tokens("running dogs", stemmer="snowball") == ["run", "dog"]
    assert clean_tokens("http://x.example.com running", stemmer="porter") == ["<URL>", "run"]
    with pytest.raises(ValueError):
        clean_tokens("x", stemmer="lancaster")


def test_residual_html_is_stripped():
    toks = clean_tokens("<font color=red>Big</font> <b>sale</b> &amp; more")
    assert toks == ["big", "sale", "more"]


def test_header_mode_controls_header_tokens():
    X = pd.DataFrame([{"subject": "hello", "body": "body text", "headers": "From: Alice <alice@example.com>"}])
    plain = TextCleaner(header_mode="body_subject_only").fit_transform(X)["text_words"][0]
    with_h = TextCleaner(header_mode="with_selected_headers").fit_transform(X)["text_words"][0]
    assert "from" not in plain.split() and "alice" not in plain.split()
    assert "from" in with_h.split() and "<EMAIL>" in with_h.split()


def test_text_cleaner_is_stateless():
    X, _, _ = synthetic()
    A, B = X.iloc[:20], X.iloc[20:]
    fitted = TextCleaner().fit(A)
    assert not [k for k in vars(fitted) if k.endswith("_") and not k.startswith("_")], "no fitted attributes"
    pd.testing.assert_frame_equal(fitted.transform(B), TextCleaner().transform(B))


# ----------------------------------------------------------------------------- standardisation

def test_standard_scaler_with_mean_rejects_sparse_tfidf():
    Xs = TfidfVectorizer().fit_transform(HAM + SPAM)
    with pytest.raises(ValueError, match="Cannot center sparse matrices"):
        StandardScaler(with_mean=True).fit(Xs)
    StandardScaler(with_mean=False).fit(Xs)            # the sparse-safe variant works


@pytest.mark.parametrize("scaler", ["maxabs", "standard"])
def test_per_block_scaling_equals_global_scaling(scaler):
    """Scalers sit inside each vectorizer block; for per-column scalers this must equal scaling
    the concatenated matrix (so moving them changed no unweighted configuration)."""
    from sklearn.preprocessing import MaxAbsScaler
    X, _, _ = synthetic()
    clean = TextCleaner().fit_transform(X)
    spec = {**FEAT, "char": {"ngram": [3, 5], "min_df": 1, "max_df": 1.0, "sublinear_tf": True}, "scaler": scaler}
    per_block = build_features(spec).fit_transform(clean)
    unscaled = build_features({**spec, "scaler": "none"}).fit_transform(clean)
    glob = (MaxAbsScaler() if scaler == "maxabs" else StandardScaler(with_mean=False)).fit_transform(unscaled)
    np.testing.assert_allclose(per_block.toarray(), glob.toarray(), rtol=1e-12, atol=1e-12)


def test_subject_weight_survives_scaling():
    X, _, _ = synthetic()
    clean = TextCleaner().fit_transform(X)
    a = build_features({**FEAT, "scaler": "maxabs", "subject_weight": 1.0}).fit_transform(clean)
    b = build_features({**FEAT, "scaler": "maxabs", "subject_weight": 2.0}).fit_transform(clean)
    assert abs(a).max() == pytest.approx(1.0) and abs(b).max() == pytest.approx(2.0)


# ----------------------------------------------------------------------------- leakage

def test_held_out_tokens_never_enter_the_vocabulary():
    X, y, _ = synthetic()
    val = pd.DataFrame([{"subject": "zyxqheldoutonly token", "body": "qqvalidationword appears here only",
                         "headers": ""}])
    pipe = build_pipeline(PRE, FEAT, LinearSVC(random_state=0)).fit(X, y)
    pipe.predict(val)                                   # transforming held-out data must not change the vocabulary
    vocab = pipe.named_steps["features"].named_steps["union"].named_transformers_["word"].vocabulary_
    assert not any("zyxqheldoutonly" in t or "qqvalidationword" in t for t in vocab)
    assert "click" in vocab


def test_cv_engine_fits_features_on_fold_training_part_only():
    X, y, src = synthetic()
    clean = TextCleaner().fit_transform(X)
    marker = len(X) - 1
    clean.loc[marker, "text_words"] += " uniquefoldmarker"
    folds = make_folds(src, 3, 0)
    for tr, va in folds:
        feats = build_features(FEAT).fit(clean.iloc[tr])
        vocab = feats.named_steps["union"].named_transformers_["word"].vocabulary_
        assert ("uniquefoldmarker" in vocab) == (marker in tr)


def test_cv_engine_matches_full_pipeline():
    """The cached-feature CV engine gives the same out-of-fold scores as cloning the full
    Pipeline (cleaner + features + classifier) in every fold."""
    X, y, src = synthetic()
    folds = make_folds(src, 3, 0)
    clf = LinearSVC(C=1.0, random_state=0)
    res = run_cv(TextCleaner(**PRE).fit_transform(X), y, src, folds, FEAT, {"svc": clf}, n_jobs=1)
    oof_engine = res["heads"]["svc"]["oof_scores"]
    oof_pipe = np.full(len(y), np.nan)
    for tr, va in folds:
        pipe = clone(build_pipeline(PRE, FEAT, clf)).fit(X.iloc[tr], y[tr])
        oof_pipe[va] = pipe.decision_function(X.iloc[va])
    np.testing.assert_allclose(oof_engine, oof_pipe, rtol=0, atol=1e-12)


# ----------------------------------------------------------------------------- determinism

def test_fixed_seed_training_is_deterministic():
    X, y, _ = synthetic()
    a = build_pipeline(PRE, FEAT, LinearSVC(random_state=42)).fit(X, y)
    b = build_pipeline(PRE, FEAT, LinearSVC(random_state=42)).fit(X, y)
    np.testing.assert_array_equal(a.named_steps["clf"].coef_, b.named_steps["clf"].coef_)
    np.testing.assert_array_equal(a.decision_function(X), b.decision_function(X))


@requires_processed
def test_final_config_training_is_deterministic_on_real_data():
    cfg = load_config()
    if "model" not in cfg:
        pytest.skip("no locked model in config")
    from spam_svm.data_loader import load_split
    from spam_svm.features import labels, records_to_frame
    from spam_svm.train import final_pipeline
    train = load_split("train")[::4]                     # every 4th training email keeps the test quick
    X = records_to_frame(train)
    _, y, _ = labels(train)
    a, b = final_pipeline(cfg).fit(X, y), final_pipeline(cfg).fit(X, y)
    np.testing.assert_array_equal(a.decision_function(X), b.decision_function(X))


# ----------------------------------------------------------------------------- saved model

@requires_model
def test_saved_model_round_trip(tmp_path):
    model = joblib.load(path("models_dir") / "final_pipeline.joblib")
    X, _, _ = synthetic(5)
    s1 = model.decision_function(X)
    joblib.dump(model, tmp_path / "copy.joblib")
    s2 = joblib.load(tmp_path / "copy.joblib").decision_function(X)
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_array_equal(model.predict(X), (s1 > 0).astype(int))
