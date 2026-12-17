"""Model input: DataFrame construction, the stateless TextCleaner, and pipeline factories.

Pipeline layout (every learned step is inside one `sklearn.pipeline.Pipeline`):

    TextCleaner (stateless)  ->  ColumnTransformer of TfidfVectorizers (learned)
                             ->  optional scaler (learned)  ->  classifier (learned)

`TextCleaner` has no fitted state: its output for a document depends only on that
document. That is what allows experiments to clean the training set once per
preprocessing setting and then run every fold on the cleaned columns: it is the
same computation the full Pipeline performs inside each fold (verified by
`tests/test_pipeline.py::test_cv_engine_matches_full_pipeline`).
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

from spam_svm.data_loader import HEADER_MODES, SELECTED_HEADERS, EmailRecord
from spam_svm.preprocessing import clean_chars, clean_tokens

INPUT_COLUMNS = ("subject", "body", "headers")
CLEAN_COLUMNS = ("text_words", "subject_words", "body_words", "text_chars")
SCALERS = ("none", "maxabs", "standard")


def records_to_frame(records: Iterable[EmailRecord]) -> pd.DataFrame:
    """Raw model input: one row per email. `headers` holds the selected headers only."""
    rows = [{
        "subject": r.subject,
        "body": r.body,
        "headers": "\n".join(f"{h}: {r.headers.get(h, '')}" for h in SELECTED_HEADERS),
    } for r in records]
    return pd.DataFrame(rows, columns=list(INPUT_COLUMNS))


def labels(records: Iterable[EmailRecord]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ids, y, source3) arrays aligned with `records_to_frame`."""
    recs = list(records)
    return (np.array([r.id for r in recs]), np.array([r.label for r in recs], dtype=int),
            np.array([r.source3 for r in recs]))


def _split(text: str) -> list[str]:
    return text.split(" ") if text else []


class TextCleaner(BaseEstimator, TransformerMixin):
    """Stateless cleaner: raw (subject, body, headers) -> cleaned text columns.

    Output columns
      text_words     space-joined tokens of [headers] + subject + body (word vectorizers)
      subject_words  tokens of the subject only
      body_words     tokens of [headers] + body
      text_chars     normalized text for character n-grams (no stemming / stop words)

    `header_mode="body_subject_only"` ignores the `headers` column entirely.
    """

    def __init__(self, header_mode: str = "body_subject_only", placeholders: bool = True,
                 stopwords: str = "none", stemmer: str = "none", strip_html_residue: bool = True):
        self.header_mode = header_mode
        self.placeholders = placeholders
        self.stopwords = stopwords
        self.stemmer = stemmer
        self.strip_html_residue = strip_html_residue

    def fit(self, X, y=None):  # noqa: D401 - nothing is learned
        if self.header_mode not in HEADER_MODES:
            raise ValueError(f"unknown header_mode {self.header_mode!r}; expected one of {HEADER_MODES}")
        return self

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.requires_fit = False
        return tags

    def transform(self, X) -> pd.DataFrame:
        if self.header_mode not in HEADER_MODES:
            raise ValueError(f"unknown header_mode {self.header_mode!r}; expected one of {HEADER_MODES}")
        X = _as_frame(X)
        kw = dict(placeholders=self.placeholders, stopwords=self.stopwords, stemmer=self.stemmer,
                  strip_html_residue=self.strip_html_residue)
        ckw = dict(placeholders=self.placeholders, strip_html_residue=self.strip_html_residue)
        use_hdr = self.header_mode == "with_selected_headers"
        out = {c: [] for c in CLEAN_COLUMNS}
        for subj, body, hdr in zip(X["subject"], X["body"], X["headers"]):
            subj, body, hdr = subj or "", body or "", (hdr or "") if use_hdr else ""
            s_tok = clean_tokens(subj, **kw)
            b_tok = (clean_tokens(hdr, **kw) if hdr else []) + clean_tokens(body, **kw)
            out["subject_words"].append(" ".join(s_tok))
            out["body_words"].append(" ".join(b_tok))
            out["text_words"].append(" ".join(s_tok + b_tok))
            out["text_chars"].append(clean_chars(f"{hdr}\n{subj}\n{body}" if hdr else f"{subj}\n{body}", **ckw))
        return pd.DataFrame(out, index=X.index)


def _as_frame(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        missing = [c for c in INPUT_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"input is missing columns {missing}")
        return X
    raise TypeError("TextCleaner expects a pandas DataFrame with columns subject, body, headers")


# ----------------------------------------------------------------------------- feature factory

def _tfidf(spec: dict[str, Any], analyzer: str) -> TfidfVectorizer:
    common = dict(sublinear_tf=spec.get("sublinear_tf", True), norm="l2",
                  min_df=spec.get("min_df", 2), max_df=spec.get("max_df", 1.0),
                  ngram_range=tuple(spec["ngram"]), dtype=np.float64)
    if analyzer == "word":
        # Text is already tokenised and lower-cased by TextCleaner; split on the single spaces.
        return TfidfVectorizer(analyzer="word", tokenizer=_split, token_pattern=None,
                               lowercase=False, **common)
    return TfidfVectorizer(analyzer="char_wb", lowercase=False, **common)


def build_features(spec: dict[str, Any]) -> Pipeline:
    """Learned feature extractor for a feature spec.

    spec keys
      word:            {ngram: [lo, hi], min_df, max_df, sublinear_tf} or None
      char:            {ngram: [lo, hi], min_df, max_df, sublinear_tf} or None
      subject_weight:  None, or a weight for an extra subject-only word vectorizer
      scaler:          none | maxabs | standard   (standard = StandardScaler(with_mean=False))
    """
    scaler = spec.get("scaler", "none")
    if scaler not in SCALERS:
        raise ValueError(f"unknown scaler {scaler!r}; expected one of {SCALERS}")

    def block(vec: TfidfVectorizer):
        # The scaler sits inside each block so that transformer_weights act AFTER scaling.
        # MaxAbsScaler and StandardScaler(with_mean=False) are per-column, so per-block scaling
        # equals scaling the concatenated matrix (tests/test_pipeline.py checks this); a global
        # scaler after the union would silently undo any block weight.
        if scaler == "maxabs":
            return Pipeline([("tfidf", vec), ("scale", MaxAbsScaler())])
        if scaler == "standard":
            return Pipeline([("tfidf", vec), ("scale", StandardScaler(with_mean=False))])
        return vec

    parts, weights = [], {}
    if spec.get("word"):
        parts.append(("word", block(_tfidf(spec["word"], "word")), "text_words"))
    if spec.get("char"):
        parts.append(("char", block(_tfidf(spec["char"], "char_wb")), "text_chars"))
    if spec.get("subject_weight"):
        word = spec.get("word") or {"ngram": [1, 2]}
        parts.append(("subject", block(_tfidf(word, "word")), "subject_words"))
        weights["subject"] = float(spec["subject_weight"])
    if not parts:
        raise ValueError("feature spec selects no vectorizer")
    union = ColumnTransformer(parts, remainder="drop", sparse_threshold=1.0,
                              transformer_weights=weights or None)
    return Pipeline([("union", union)])


def vectorizer_of(fitted_block):
    """The TfidfVectorizer inside a (possibly scaled) block of the union."""
    return fitted_block.named_steps["tfidf"] if isinstance(fitted_block, Pipeline) else fitted_block


def cleaner_from_spec(pre: dict[str, Any]) -> TextCleaner:
    return TextCleaner(header_mode=pre.get("header_mode", "body_subject_only"),
                       placeholders=pre.get("placeholders", True),
                       stopwords=pre.get("stopwords", "none"),
                       stemmer=pre.get("stemmer", "none"),
                       strip_html_residue=pre.get("strip_html_residue", True))


def build_pipeline(pre: dict[str, Any], feat: dict[str, Any], clf) -> Pipeline:
    """The complete raw-DataFrame -> prediction pipeline (what is saved and served)."""
    return Pipeline([("clean", cleaner_from_spec(pre)), ("features", build_features(feat)), ("clf", clf)])


def feature_names(features: Pipeline) -> np.ndarray:
    """Readable names, e.g. 'word__free money', 'char__ fre', 'subject__offer'."""
    return features.named_steps["union"].get_feature_names_out()
