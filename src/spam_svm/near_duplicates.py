"""Near-copies left between the training and test splits after deduplication.

Deduplication removes exact and normalized-body copies, but a lightly reworded template can
still land on both sides. This check counts test emails whose most similar training email has
TF-IDF cosine similarity >= THRESHOLD, and reports the saved model's accuracy without them.
It is descriptive only: the split and the model are not changed.

Usage:  python -m spam_svm.near_duplicates      (after spam_svm.train)
"""

from __future__ import annotations

import json
import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from spam_svm.config import path
from spam_svm.data_loader import load_split
from spam_svm.features import labels, records_to_frame
from spam_svm.results import update_metrics
from spam_svm.train import MODEL_FILES

THRESHOLD = 0.95
_DIGITS = re.compile(r"\d+")


def max_similarity(train_texts: list[str], test_texts: list[str]) -> np.ndarray:
    """Highest cosine similarity of each test text to any training text (word 1-3-grams, digits masked)."""
    mask = lambda texts: [_DIGITS.sub("#", t.lower()) for t in texts]  # noqa: E731
    vec = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True)
    train = vec.fit_transform(mask(train_texts))
    return (vec.transform(mask(test_texts)) @ train.T).max(axis=1).toarray().ravel()


def run() -> dict:
    train, test = load_split("train"), load_split("test")
    text = lambda records: [f"{r.subject} {r.body}" for r in records]  # noqa: E731
    near = max_similarity(text(train), text(test)) >= THRESHOLD
    _, y, _ = labels(test)
    correct = joblib.load(path("models_dir") / MODEL_FILES["final"]).predict(records_to_frame(test)) == y
    out = {
        "threshold": THRESHOLD,
        "n_test_near_copies": int(near.sum()),
        "n_test_near_copies_spam": int(np.sum(near & (y == 1))),
        "n_test_remaining": int((~near).sum()),
        "accuracy_without_near_copies": float(correct[~near].mean()),
    }
    update_metrics("near_duplicates", out)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    run()
