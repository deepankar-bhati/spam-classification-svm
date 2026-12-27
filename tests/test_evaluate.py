"""evaluate.py scores the test set once; --verify compares with that run and writes nothing."""

from __future__ import annotations

import pytest

from conftest import requires_metrics, requires_model, requires_processed
from spam_svm.config import path
from spam_svm.evaluate import run, verify_published
from spam_svm.results import load_metrics


@requires_metrics
def test_second_evaluation_is_refused():
    if "test" not in load_metrics():
        pytest.skip("frozen test evaluation not run yet")
    before = path("metrics").read_bytes()
    with pytest.raises(SystemExit, match="already been evaluated"):
        run()
    assert path("metrics").read_bytes() == before


@requires_processed
@requires_model
@requires_metrics
def test_verify_matches_the_published_run_and_writes_nothing():
    if "test" not in load_metrics():
        pytest.skip("frozen test evaluation not run yet")
    before = path("metrics").read_bytes()
    assert verify_published()
    assert path("metrics").read_bytes() == before
