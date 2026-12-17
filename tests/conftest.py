"""Shared fixtures. Every e-mail used in the tests is synthetic (written here, not from the corpus)."""

from __future__ import annotations

import pytest

from spam_svm.config import path


def _have(key: str) -> bool:
    return path(key).exists()


requires_processed = pytest.mark.skipif(
    not (_have("emails") and _have("manifest")),
    reason="data/processed not built (run spam-svm-download and spam-svm-prepare)")
requires_model = pytest.mark.skipif(
    not (path("models_dir") / "final_pipeline.joblib").exists(),
    reason="models/final_pipeline.joblib not built (run spam-svm-train)")
requires_metrics = pytest.mark.skipif(
    not path("metrics").exists(), reason="reports/metrics.json not built")


def make_email(headers: dict[str, str], body: str | bytes) -> bytes:
    head = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    raw = body if isinstance(body, bytes) else body.encode("utf-8")
    return head.encode("utf-8") + b"\r\n" + raw
