"""Reports must match metrics.json; figures must exist; tracked files must carry no PII or live URLs."""

from __future__ import annotations

import json
import re
import subprocess

import pytest

from conftest import requires_metrics
from spam_svm.config import PROJECT_ROOT, path
from spam_svm.report_tags import check, count, render
from spam_svm.results import load_metrics

DOCS = ("README.md", "reports/technical_report.md")


@requires_metrics
@pytest.mark.parametrize("doc", DOCS)
def test_reported_numbers_match_metrics_json(doc):
    p = PROJECT_ROOT / doc
    if not p.exists():
        pytest.skip(f"{doc} not written yet")
    text = p.read_text(encoding="utf-8")
    metrics = load_metrics()
    if "test" not in metrics:
        pytest.skip("frozen test evaluation not run yet")
    assert count(text) >= 8, f"{doc} should cite its headline numbers through metrics tags"
    assert check(text, metrics) == []


@pytest.mark.parametrize("doc", DOCS)
def test_documents_display_correctly_on_github(doc):
    text = (PROJECT_ROOT / doc).read_text(encoding="utf-8")
    assert not re.findall(r"^[ >]*<!--m:.*", text, flags=re.MULTILINE), "a line that starts with a tag splits its sentence"
    assert not re.findall(r"\\[{},;:!]", text), "Markdown removes this backslash, which changes the formula"


def test_render_rounds_and_formats():
    assert render(324.95, "int") == "325" and render(1139, "int") == "1,139"
    assert render(0.98244, "pct2") == "98.24%" and render(0.0035, "pts2") == "0.35"
    assert render("word:url <URL>", "str") == "word:url &lt;URL&gt;"


@requires_metrics
def test_rbf_gamma_check_repeats_the_kernel_test_setup():
    m = load_metrics()
    if "rbf_gamma" not in m or "cv" not in m:
        pytest.skip("kernel checks not run yet")
    published = m["cv"]["kernel_test"]["models"]["LinearSVC (liblinear)"]
    assert m["rbf_gamma"]["linear"]["accuracy"] == pytest.approx(published["accuracy"])
    assert m["rbf_gamma"]["linear"]["macro_f1"] == pytest.approx(published["macro_f1"])


@requires_metrics
def test_every_expected_figure_exists_with_expected_size():
    metrics = load_metrics()
    if "test" not in metrics:
        pytest.skip("frozen test evaluation not run yet")
    from spam_svm.evaluate import check_figures
    result = check_figures()
    assert result["all_ok"], {k: v for k, v in result["figures"].items() if not v.get("meets_minimum")}


@requires_metrics
def test_test_set_was_verified_and_evaluated_once():
    t = load_metrics().get("test")
    if not t:
        pytest.skip("frozen test evaluation not run yet")
    assert t["verification"]["verified"] is True
    assert t["verification"]["stored_in_manifest"].startswith("ce14c1c8")
    assert t["evaluation_runs"] == 1, "the frozen test set must be scored exactly once"


# ----------------------------------------------------------------------------- privacy scan

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|ftp://|\bwww\.)([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)", re.IGNORECASE)
ALLOWED_EMAIL_DOMAINS = ("example.com", "example.org", "example.net", "users.noreply.github.com")
ALLOWED_URL_HOSTS = ("example.com", "example.org", "example.net", "spamassassin.apache.org",
                     "scikit-learn.org", "www.nltk.org", "nltk.org", "doi.org", "www.jmlr.org", "jmlr.org",
                     "github.com", "claude.com", "docs.python.org", "matplotlib.org", "numpy.org",
                     "api.crossref.org", "pypi.org")


def tracked_text_files() -> list:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout
        files = [PROJECT_ROOT / f for f in out.splitlines()]
    except (OSError, subprocess.CalledProcessError):
        files = [p for p in PROJECT_ROOT.rglob("*") if ".venv" not in p.parts and ".git" not in p.parts]
    return [f for f in files if f.suffix in {".md", ".ipynb", ".json", ".py", ".yaml", ".toml", ".txt"} and f.exists()]


def _allowed_host(host: str) -> bool:
    host = host.lower().rstrip(".,;:")
    return any(host == h or host.endswith("." + h) for h in ALLOWED_URL_HOSTS)


def test_tracked_files_contain_no_addresses_or_live_urls():
    problems = []
    for f in tracked_text_files():
        text = f.read_text(encoding="utf-8", errors="replace")
        for m in EMAIL.finditer(text):
            if not m.group(0).lower().endswith(ALLOWED_EMAIL_DOMAINS):
                problems.append(f"{f.relative_to(PROJECT_ROOT)}: address {m.group(0)!r}")
        for m in URL.finditer(text):
            if not _allowed_host(m.group(1)):
                problems.append(f"{f.relative_to(PROJECT_ROOT)}: URL host {m.group(1)!r}")
    assert problems == []


def test_notebook_outputs_hold_no_raw_email_text():
    nb = PROJECT_ROOT / "notebooks" / "01_eda_and_error_analysis.ipynb"
    if not nb.exists():
        pytest.skip("notebook not written yet")
    doc = json.loads(nb.read_text(encoding="utf-8"))
    outputs = " ".join(json.dumps(c.get("outputs", [])) for c in doc["cells"] if c["cell_type"] == "code")
    assert not EMAIL.search(outputs)
    assert not [h for h in URL.findall(outputs) if not _allowed_host(h)]
    # no message body could have been printed: the notebook never reads the 'body' field
    sources = " ".join("".join(c["source"]) for c in doc["cells"])
    assert ".body" not in sources and "['body']" not in sources and '["body"]' not in sources


def test_no_model_binaries_or_raw_data_tracked():
    names = [str(f.relative_to(PROJECT_ROOT)).replace("\\", "/") for f in tracked_text_files()]
    out = subprocess.run(["git", "ls-files"], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.splitlines()
    bad = [f for f in out if f.endswith((".joblib", ".pkl", ".gz", ".bz2", ".eml")) or f.startswith("data/raw/")
           or (f.startswith("data/processed/") and not f.endswith(".gitkeep"))]
    assert bad == [], bad
    assert names  # sanity: the scan saw files
