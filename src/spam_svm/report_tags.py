"""Keep numbers in Markdown reports in sync with reports/metrics.json.

A reported number is written as

    <!--m:test.overall.accuracy:pct2-->98.24%<!--/m-->

i.e. a dotted path into metrics.json and a format. `fill` rewrites the text between
the tags from metrics.json; `check` (used by tests/test_reports.py) fails if any tagged
value is stale. Formats: pct1, pct2 (x100 with %), pts2 (x100 without %, for a difference in
percentage points), f2, f3, f4, int (rounded, thousands separator), pval (3 significant
digits), sci (e.g. 1.2e-05), str.

Never start a line with a tag. Markdown reads a line that begins with an HTML comment as raw
HTML, which ends the paragraph there and splits the sentence on GitHub.

Usage:  python -m spam_svm.report_tags README.md reports/technical_report.md [--check]
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path
from typing import Any

from spam_svm.config import PROJECT_ROOT
from spam_svm.results import get_path, load_metrics

TAG = re.compile(r"<!--m:(?P<path>[^:<>\n]+):(?P<fmt>\w+)-->(?P<val>.*?)<!--/m-->", re.DOTALL)


def render(value: Any, fmt: str) -> str:
    if fmt == "pct1":
        return f"{value * 100:.1f}%"
    if fmt == "pct2":
        return f"{value * 100:.2f}%"
    if fmt == "pts2":
        return f"{value * 100:.2f}"
    if fmt in ("f2", "f3", "f4"):
        return f"{value:.{fmt[1]}f}"
    if fmt == "int":
        return f"{round(value):,}"
    if fmt == "pval":
        return f"{value:.3g}"
    if fmt == "sci":
        return f"{value:.1e}"
    if fmt == "str":
        return html.escape(str(value), quote=False)  # a bare <URL> would vanish as an HTML tag
    raise ValueError(f"unknown format {fmt!r}")


def fill(text: str, metrics: dict[str, Any]) -> str:
    return TAG.sub(lambda m: f"<!--m:{m['path']}:{m['fmt']}-->{render(get_path(metrics, m['path']), m['fmt'])}<!--/m-->",
                   text)


def check(text: str, metrics: dict[str, Any]) -> list[str]:
    problems = []
    for m in TAG.finditer(text):
        try:
            want = render(get_path(metrics, m["path"]), m["fmt"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            problems.append(f"{m['path']}: cannot resolve ({exc!r})")
            continue
        if m["val"] != want:
            problems.append(f"{m['path']}: document says {m['val']!r}, metrics.json gives {want!r}")
    return problems


def count(text: str) -> int:
    return len(TAG.findall(text))


def main() -> int:
    ap = argparse.ArgumentParser(description="Fill or check metrics tags in Markdown files.")
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--check", action="store_true", help="only report stale values (exit 1 if any)")
    args = ap.parse_args()
    metrics = load_metrics()
    bad = 0
    for f in args.files:
        p = f if f.is_absolute() else PROJECT_ROOT / f
        text = p.read_text(encoding="utf-8")
        if args.check:
            probs = check(text, metrics)
            bad += len(probs)
            for pr in probs:
                print(f"{f}: {pr}")
            print(f"{f}: {count(text)} tags, {len(probs)} stale")
        else:
            new = fill(text, metrics)
            p.write_text(new, encoding="utf-8")
            print(f"{f}: {count(new)} tags filled")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
