"""reports/metrics.json: the single source of truth for every reported number.

Each stage owns one top-level section (eda_train, cv, final_model, test, ...) and
rewrites only that section, so stages can be re-run independently.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from spam_svm.config import path


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return o.as_posix()
    return o


def load_metrics(src: Path | None = None) -> dict[str, Any]:
    src = src or path("metrics")
    return json.loads(src.read_text(encoding="utf-8")) if src.exists() else {}


def update_metrics(section: str, value: Any, dest: Path | None = None) -> Path:
    dest = dest or path("metrics")
    data = load_metrics(dest)
    data[section] = _jsonable(value)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def get_path(data: dict[str, Any], dotted: str) -> Any:
    """metrics['a']['b'][0] via 'a.b.0'. Keys that themselves contain dots (e.g.
    'ham_fpr_le_0.01') are matched greedily: the longest run of segments that forms an
    existing key wins."""
    parts = dotted.split(".")
    cur: Any = data
    i = 0
    while i < len(parts):
        if isinstance(cur, list):
            cur = cur[int(parts[i])]
            i += 1
            continue
        for j in range(len(parts), i, -1):
            key = ".".join(parts[i:j])
            if key in cur:
                cur = cur[key]
                i = j
                break
        else:
            raise KeyError(".".join(parts[i:]))
    return cur
