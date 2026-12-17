"""Classify e-mails with the saved final pipeline.

Input (one of):
  FILE [FILE ...]      raw RFC 822 messages (.eml); '-' reads one raw message from stdin
  --text TEXT          a message body given as text (with optional --subject)

Output: one JSON object per input on stdout:
  {"input": ..., "label": "spam" | "ham", "score": <decision_function>, "threshold": t}

The score is the LinearSVC decision value; "spam" means score > threshold (default 0.0,
the model's own decision rule). Exit codes: 0 ok, 2 empty or unusable input,
3 model file missing.

Usage:  python -m spam_svm.predict message.eml
        python -m spam_svm.predict --subject "Lunch?" --text "Are we still on for noon?"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from spam_svm.config import path
from spam_svm.data_loader import SELECTED_HEADERS, parse_email_bytes

EXIT_EMPTY, EXIT_NO_MODEL = 2, 3


def frame_from_raw(raw: bytes) -> pd.DataFrame:
    p = parse_email_bytes(raw)
    hdr = "\n".join(f"{h}: {p.headers.get(h, '')}" for h in SELECTED_HEADERS)
    return pd.DataFrame([{"subject": p.subject, "body": p.body, "headers": hdr}])


def frame_from_text(subject: str, body: str) -> pd.DataFrame:
    hdr = "\n".join(f"{h}: " for h in SELECTED_HEADERS)
    return pd.DataFrame([{"subject": subject, "body": body, "headers": hdr}])


def classify(model, frame: pd.DataFrame, threshold: float = 0.0) -> dict:
    score = float(model.decision_function(frame)[0])
    return {"label": "spam" if score > threshold else "ham", "score": score, "threshold": threshold}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Classify e-mails as spam or ham with the saved LinearSVC pipeline.")
    ap.add_argument("files", nargs="*", help="raw .eml files; '-' = one raw message from stdin")
    ap.add_argument("--text", help="message body as plain text (instead of files)")
    ap.add_argument("--subject", default="", help="subject to use with --text")
    ap.add_argument("--threshold", type=float, default=0.0, help="spam if decision score > threshold (default 0)")
    ap.add_argument("--model", type=Path, default=None, help="model file (default models/final_pipeline.joblib)")
    args = ap.parse_args(argv)

    model_path = args.model or path("models_dir") / "final_pipeline.joblib"
    if not model_path.exists():
        print(f"error: model file not found: {model_path} (run spam-svm-train first)", file=sys.stderr)
        return EXIT_NO_MODEL
    if args.text is None and not args.files:
        ap.print_usage(sys.stderr)
        print("error: give one or more .eml files, '-' for stdin, or --text", file=sys.stderr)
        return EXIT_EMPTY

    inputs: list[tuple[str, pd.DataFrame]] = []
    if args.text is not None:
        inputs.append(("--text", frame_from_text(args.subject, args.text)))
    for f in args.files:
        if f == "-":
            inputs.append(("<stdin>", frame_from_raw(sys.stdin.buffer.read())))
        else:
            p = Path(f)
            if not p.is_file():
                print(f"error: no such file: {f}", file=sys.stderr)
                return EXIT_EMPTY
            inputs.append((f, frame_from_raw(p.read_bytes())))

    model = joblib.load(model_path)
    status = 0
    for name, frame in inputs:
        row = frame.iloc[0]
        if not (str(row["subject"]).strip() or str(row["body"]).strip()):
            print(f"error: {name}: no subject or body text to classify", file=sys.stderr)
            status = EXIT_EMPTY
            continue
        print(json.dumps({"input": name, **classify(model, frame, args.threshold)}))
    return status


if __name__ == "__main__":
    sys.exit(main())
