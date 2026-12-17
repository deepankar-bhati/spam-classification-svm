"""predict.py CLI smoke tests on synthetic, unseen messages (expected labels fixed before training)."""

from __future__ import annotations

import json
import subprocess
import sys

from conftest import make_email, requires_model


def cli(*args: str, stdin: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "spam_svm.predict", *args], input=stdin,
                          capture_output=True, timeout=300)


def out_json(proc) -> list[dict]:
    return [json.loads(line) for line in proc.stdout.decode().splitlines() if line.strip()]


@requires_model
def test_plain_ham_text():
    p = cli("--subject", "Re: patch for the build script",
            "--text", "Thanks, I applied your patch to the build script and the unit tests pass now. "
                      "I will commit it to CVS tonight unless someone objects on the list.")
    assert p.returncode == 0, p.stderr
    (r,) = out_json(p)
    assert r["label"] == "ham" and r["score"] <= 0


@requires_model
def test_plain_spam_text():
    p = cli("--subject", "Make money fast!!!",
            "--text", "Earn $5000 a week from home! Click here to order now. Limited time offer, 100% FREE, "
                      "no risk, satisfaction guaranteed. To be removed from our mailing list reply with REMOVE.")
    assert p.returncode == 0, p.stderr
    (r,) = out_json(p)
    assert r["label"] == "spam" and r["score"] > 0


@requires_model
def test_html_only_eml_file(tmp_path):
    raw = make_email({"Subject": "Exclusive offer just for you", "Content-Type": "text/html"},
                     "<html><head><style>p{color:red}</style></head><body><h1>FREE GIFT</h1>"
                     "<p>Click <a href='http://offer.example.com/x'>here</a> to claim your free gift today! "
                     "Limited time only. Order now and save 80%.</p><p>To unsubscribe click here.</p></body></html>")
    f = tmp_path / "offer.eml"
    f.write_bytes(raw)
    p = cli(str(f))
    assert p.returncode == 0, p.stderr
    (r,) = out_json(p)
    assert r["input"] == str(f) and r["label"] == "spam"


@requires_model
def test_raw_message_from_stdin():
    raw = make_email({"Subject": "Agenda for Monday"}, "Hi all, the agenda for Monday's meeting is attached. "
                                                       "Please add your items before Friday. Thanks.")
    p = cli("-", stdin=raw)
    assert p.returncode == 0, p.stderr
    (r,) = out_json(p)
    assert r["input"] == "<stdin>" and r["label"] in {"ham", "spam"}


@requires_model
def test_empty_input_is_a_graceful_error():
    p = cli("--text", "   ")
    assert p.returncode == 2
    assert b"no subject or body" in p.stderr and p.stdout == b""


@requires_model
def test_empty_eml_is_a_graceful_error(tmp_path):
    f = tmp_path / "empty.eml"
    f.write_bytes(b"")
    p = cli(str(f))
    assert p.returncode == 2 and b"no subject or body" in p.stderr


def test_missing_model_exit_code(tmp_path):
    p = cli("--model", str(tmp_path / "nope.joblib"), "--text", "hello")
    assert p.returncode == 3 and b"model file not found" in p.stderr


@requires_model
def test_missing_input_file_and_no_arguments(tmp_path):
    assert cli(str(tmp_path / "missing.eml")).returncode == 2
    assert cli().returncode == 2
