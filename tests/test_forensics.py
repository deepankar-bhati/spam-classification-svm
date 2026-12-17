"""Error-forensics buckets (synthetic records only)."""

from __future__ import annotations

from spam_svm.data_loader import EmailRecord
from spam_svm.evaluate import bucket_tokens, failure_bucket


def rec(subject="s", body="", has_html=False):
    return EmailRecord(id="x/1", subset="hard_ham", source3="hard_ham", label=0, subject=subject, body=body,
                       has_html=has_html)


LONG = " ".join(["the project meeting covered the release schedule and testing plan"] * 6)


def test_subject_only():
    assert failure_bucket(rec(body="")) == "subject-only (no body text)"


def test_newsletter_detected_on_unstemmed_words():
    r = rec(body=LONG + " To unsubscribe from this newsletter visit the preferences page.", has_html=True)
    assert "unsubscribe" in bucket_tokens(r)                # unstemmed: the whole-word check can match
    assert failure_bucket(r) == "HTML newsletter / commercial mailing"


def test_marketing_wording_is_split_by_html():
    body = LONG + " free offer save discount deal order price buy sale special bonus"
    assert failure_bucket(rec(body=body)) == "marketing wording (plain text)"
    assert failure_bucket(rec(body=body, has_html=True)) == "marketing wording (HTML)"


def test_link_heavy_and_short_and_conversational():
    links = LONG + " " + " ".join(f"http://site{i}.example.com/p" for i in range(6))
    assert failure_bucket(rec(body=links)) == "link-heavy"
    assert failure_bucket(rec(body="see you at noon tomorrow then")) == "short message"
    assert failure_bucket(rec(body=LONG)) == "conversational plain text"
