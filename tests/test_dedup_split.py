"""Pre-split deduplication, label-conflict handling and the frozen split."""

from __future__ import annotations

import json

import pytest

from conftest import requires_processed
from spam_svm import data_loader as dl
from spam_svm.config import path
from spam_svm.data_loader import EmailRecord, deduplicate, drop_empty, ids_sha256, stratified_split
from spam_svm.near_duplicates import max_similarity

PRIORITY = ["hard_ham", "spam", "spam_2", "easy_ham", "easy_ham_2"]


def rec(id_, subset, label, exact, norm, body="text", subject="s"):
    source3 = "spam" if label else ("hard_ham" if subset == "hard_ham" else "easy_ham")
    return EmailRecord(id=id_, subset=subset, source3=source3, label=label, subject=subject, body=body,
                       exact_sha256=exact, norm_sha256=norm)


def test_exact_duplicates_keep_highest_priority_subset():
    recs = [rec("easy_ham/1", "easy_ham", 0, "E1", "N1"), rec("hard_ham/9", "hard_ham", 0, "E1", "N1x")]
    kept, dropped = deduplicate(recs, PRIORITY)
    assert [r.id for r in kept] == ["hard_ham/9"]
    assert dropped == [{"id": "easy_ham/1", "subset": "easy_ham", "reason": "exact_duplicate", "kept": "hard_ham/9"}]


def test_normalized_duplicates_collapse_after_exact_pass():
    recs = [rec("spam_2/5", "spam_2", 1, "A", "N"), rec("spam/7", "spam", 1, "B", "N"),
            rec("spam_2/6", "spam_2", 1, "C", "N")]
    kept, dropped = deduplicate(recs, PRIORITY)
    assert [r.id for r in kept] == ["spam/7"]
    assert {d["reason"] for d in dropped} == {"normalized_body_duplicate"}
    assert len(dropped) == 2


def test_label_conflict_groups_are_dropped_entirely():
    recs = [rec("easy_ham/1", "easy_ham", 0, "X", "SAME"), rec("spam/2", "spam", 1, "Y", "SAME"),
            rec("easy_ham/3", "easy_ham", 0, "Z", "OTHER")]
    kept, dropped = deduplicate(recs, PRIORITY)
    assert [r.id for r in kept] == ["easy_ham/3"]
    assert {d["id"] for d in dropped} == {"easy_ham/1", "spam/2"}
    assert all(d["reason"].endswith("_label_conflict") for d in dropped)


def test_empty_keys_are_never_grouped():
    recs = [rec("spam/1", "spam", 1, "A", ""), rec("spam/2", "spam", 1, "B", "")]
    kept, _ = deduplicate(recs, PRIORITY)
    assert len(kept) == 2


def test_drop_empty_removes_textless_messages_only():
    recs = [rec("spam/1", "spam", 1, "A", "a", body="", subject=""),
            rec("spam/2", "spam", 1, "B", "b", body="", subject="subject only")]
    kept, dropped = drop_empty(recs)
    assert [r.id for r in kept] == ["spam/2"] and dropped[0]["reason"] == "no_text"


def test_stratified_split_is_disjoint_and_deterministic():
    recs = [rec(f"easy_ham/{i}", "easy_ham", 0, str(i), str(i)) for i in range(80)] + \
           [rec(f"hard_ham/{i}", "hard_ham", 0, f"h{i}", f"h{i}") for i in range(10)] + \
           [rec(f"spam/{i}", "spam", 1, f"s{i}", f"s{i}") for i in range(30)]
    tr1, te1 = stratified_split(recs, 0.2, 42)
    tr2, te2 = stratified_split(recs, 0.2, 42)
    assert (tr1, te1) == (tr2, te2)
    assert not set(tr1) & set(te1) and len(tr1) + len(te1) == len(recs)
    assert sum(i.startswith("hard_ham") for i in te1) == 2


def test_ids_sha256_is_order_independent():
    assert ids_sha256(["b", "a"]) == ids_sha256(["a", "b"]) != ids_sha256(["a", "c"])


# --------------------------------------------------------------- the real frozen split

def test_committed_splits_file_reproduces_frozen_hash():
    doc = json.loads(path("splits").read_text(encoding="utf-8"))
    test_ids = [e["id"] for e in doc["emails"] if e["split"] == "test"]
    train_ids = [e["id"] for e in doc["emails"] if e["split"] == "train"]
    assert ids_sha256(test_ids) == doc["test_ids_sha256"]
    assert doc["test_ids_sha256"].startswith("ce14c1c8") and doc["test_ids_sha256"].endswith("0c298")
    assert (len(train_ids), len(test_ids)) == (4552, 1139)
    assert not set(train_ids) & set(test_ids)


def test_committed_splits_file_has_no_content_fields():
    doc = json.loads(path("splits").read_text(encoding="utf-8"))
    assert all(set(e) == {"id", "subset", "label", "hash", "split"} for e in doc["emails"])


@requires_processed
def test_manifest_split_matches_committed_file_and_has_no_overlap():
    sp = json.loads(path("manifest").read_text(encoding="utf-8"))["split"]
    assert ids_sha256(sp["test_ids"]) == sp["test_ids_sha256"]
    assert not set(sp["train_ids"]) & set(sp["test_ids"])
    doc = json.loads(path("splits").read_text(encoding="utf-8"))
    assert doc["test_ids_sha256"] == sp["test_ids_sha256"]


@requires_processed
def test_load_split_refuses_a_tampered_manifest(tmp_path, monkeypatch):
    manifest = json.loads(path("manifest").read_text(encoding="utf-8"))
    manifest["split"]["test_ids"] = manifest["split"]["test_ids"][1:]       # drop one test email
    fake = tmp_path / "manifest.json"
    fake.write_text(json.dumps(manifest), encoding="utf-8")
    real_path = dl.path
    monkeypatch.setattr(dl, "path", lambda k: fake if k == "manifest" else real_path(k))
    with pytest.raises(RuntimeError, match="hash mismatch"):
        dl.load_split("test")


def test_max_similarity_flags_a_reworded_copy_only():
    train = ["buy cheap printer ink today and save 50 percent on every order", "agenda for the project meeting on monday"]
    sims = max_similarity(train, ["buy cheap printer ink today and save 70 percent on every order", "lunch at noon tomorrow?"])
    assert sims[0] > 0.95 and sims[1] < 0.5
