"""Parse raw emails, run structural integrity checks, dedup pre-split, and freeze the split.

Parsing uses stdlib `email.parser.BytesParser(policy=email.policy.default)` with
fallbacks for malformed headers, unknown/invalid charsets and undecodable payloads.

Usage:  python -m spam_svm.data_loader      (after spam_svm.download_data)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from email import policy
from email.header import decode_header, make_header
from email.message import Message
from email.parser import BytesParser
from pathlib import Path
from typing import Iterable, NamedTuple

from sklearn.model_selection import train_test_split

from spam_svm.config import PROJECT_ROOT, load_config, path
from spam_svm.preprocessing import exact_hash, html_to_text, normalized_body_hash

# Headers kept in the stored record. Only Subject is used by the primary
# `body_subject_only` mode; From / Reply-To / Content-Type feed the
# `with_selected_headers` ablation. Routing/list/X-Spam-* headers are never stored.
SELECTED_HEADERS = ("From", "Reply-To", "Content-Type")
HEADER_MODES = ("body_subject_only", "with_selected_headers")


@dataclass
class EmailRecord:
    id: str                      # "<subset>/<filename>", unique across the corpus
    subset: str                  # archive subset (easy_ham, easy_ham_2, hard_ham, spam, spam_2)
    source3: str                 # stratification label: easy_ham / hard_ham / spam
    label: int                   # 0 = ham, 1 = spam
    subject: str = ""
    body: str = ""               # visible text: text/plain parts, else HTML rendered to text
    headers: dict[str, str] = field(default_factory=dict)
    has_html: bool = False
    n_parts: int = 0
    raw_bytes: int = 0
    exact_sha256: str = ""
    norm_sha256: str = ""
    issues: list[str] = field(default_factory=list)   # structural problems seen while parsing


# ----------------------------------------------------------------------------- parsing helpers

_BASE64_PADDING = re.compile(r"=+")


def _cut_text_after_base64(part: Message, issues: list[str]) -> None:
    """Drop plain text that follows a base64 body, such as a footer added by a mailing list.

    The "=" padding closes the encoded data. Older Python releases stop decoding there; newer
    ones go on and turn the footer into unreadable characters.
    """
    if _safe_header(part, "Content-Transfer-Encoding", issues).strip().lower() != "base64":
        return
    encoded = part.get_payload()
    padding = _BASE64_PADDING.search(encoded) if isinstance(encoded, str) else None
    if padding and encoded[padding.end():].strip():
        part.set_payload(encoded[:padding.end()])
        issues.append("text_after_base64")


def _decode_payload(part: Message, issues: list[str]) -> str:
    """Decode one leaf part's text, falling back through charset errors."""
    _cut_text_after_base64(part, issues)
    try:
        return part.get_content()
    except (LookupError, UnicodeError, AssertionError, KeyError, ValueError) as exc:
        issues.append(f"get_content:{type(exc).__name__}")
    payload = part.get_payload(decode=True)
    if payload is None:
        raw = part.get_payload()
        return raw if isinstance(raw, str) else ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        issues.append(f"unknown_charset:{charset}")
        return payload.decode("utf-8", errors="replace")


def _safe_header(msg: Message, name: str, issues: list[str]) -> str:
    try:
        value = msg.get(name)
        return "" if value is None else str(value)
    except Exception as exc:  # malformed header that the modern policy cannot render
        issues.append(f"header_{name}:{type(exc).__name__}")
    raw = msg.get_all(name, failobj=[]) if hasattr(msg, "get_all") else []
    for item in raw:
        try:
            return str(make_header(decode_header(str(item))))
        except Exception:
            return str(item)
    return ""


class ParsedEmail(NamedTuple):
    subject: str
    body: str                    # visible text
    headers: dict[str, str]      # SELECTED_HEADERS only
    has_html: bool
    n_parts: int                 # leaf MIME parts
    issues: list[str]
    html_markup: str             # raw HTML parts joined (used only for dedup of image-only mail)


def parse_email_bytes(data: bytes) -> ParsedEmail:
    issues: list[str] = []
    try:
        msg = BytesParser(policy=policy.default).parsebytes(data)
    except Exception as exc:  # pragma: no cover - BytesParser is very tolerant
        issues.append(f"parse_failed:{type(exc).__name__}")
        text = data.decode("utf-8", errors="replace")
        _, _, body = text.partition("\n\n")
        return ParsedEmail("", body, {}, False, 0, issues, "")

    if msg.defects:
        issues.extend(f"defect:{type(d).__name__}" for d in msg.defects)

    subject = _safe_header(msg, "Subject", issues)
    headers = {h: _safe_header(msg, h, issues) for h in SELECTED_HEADERS}

    plain, html = [], []
    n_parts = 0
    try:
        leaves: Iterable[Message] = msg.walk()
        for part in leaves:
            if part.is_multipart():
                continue
            n_parts += 1
            if part.get_content_disposition() == "attachment":
                continue
            ctype = part.get_content_type()
            if ctype.startswith("text/plain"):      # also "text/plain charset=..." (missing ';')
                plain.append(_decode_payload(part, issues))
            elif ctype.startswith("text/html"):
                html.append(_decode_payload(part, issues))
            elif part.get_content_maintype() == "multipart":  # multipart without a boundary
                issues.append("multipart_without_boundary")
                text = _decode_payload(part, issues)
                (html if "<html" in text.lower() or "<body" in text.lower() else plain).append(text)
            for d in getattr(part, "defects", []) or []:
                issues.append(f"part_defect:{type(d).__name__}")
    except Exception as exc:
        issues.append(f"walk_failed:{type(exc).__name__}")
        body = msg.get_payload()
        plain = [body if isinstance(body, str) else ""]

    return ParsedEmail(subject.strip(), choose_body(plain, html), headers, bool(html), n_parts,
                       sorted(set(issues)), "\n".join(html))


def choose_body(plain: list[str], html: list[str]) -> str:
    """Pick the more informative rendering of the message body.

    text/plain is preferred, except when the HTML rendering carries more than twice as much
    text: then the plain part is a stub (e.g. Yahoo Groups' "your e-mail program does not
    support HTML" notice) and the real content lives only in the HTML part.
    """
    plain_text = "\n".join(plain).strip()
    html_text = "\n".join(html_to_text(h) for h in html).strip()
    if not plain_text:
        return html_text
    if len(" ".join(html_text.split())) > 2 * len(" ".join(plain_text.split())):
        return html_text
    return plain_text


def load_corpus() -> tuple[list[EmailRecord], list[dict]]:
    """Parse every extracted message. Returns (records, skipped_non_email_files)."""
    cfg = load_config()
    extracted = path("extracted_dir")
    non_email = set(cfg["dataset"]["non_email_files"])
    records, skipped = [], []
    for spec in cfg["dataset"]["archives"]:
        root = extracted / spec["file"].removesuffix(".tar.bz2")
        files = sorted(p for p in root.rglob("*") if p.is_file())
        for f in files:
            if f.name in non_email:
                skipped.append({"file": f.relative_to(PROJECT_ROOT).as_posix(), "reason": "non_email"})
                continue
            data = f.read_bytes()
            p = parse_email_bytes(data)
            records.append(EmailRecord(
                id=f"{spec['subset']}/{f.name}",
                subset=spec["subset"], source3=spec["source3"], label=int(spec["label"]),
                subject=p.subject, body=p.body, headers=p.headers, has_html=p.has_html,
                n_parts=p.n_parts, raw_bytes=len(data),
                exact_sha256=exact_hash(data),
                norm_sha256=normalized_body_hash(p.subject, p.body, p.html_markup),
                issues=p.issues,
            ))
    ids = [r.id for r in records]
    assert len(ids) == len(set(ids)), "email IDs must be unique"
    return records, skipped


# ----------------------------------------------------------------------------- dedup + split

def deduplicate(records: list[EmailRecord], priority: list[str]) -> tuple[list[EmailRecord], list[dict]]:
    """Collapse exact-byte duplicates, then normalized-body duplicates.

    Within each duplicate group the copy from the highest-priority subset is kept
    (ties broken by ID). Groups whose members disagree on the ham/spam label are
    dropped entirely, because no single label is correct for them. Every removal
    is returned with a reason so nothing is dropped silently.
    """
    rank = {s: i for i, s in enumerate(priority)}
    order = lambda r: (rank.get(r.subset, len(rank)), r.id)  # noqa: E731
    dropped: list[dict] = []

    def collapse(pool: list[EmailRecord], key: str, reason: str) -> list[EmailRecord]:
        groups: dict[str, list[EmailRecord]] = defaultdict(list)
        for r in pool:
            groups[getattr(r, key)].append(r)
        kept = []
        for digest, members in groups.items():
            members.sort(key=order)
            if len(members) == 1 or not digest:
                kept.extend(members)
                continue
            if len({m.label for m in members}) > 1:
                dropped.extend({"id": m.id, "subset": m.subset, "reason": f"{reason}_label_conflict",
                                "group": digest[:16]} for m in members)
                continue
            kept.append(members[0])
            dropped.extend({"id": m.id, "subset": m.subset, "reason": reason,
                            "kept": members[0].id} for m in members[1:])
        return sorted(kept, key=lambda r: r.id)

    after_exact = collapse(records, "exact_sha256", "exact_duplicate")
    after_norm = collapse(after_exact, "norm_sha256", "normalized_body_duplicate")
    return after_norm, dropped


def drop_empty(records: list[EmailRecord]) -> tuple[list[EmailRecord], list[dict]]:
    """Remove messages with no extractable subject or body text (nothing to classify)."""
    kept, dropped = [], []
    for r in records:
        if r.subject.strip() or r.body.strip():
            kept.append(r)
        else:
            dropped.append({"id": r.id, "subset": r.subset, "reason": "no_text"})
    return kept, dropped


def ids_sha256(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def stratified_split(records: list[EmailRecord], test_size: float, seed: int) -> tuple[list[str], list[str]]:
    ids = [r.id for r in records]
    strat = [r.source3 for r in records]
    train_ids, test_ids = train_test_split(ids, test_size=test_size, random_state=seed,
                                           stratify=strat, shuffle=True)
    return sorted(train_ids), sorted(test_ids)


# ----------------------------------------------------------------------------- persistence

def save_records(records: list[EmailRecord], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def load_records(src: Path | None = None) -> list[EmailRecord]:
    src = src or path("emails")
    with gzip.open(src, "rt", encoding="utf-8") as fh:
        return [EmailRecord(**json.loads(line)) for line in fh]


def load_split(split: str) -> list[EmailRecord]:
    """Return the frozen 'train' or 'test' records, verifying the test-ID hash first."""
    manifest = json.loads(path("manifest").read_text(encoding="utf-8"))
    sp = manifest["split"]
    if ids_sha256(sp["test_ids"]) != sp["test_ids_sha256"]:
        raise RuntimeError("Frozen test-ID hash mismatch: the test split was modified")
    wanted = set(sp[f"{split}_ids"])
    return [r for r in load_records() if r.id in wanted]


def raw_path(record_id: str) -> Path:
    """Path of the extracted raw message for an ID such as 'spam_2/00001.317e...'."""
    subset, name = record_id.split("/", 1)
    for spec in load_config()["dataset"]["archives"]:
        if spec["subset"] == subset:
            return path("extracted_dir") / spec["file"].removesuffix(".tar.bz2") / subset / name
    raise KeyError(f"unknown subset in id {record_id!r}")


def export_public_splits(dest: Path | None = None) -> dict:
    """Write the frozen split as a small, PII-free JSON file that can be committed.

    Each entry holds only {id, subset, label, hash, split}: `id` is "<subset>/<corpus
    filename>" (a message number plus an MD5 chosen by the corpus maintainer), `hash` is
    the SHA-256 of the raw message bytes. No subject, body or address is written.
    The sorted test-ID SHA-256 is recomputed and checked against the manifest first.
    """
    dest = dest or path("splits")
    manifest = json.loads(path("manifest").read_text(encoding="utf-8"))
    sp = manifest["split"]
    if ids_sha256(sp["test_ids"]) != sp["test_ids_sha256"]:
        raise RuntimeError("Frozen test-ID hash mismatch: the test split was modified")
    split_of = {i: "train" for i in sp["train_ids"]} | {i: "test" for i in sp["test_ids"]}
    entries = [{"id": r.id, "subset": r.subset, "label": r.label, "hash": r.exact_sha256,
                "split": split_of[r.id]} for r in sorted(load_records(), key=lambda r: r.id)]
    if {e["id"] for e in entries} != set(split_of):
        raise RuntimeError("processed emails and manifest split disagree on the ID set")
    test_ids = [e["id"] for e in entries if e["split"] == "test"]
    if ids_sha256(test_ids) != sp["test_ids_sha256"]:
        raise RuntimeError("exported test IDs do not reproduce the manifest hash")
    doc = {
        "description": ("Frozen train/test split of the deduplicated SpamAssassin corpus. "
                        "id = <subset>/<corpus filename>; hash = SHA-256 of the raw message bytes; "
                        "label 0 = ham, 1 = spam. Contains no message content."),
        "seed": sp["seed"], "test_size": sp["test_size"], "stratify_on": sp["stratify_on"],
        "test_ids_sha256": sp["test_ids_sha256"],
        "counts": {s: sum(e["split"] == s for e in entries) for s in ("train", "test")},
        "emails": entries,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = json.dumps({k: v for k, v in doc.items() if k != "emails"}, indent=1)[:-2]
    rows = ",\n  ".join(json.dumps(e, separators=(",", ":")) for e in entries)
    dest.write_text(f'{head},\n "emails": [\n  {rows}\n ]\n}}\n', encoding="utf-8")
    json.loads(dest.read_text(encoding="utf-8"))  # must stay valid JSON
    return doc


def text_for_mode(r: EmailRecord, mode: str = "body_subject_only") -> str:
    if mode == "body_subject_only":
        return f"{r.subject}\n{r.body}"
    if mode == "with_selected_headers":
        hdr = "\n".join(f"{k}: {r.headers.get(k, '')}" for k in SELECTED_HEADERS)
        return f"{hdr}\n{r.subject}\n{r.body}"
    raise ValueError(f"unknown header mode {mode!r}; expected one of {HEADER_MODES}")


# ----------------------------------------------------------------------------- driver

def _count(records: Iterable, key) -> dict[str, int]:
    return dict(sorted(Counter(key(r) for r in records).items()))


def run() -> dict:
    cfg = load_config()
    records, skipped = load_corpus()
    priority = cfg["dataset"]["dedup_priority"]

    issue_types = Counter(i.split(":")[0] for r in records for i in r.issues)
    structural = {
        "raw_by_subset": _count(records, lambda r: r.subset),
        "raw_by_source3": _count(records, lambda r: r.source3),
        "non_email_files_skipped": skipped,
        "messages_with_any_issue_by_subset": _count((r for r in records if r.issues), lambda r: r.subset),
        "issue_type_counts": dict(sorted(issue_types.items())),
        "empty_body_by_subset": _count((r for r in records if not r.body.strip()), lambda r: r.subset),
        "html_only_or_html_part_by_subset": _count((r for r in records if r.has_html), lambda r: r.subset),
        "raw_bytes": {
            "min": min(r.raw_bytes for r in records),
            "median": sorted(r.raw_bytes for r in records)[len(records) // 2],
            "max": max(r.raw_bytes for r in records),
        },
    }

    deduped, dup_dropped = deduplicate(records, priority)
    final, empty_dropped = drop_empty(deduped)
    dropped = dup_dropped + empty_dropped
    reasons = Counter(d["reason"] for d in dropped)

    split_cfg = cfg["split"]
    train_ids, test_ids = stratified_split(final, split_cfg["test_size"], cfg["seed"])
    if len(test_ids) < split_cfg["min_test_emails"]:
        raise RuntimeError(f"Test split has {len(test_ids)} emails < {split_cfg['min_test_emails']}")
    assert not set(train_ids) & set(test_ids)

    by_id = {r.id: r for r in final}
    split_counts = {
        name: {
            "total": len(ids),
            "by_source3": _count((by_id[i] for i in ids), lambda r: r.source3),
            "by_subset": _count((by_id[i] for i in ids), lambda r: r.subset),
            "spam_fraction": round(sum(by_id[i].label for i in ids) / len(ids), 4),
        }
        for name, ids in (("train", train_ids), ("test", test_ids))
    }

    save_records(final, path("emails"))

    manifest_path = path("manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["structural_checks"] = structural
    manifest["dedup"] = {
        "method": ("1) exact SHA-256 of raw message bytes; 2) SHA-256 of normalized body "
                   "(no headers/timestamps; HTML tags stripped, lowercased, digit runs masked, "
                   "whitespace collapsed; Subject included when the body has < 40 letters outside "
                   "URLs; image-only HTML keyed on normalized markup). Keep "
                   "highest-priority subset copy; drop groups whose labels conflict; then drop "
                   "messages with no text."),
        "priority": priority,
        "before": len(records),
        "after": len(final),
        "dropped_by_reason": dict(sorted(reasons.items())),
        "dropped_by_subset_and_reason": {
            reason: _count((d for d in dropped if d["reason"] == reason), lambda d: d["subset"])
            for reason in sorted(reasons)
        },
        "deduplicated_by_subset": _count(final, lambda r: r.subset),
        "deduplicated_by_source3": _count(final, lambda r: r.source3),
        "dropped": dropped,
    }
    manifest["split"] = {
        "seed": cfg["seed"],
        "test_size": split_cfg["test_size"],
        "stratify_on": split_cfg["stratify_on"],
        "counts": split_counts,
        "test_ids_sha256": ids_sha256(test_ids),
        "train_ids": train_ids,
        "test_ids": test_ids,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest["dedup"].items() if k != "dropped"}, indent=2))
    print(json.dumps({k: v for k, v in manifest["split"].items() if not k.endswith("_ids")}, indent=2))
    export_public_splits()
    return manifest


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export-splits-only", action="store_true",
                    help="only (re)write the committed data/splits.json from the existing manifest")
    if ap.parse_args().export_splits_only:
        doc = export_public_splits()
        print(f"Wrote {path('splits')}: {doc['counts']}, test_ids_sha256={doc['test_ids_sha256']}")
        return
    run()


if __name__ == "__main__":
    main()
