"""Download and validate the Apache SpamAssassin public corpus archives.

Each archive is checked for HTTP 200, a non-HTML Content-Type and
`tarfile.is_tarfile()` before it is kept, then extracted with the
path-traversal-safe `filter="data"` (Python >= 3.12) or a manual check.

Usage:  python -m spam_svm.download_data [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import requests

from spam_svm.config import PROJECT_ROOT, load_config, path

USER_AGENT = "spam-svm-research/0.1 (python-requests)"
CHUNK = 1 << 16

LICENSE_NOTE = (
    "No formal licence is attached. readme.html states the corpus is offered 'as a service to "
    "spam filter developers'; 'Copyright for the text in the messages remains with the original "
    "senders'; and the mails must NOT be sent into a live email system. Raw messages are therefore "
    "kept out of version control and only used locally for research."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> dict:
    """Stream `url` to `dest` via a temp file; reject anything that is not a tar archive."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": USER_AGENT}) as r:
        status = r.status_code
        ctype = r.headers.get("Content-Type", "")
        if status != 200:
            raise RuntimeError(f"{url}: HTTP {status}")
        if "html" in ctype.lower():
            raise RuntimeError(f"{url}: got Content-Type {ctype!r}, expected an archive")
        with tmp.open("wb") as fh:
            for block in r.iter_content(CHUNK):
                fh.write(block)
    if not tarfile.is_tarfile(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{url}: downloaded file is not a valid tar archive")
    tmp.replace(dest)
    return {"http_status": status, "content_type": ctype}


def safe_extract(archive: Path, dest: Path) -> int:
    """Extract a tarball without allowing paths to escape `dest`. Returns member count."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        if sys.version_info >= (3, 12):
            tar.extractall(dest, filter="data")
        else:  # pragma: no cover - exercised only on older interpreters
            root = dest.resolve()
            for m in members:
                target = (dest / m.name).resolve()
                if root not in target.parents and target != root:
                    raise RuntimeError(f"Unsafe path in {archive.name}: {m.name}")
                if m.issym() or m.islnk():
                    raise RuntimeError(f"Link member refused in {archive.name}: {m.name}")
            tar.extractall(dest)
    return len(members)


def run(force: bool = False) -> dict:
    cfg = load_config()
    base = cfg["dataset"]["base_url"]
    archives_dir, extracted_dir = path("archives_dir"), path("extracted_dir")
    archives_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for spec in cfg["dataset"]["archives"]:
        url = base + spec["file"]
        dest = archives_dir / spec["file"]
        if dest.exists() and not force and tarfile.is_tarfile(dest):
            meta = {"http_status": None, "content_type": None, "cached": True}
            print(f"[cached]   {spec['file']}")
        else:
            print(f"[download] {url}")
            meta = {**download(url, dest), "cached": False}
        digest = sha256_file(dest)
        out_dir = extracted_dir / dest.name.removesuffix(".tar.bz2")
        n_members = safe_extract(dest, out_dir)
        rec = {
            "file": spec["file"],
            "subset": spec["subset"],
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": digest,
            "is_tarfile": tarfile.is_tarfile(dest),
            "tar_members": n_members,
            "extracted_to": out_dir.relative_to(PROJECT_ROOT).as_posix(),
            **meta,
        }
        print(f"           sha256={digest[:16]}...  bytes={rec['bytes']}  members={n_members}")
        records.append(rec)

    manifest_path = path("manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["source"] = {
        "name": "Apache SpamAssassin public corpus",
        "index_url": base,
        "readme_url": base + "readme.html",
        "license_and_permitted_use": LICENSE_NOTE,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archives": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    run(force=ap.parse_args().force)


if __name__ == "__main__":
    main()
