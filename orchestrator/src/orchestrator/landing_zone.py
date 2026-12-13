"""Landing zone helpers for the ``data/incoming/`` drop-zone and its manifest.

The landing zone is the *only* ingress into the medallion pipeline. Producers
(simulation feed today, real sources tomorrow) drop CSV files into
``data/incoming/<table>/`` and append one JSON line per file to
``data/incoming/_manifest.jsonl``. Bronze assets consume manifest entries with
``status == "pending"`` and mark them ``"uploaded"`` after copying to RustFS.

The manifest records *what arrived* — it never records simulation regimes or
other control-plane labels (those live in ``simulation/scenarios/*.yaml``).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INCOMING_ROOT = PROJECT_ROOT / "data" / "incoming"

#: table name -> subdirectory under ``data/incoming/``
TABLE_DIRS = {
    "sales": "sales",
    "oil": "oil",
    "stores": "stores",
    "transactions": "transactions",
    "holidays_events": "holidays_events",
}

MANIFEST_NAME = "_manifest.jsonl"
STATUS_PENDING = "pending"
STATUS_UPLOADED = "uploaded"


def incoming_root(project_root: Path | None = None) -> Path:
    root = project_root or PROJECT_ROOT
    return root / "data" / "incoming"


def manifest_path(incoming_dir: Path | None = None) -> Path:
    return (incoming_dir or incoming_root()) / MANIFEST_NAME


def ensure_incoming_dirs(
    incoming_dir: Path | None = None,
    tables: Iterable[str] | None = None,
) -> Path:
    root = incoming_dir or incoming_root()
    root.mkdir(parents=True, exist_ok=True)
    for table in tables or TABLE_DIRS:
        (root / TABLE_DIRS[table]).mkdir(parents=True, exist_ok=True)
    return root


def _entry_id(entry: dict[str, Any]) -> str:
    import hashlib

    raw = "|".join(
        str(entry.get(k, ""))
        for k in ("scenario", "step", "table", "source", "dest")
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def append_manifest(
    entries: list[dict[str, Any]],
    incoming_dir: Path | None = None,
) -> None:
    path = manifest_path(incoming_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamped = []
    for entry in entries:
        item = dict(entry)
        item.setdefault("id", _entry_id(item))
        item.setdefault("ts", datetime.now(timezone.utc).isoformat())
        item.setdefault("status", STATUS_PENDING)
        stamped.append(item)
    with path.open("a", encoding="utf-8") as stream:
        for item in stamped:
            stream.write(json.dumps(item, sort_keys=True) + "\n")


def read_manifest(incoming_dir: Path | None = None) -> list[dict[str, Any]]:
    path = manifest_path(incoming_dir)
    if not path.is_file():
        return []
    entries = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def rewrite_manifest(
    entries: list[dict[str, Any]],
    incoming_dir: Path | None = None,
) -> None:
    path = manifest_path(incoming_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for entry in entries:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def mark_uploaded(
    uploads: list[dict[str, Any]],
    incoming_dir: Path | None = None,
) -> None:
    """Mark manifest entries as uploaded.

    ``uploads`` items must contain ``id`` and ``s3_key``.
    """
    by_id = {item["id"]: item["s3_key"] for item in uploads}
    if not by_id:
        return
    entries = read_manifest(incoming_dir)
    now = datetime.now(timezone.utc).isoformat()
    changed = False
    for entry in entries:
        entry_id = entry.get("id")
        if entry_id in by_id:
            entry["status"] = STATUS_UPLOADED
            entry["s3_keys"] = [by_id[entry_id]]
            entry["uploaded_at"] = now
            changed = True
    if changed:
        rewrite_manifest(entries, incoming_dir)


def pending_entries(
    table: str,
    window_key: str | None = None,
    incoming_dir: Path | None = None,
) -> list[dict[str, Any]]:
    entries = [
        e
        for e in read_manifest(incoming_dir)
        if e.get("table") == table and e.get("status") == STATUS_PENDING
    ]
    if window_key is not None:
        entries = [e for e in entries if e.get("window_key") == window_key]
    return entries


def entries_for_table(
    table: str,
    window_key: str | None = None,
    incoming_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """All manifest entries for a table (any status) — used by contract checks."""
    entries = [e for e in read_manifest(incoming_dir) if e.get("table") == table]
    if window_key is not None:
        entries = [e for e in entries if e.get("window_key") == window_key]
    return entries


@dataclass(frozen=True)
class ManifestEntrySpec:
    """Spec used by producers before an entry is appended."""

    scenario: str
    step: int
    window_key: str
    table: str
    source: str
    dest: str
