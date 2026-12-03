"""Analysis history in SQLite. Only measurements, input checks and notes are stored, never images."""

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.app import config


SCHEMA = """CREATE TABLE IF NOT EXISTS studies (
    id TEXT PRIMARY KEY,
    created TEXT NOT NULL,
    label TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    epoch INTEGER NOT NULL,
    plane_disagreement REAL,
    measurements TEXT NOT NULL,
    input_checks TEXT NOT NULL
)"""
EDITABLE = ("label", "note")


@contextmanager
def connect():
    config.DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.DATABASE, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:  # Commits, or rolls back on an error.
            connection.execute(SCHEMA)
            yield connection
    finally:
        connection.close()


def study_label(filename):
    """Name a study after its FLAIR file, without the sequence suffix."""
    stem = re.sub(r"\.nii(\.gz)?$", "", Path(filename or "").name, flags=re.IGNORECASE)
    return re.sub(r"[_\-. ]*flair$", "", stem, flags=re.IGNORECASE)[:80] or "Unnamed study"


def to_study(row):
    study = dict(row)
    for key in ("measurements", "input_checks"):
        study[key] = json.loads(study[key])
    return study


def add_study(label, result):
    study_id = uuid.uuid4().hex
    with connect() as connection:
        connection.execute(
            "INSERT INTO studies (id, created, label, epoch, plane_disagreement, measurements, input_checks) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (study_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), label, result["epoch"],
             result["plane_disagreement"], json.dumps(result["measurements"]), json.dumps(result["input_checks"])))
    return study_id


def find_studies(search, limit, offset):
    """Newest first. `search` matches part of a name or note."""
    pattern = "%" + re.sub(r"([\\%_])", r"\\\1", search) + "%"
    where = "WHERE label LIKE ? ESCAPE '\\' OR note LIKE ? ESCAPE '\\'"
    with connect() as connection:
        total = connection.execute(f"SELECT COUNT(*) FROM studies {where}", (pattern, pattern)).fetchone()[0]
        rows = connection.execute(f"SELECT * FROM studies {where} ORDER BY created DESC, rowid DESC LIMIT ? OFFSET ?",
                                  (pattern, pattern, limit, offset)).fetchall()
    return total, [to_study(row) for row in rows]


def get_study(study_id):
    with connect() as connection:
        row = connection.execute("SELECT * FROM studies WHERE id = ?", (study_id,)).fetchone()
    return to_study(row) if row else None


def update_study(study_id, changes):
    changes = {key: value for key, value in changes.items() if key in EDITABLE and value is not None}
    if changes:
        assignments = ", ".join(f"{key} = ?" for key in changes)  # Keys come from EDITABLE only.
        with connect() as connection:
            connection.execute(f"UPDATE studies SET {assignments} WHERE id = ?", (*changes.values(), study_id))
    return get_study(study_id)


def delete_study(study_id):
    with connect() as connection:
        return connection.execute("DELETE FROM studies WHERE id = ?", (study_id,)).rowcount > 0


def count_studies():
    with connect() as connection:
        return connection.execute("SELECT COUNT(*) FROM studies").fetchone()[0]
