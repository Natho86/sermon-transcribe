"""Durable web job state on the application's existing config volume."""

import fcntl
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone


def now():
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "web-jobs.sqlite3"
        self.path.touch(mode=0o600, exist_ok=True)
        self.lock = None
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS records (kind TEXT, id TEXT, data TEXT NOT NULL, PRIMARY KEY (kind, id))")

    def connect(self):
        return sqlite3.connect(self.path, timeout=15)

    def claim_instance(self):
        lock = self.path.with_suffix(".lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise RuntimeError("Another web process is already using this config volume.") from None
        self.lock = lock

    def put(self, kind, record_id, data):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO records VALUES (?, ?, ?)", (kind, record_id, json.dumps(data)))

    def get(self, kind, record_id, default=None):
        with closing(self.connect()) as db:
            row = db.execute("SELECT data FROM records WHERE kind=? AND id=?", (kind, record_id)).fetchone()
        return json.loads(row[0]) if row else default

    def all(self, kind):
        with closing(self.connect()) as db:
            return {key: json.loads(data) for key, data in db.execute(
                "SELECT id, data FROM records WHERE kind=?", (kind,)
            )}

    def delete(self, kind, record_id):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM records WHERE kind=? AND id=?", (kind, record_id))
