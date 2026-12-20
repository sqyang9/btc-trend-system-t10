"""Private, rotating SQLite recovery copies. Never restore or arm automatically."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time

from .common import iso, atomic, sha
from .store import Store


def require_ledger(state):
    path = state / "live.sqlite"
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("worker ledger missing; reconcile ownership, never auto-adopt")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM meta WHERE key='cohort'").fetchone():
            raise RuntimeError("missing cohort")


def snapshot(state, environment, contract):
    require_ledger(state)
    folder = state / "recovery"
    if folder.is_symlink():
        raise ValueError("linked recovery directory")
    folder.mkdir(mode=0o700, exist_ok=True)
    folder.chmod(0o700)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp) / "copy.sqlite"
        path = state / "live.sqlite"
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as src, closing(sqlite3.connect(dest)) as dst:
            src.backup(dst, pages=256)
            if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("backup integrity check failed")
            if dst.execute("SELECT environment FROM identity WHERE id=1").fetchone() != (environment,):
                raise RuntimeError("backup environment mismatch")
            # Verify the chain without opening the snapshot via Store.__init__.
            dst.row_factory = sqlite3.Row
            check = object.__new__(Store)
            check.db = dst
            journal = check.verify()
        dest.chmod(0o600)
        slot = int(time.time() // 900) % 4
        target = folder / f"slot-{slot}.sqlite"
        receipt = {"at":iso(), "sha256":sha(dest), "source":contract, "journal":journal,
                   "rule":"private evidence only; reconcile positions and orders before recovery"}
        os.replace(dest,target)
        atomic(target.with_suffix(".json"),receipt)
        return target


def start(state, environment, contract):
    def run():
        while True:
            try:
                snapshot(state, environment, contract)
                atomic(state / "backup_health.json", {"at":iso(), "ok":True})
            except Exception:
                try:
                    atomic(state / "backup_health.json", {"at":iso(), "ok":False})
                except OSError:
                    pass
            time.sleep(900)
    threading.Thread(target=run, name="ledger-backup", daemon=True).start()
