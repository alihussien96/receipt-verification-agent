"""
Duplicate-receipt ledger.

Every accepted transaction ID is stored with who submitted it. A receipt whose
ID is already in the ledger is a re-used receipt: the caller should hold the
deposit and alert the operations team with the original submission attached.

Exact matching is the default. Fuzzy matching (string similarity over recent
IDs of the same length) catches the case where OCR misreads one digit of a
receipt that was already used; it is optional because it trades a few false
alarms for that coverage.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    trans_id     TEXT    NOT NULL UNIQUE,
    user_id      INTEGER NOT NULL,
    message_id   INTEGER,
    submitted_at TEXT    NOT NULL
);
"""


@dataclass(frozen=True)
class Match:
    trans_id: str
    user_id: int
    message_id: Optional[int]
    exact: bool
    similarity: float


class ReceiptLedger:
    def __init__(self, path: str = "receipts.db", fuzzy_threshold: Optional[float] = None,
                 fuzzy_window: int = 3000) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()
        self.fuzzy_threshold = fuzzy_threshold
        self.fuzzy_window = fuzzy_window

    def find_duplicate(self, trans_id: str) -> Optional[Match]:
        with self._lock:
            row = self._conn.execute(
                "SELECT trans_id, user_id, message_id FROM receipts WHERE trans_id = ?", (trans_id,)
            ).fetchone()
            if row:
                return Match(row[0], row[1], row[2], exact=True, similarity=1.0)
            if self.fuzzy_threshold is None:
                return None
            recent = self._conn.execute(
                "SELECT trans_id, user_id, message_id FROM receipts ORDER BY id DESC LIMIT ?",
                (self.fuzzy_window,),
            ).fetchall()
        best: Optional[Match] = None
        for stored, user_id, message_id in recent:
            if len(stored) != len(trans_id):
                continue
            ratio = SequenceMatcher(None, trans_id, stored).ratio()
            if ratio >= self.fuzzy_threshold and (best is None or ratio > best.similarity):
                best = Match(stored, user_id, message_id, exact=False, similarity=ratio)
        return best

    def check_and_record(self, trans_id: str, user_id: int,
                         message_id: Optional[int] = None) -> Optional[Match]:
        """Record the receipt if it is new; return the earlier match if it is a duplicate."""
        duplicate = self.find_duplicate(trans_id)
        if duplicate:
            return duplicate
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO receipts (trans_id, user_id, message_id, submitted_at) VALUES (?, ?, ?, ?)",
                    (trans_id, user_id, message_id, datetime.now(timezone.utc).isoformat()),
                )
                self._conn.commit()
            except sqlite3.IntegrityError:
                # Lost a race with a concurrent submission of the same receipt.
                row = self._conn.execute(
                    "SELECT trans_id, user_id, message_id FROM receipts WHERE trans_id = ?", (trans_id,)
                ).fetchone()
                return Match(row[0], row[1], row[2], exact=True, similarity=1.0)
        return None

    def close(self) -> None:
        self._conn.close()
