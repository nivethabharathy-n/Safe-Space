"""SQLite storage (module 16). Stores NO message text, only categories, levels and feedback."""
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional


class Store:
    def __init__(self, path: Path, enabled: bool = True):
        self.enabled = enabled
        self.path = str(path)
        self._lock = threading.Lock()
        if enabled:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            with self._conn() as c:
                c.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS events(
                        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, kind TEXT NOT NULL,
                        category TEXT NOT NULL, severity TEXT NOT NULL, confidence REAL,
                        n_messages INTEGER NOT NULL, flags TEXT);
                    CREATE TABLE IF NOT EXISTS feedback(
                        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                        event_id INTEGER NOT NULL, is_correct INTEGER NOT NULL, suggested_category TEXT);
                    """
                )

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def add_event(self, kind: str, category: str, severity: str, confidence: Optional[float],
                  n_messages: int, flags: Optional[dict] = None) -> Optional[int]:
        if not self.enabled:
            return None
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO events(ts,kind,category,severity,confidence,n_messages,flags) VALUES(?,?,?,?,?,?,?)",
                (time.time(), kind, category, severity, confidence, n_messages, json.dumps(flags or {})))
            return cur.lastrowid

    def add_feedback(self, event_id: int, is_correct: bool, suggested: Optional[str]) -> bool:
        if not self.enabled:
            return False
        with self._lock, self._conn() as c:
            if not c.execute("SELECT 1 FROM events WHERE id=?", (event_id,)).fetchone():
                return False
            c.execute("INSERT INTO feedback(ts,event_id,is_correct,suggested_category) VALUES(?,?,?,?)",
                      (time.time(), event_id, int(is_correct), suggested))
            return True

    def stats(self) -> dict:
        if not self.enabled:
            return {"enabled": False}
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) n FROM events").fetchone()["n"]
            by_cat = {r["category"]: r["n"] for r in c.execute("SELECT category, COUNT(*) n FROM events GROUP BY category")}
            by_sev = {r["severity"]: r["n"] for r in c.execute("SELECT severity, COUNT(*) n FROM events GROUP BY severity")}
            by_kind = {r["kind"]: r["n"] for r in c.execute("SELECT kind, COUNT(*) n FROM events GROUP BY kind")}
            fb = c.execute("SELECT COUNT(*) n, COALESCE(SUM(is_correct),0) ok FROM feedback").fetchone()
            daily = [{"day": r["d"], "count": r["n"]} for r in c.execute(
                "SELECT date(ts,'unixepoch') d, COUNT(*) n FROM events GROUP BY d ORDER BY d DESC LIMIT 14")]
            corrections = {r["suggested_category"]: r["n"] for r in c.execute(
                "SELECT suggested_category, COUNT(*) n FROM feedback WHERE is_correct=0 AND suggested_category IS NOT NULL GROUP BY 1")}
        n_fb = fb["n"]
        return {"enabled": True, "total_events": total, "by_kind": by_kind, "by_category": by_cat,
                "by_severity": by_sev, "feedback_count": n_fb,
                "feedback_agree_rate": (round(fb["ok"] / n_fb, 3) if n_fb else None),
                "suggested_corrections": corrections, "daily": daily}
