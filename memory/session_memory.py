"""
Session Memory Manager — SQLite version
Replaces JSON file storage. Each entry is tied to a user_id + session_id.
"""

from collections import Counter
from database import get_conn


class SessionMemory:

    def __init__(self, session_id: str, user_id: int = 1):
        self.session_id = session_id
        self.user_id    = user_id          # set properly after login

    def add_entry(self, label: str, confidence: float,
                  summary: str, text_snippet: str):
        conn = get_conn()
        conn.execute("""
            INSERT INTO sessions (user_id, session_id, label, confidence, summary, text_snippet)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (self.user_id, self.session_id, label, confidence, summary, text_snippet[:100]))
        conn.commit()
        conn.close()

    def get_history(self) -> list:
        conn = get_conn()
        rows = conn.execute("""
            SELECT label, confidence, summary, text_snippet, timestamp
            FROM sessions
            WHERE user_id = ?
            ORDER BY id ASC
        """, (self.user_id,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_mood_trend(self) -> dict:
        entries = self.get_history()
        if not entries:
            return {"trend": [], "dominant_mood": None, "total_sessions": 0, "mood_counts": {}}

        labels   = [e["label"] for e in entries]
        counter  = Counter(labels)
        dominant = counter.most_common(1)[0][0]

        trend = [
            {
                "time":       e["timestamp"][:16].replace("T", " "),
                "label":      e["label"],
                "confidence": e["confidence"],
            }
            for e in entries[-10:]
        ]

        return {
            "trend":          trend,
            "dominant_mood":  dominant,
            "total_sessions": len(entries),
            "mood_counts":    dict(counter),
        }

    def clear(self):
        conn = get_conn()
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (self.user_id,))
        conn.commit()
        conn.close()