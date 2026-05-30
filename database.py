"""
database.py — SQLite setup for MindSense
Replaces JSON file storage with a proper database.
Tables:
  - users         : registered users (auth)
  - sessions      : per-user session entries (mood history)
  - model_metrics : stored evaluation metrics for /metrics endpoint
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mindsense.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    c = conn.cursor()

    # Users table
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            username   TEXT    UNIQUE NOT NULL,
            password   TEXT    NOT NULL,
            created_at TEXT    DEFAULT (datetime('now'))
        )
    """)

    # Sessions / mood history table
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id      INTEGER NOT NULL,
            session_id   TEXT    NOT NULL,
            label        TEXT,
            confidence   REAL,
            summary      TEXT,
            text_snippet TEXT,
            timestamp    TEXT    DEFAULT (datetime('now')),
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    # Model metrics table (populated once from your training notebook)
    c.execute("""
        CREATE TABLE IF NOT EXISTS model_metrics (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            accuracy   REAL,
            f1_macro   REAL,
            f1_weighted REAL,
            metrics_json TEXT,      -- full per-class report as JSON
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)

    conn.commit()
    conn.close()
    print("[DB] SQLite initialised →", DB_PATH)