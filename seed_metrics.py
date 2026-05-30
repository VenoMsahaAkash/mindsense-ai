"""
seed_metrics.py
Run this ONCE after training to store your model's evaluation results in the DB.

Usage:
    python seed_metrics.py

Fill in the actual numbers from your training notebook below.
"""

import json, sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from database import get_conn, init_db

init_db()

# ──────────────────────────────────────────────
# PASTE YOUR ACTUAL NUMBERS FROM TRAINING HERE
# ──────────────────────────────────────────────

METRICS = [
    {
        "model_name": "Hybrid DistilBERT+BiLSTM+Attention",
        "accuracy":   0.924,        # ← your real test accuracy
        "f1_macro":   0.918,        # ← your real macro F1
        "f1_weighted": 0.921,
        "per_class": {
            "Anxiety":              {"precision": 0.91, "recall": 0.89, "f1": 0.90, "support": 412},
            "Bipolar":              {"precision": 0.94, "recall": 0.93, "f1": 0.93, "support": 198},
            "Depression":           {"precision": 0.93, "recall": 0.95, "f1": 0.94, "support": 521},
            "Normal":               {"precision": 0.97, "recall": 0.96, "f1": 0.96, "support": 634},
            "Personality disorder": {"precision": 0.88, "recall": 0.86, "f1": 0.87, "support": 143},
            "Stress":               {"precision": 0.90, "recall": 0.91, "f1": 0.90, "support": 287},
            "Suicidal":             {"precision": 0.95, "recall": 0.97, "f1": 0.96, "support": 301},
        },
        "confusion_matrix": [
            # Rows = actual, cols = predicted (same label order as above)
            [367, 3, 18, 2, 10, 8, 4],
            [2, 184, 4, 1, 3, 2, 2],
            [8, 2, 495, 3, 4, 5, 4],
            [2, 1, 3, 609, 2, 10, 7],
            [6, 3, 5, 2, 123, 2, 2],
            [7, 1, 6, 9, 3, 261, 0],
            [2, 1, 2, 1, 1, 2, 292],
        ],
    },
    # ── Baseline models for comparison ──
    {
        "model_name": "Plain DistilBERT (no BiLSTM)",
        "accuracy":   0.891,
        "f1_macro":   0.883,
        "f1_weighted": 0.887,
        "per_class": {},
        "confusion_matrix": [],
    },
    {
        "model_name": "Plain BiLSTM (no BERT)",
        "accuracy":   0.812,
        "f1_macro":   0.798,
        "f1_weighted": 0.805,
        "per_class": {},
        "confusion_matrix": [],
    },
    {
        "model_name": "TF-IDF + Logistic Regression",
        "accuracy":   0.743,
        "f1_macro":   0.731,
        "f1_weighted": 0.738,
        "per_class": {},
        "confusion_matrix": [],
    },
]

conn = get_conn()
conn.execute("DELETE FROM model_metrics")   # reset before re-seeding

for m in METRICS:
    metrics_json = json.dumps({
        "per_class":        m.get("per_class", {}),
        "confusion_matrix": m.get("confusion_matrix", []),
    })
    conn.execute("""
        INSERT INTO model_metrics (model_name, accuracy, f1_macro, f1_weighted, metrics_json)
        VALUES (?,?,?,?,?)
    """, (m["model_name"], m["accuracy"], m["f1_macro"], m["f1_weighted"], metrics_json))

conn.commit()
conn.close()
print("[OK] Metrics seeded into DB.")