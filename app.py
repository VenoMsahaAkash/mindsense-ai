"""
MindSense Agentic — FastAPI Backend
Hybrid Model + Multi-Agent AI Pipeline (Gemini)

Upgrades over v1:
  ✅ Fix 1 — SQLite database (replaces JSON files)
  ✅ Fix 2 — JWT Authentication (register/login/protected routes)
  ✅ Fix 3 — /metrics endpoint (accuracy, F1, confusion matrix, comparison)
  ✅ Fix 4 — Gemini fallback message (graceful degradation)
  ✅ Fix 5 — /metrics includes model comparison table
"""

import re, json, os, sys, asyncio
import torch
import torch.nn as nn
import numpy as np
from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel
import uvicorn

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from agents.agent_pipeline import AgentOrchestrator
from memory.session_memory import SessionMemory
from database import init_db, get_conn
from auth import router as auth_router, get_current_user

# ──────────────────────────────────────────────
# INIT DB
# ──────────────────────────────────────────────

init_db()

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────

MODEL_PATH = "model/hybrid_full_model.pth"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL_META = {
    "Anxiety":              {"emoji": "😰", "color": "#f59e0b", "bg": "rgba(245,158,11,0.15)"},
    "Bipolar":              {"emoji": "🔄", "color": "#8b5cf6", "bg": "rgba(139,92,246,0.15)"},
    "Depression":           {"emoji": "😔", "color": "#3b82f6", "bg": "rgba(59,130,246,0.15)"},
    "Normal":               {"emoji": "✅", "color": "#10b981", "bg": "rgba(16,185,129,0.15)"},
    "Personality disorder": {"emoji": "🧩", "color": "#ec4899", "bg": "rgba(236,72,153,0.15)"},
    "Stress":               {"emoji": "😤", "color": "#f97316", "bg": "rgba(249,115,22,0.15)"},
    "Suicidal":             {"emoji": "⚠️",  "color": "#ef4444", "bg": "rgba(239,68,68,0.15)"},
}

# ──────────────────────────────────────────────
# MODEL ARCHITECTURE
# ──────────────────────────────────────────────

class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Linear(hidden_dim * 2, 1)
    def forward(self, lstm_output):
        weights = torch.softmax(self.attention(lstm_output), dim=1)
        context = torch.sum(weights * lstm_output, dim=1)
        return context, weights


class HybridMentalHealthModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.bert      = AutoModel.from_pretrained("distilbert-base-uncased")
        self.bilstm    = nn.LSTM(768, 128, num_layers=1, batch_first=True, bidirectional=True)
        self.attention = AttentionLayer(128)
        self.dropout   = nn.Dropout(0.3)
        self.fc        = nn.Linear(256, num_classes)

    def forward(self, input_ids, attention_mask):
        bert_out    = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq_out     = bert_out.last_hidden_state
        lstm_out, _ = self.bilstm(seq_out)
        ctx, attn   = self.attention(lstm_out)
        out         = self.dropout(ctx)
        return self.fc(out), attn

# ──────────────────────────────────────────────
# LOAD MODEL
# ──────────────────────────────────────────────

checkpoint   = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
MULTI_LABELS = checkpoint["labels"]
MAX_LEN      = checkpoint["max_len"]

TOKENIZER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "hybrid_tokenizer")
print(f"[INFO] Loading tokenizer: {TOKENIZER_PATH}")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

model = HybridMentalHealthModel(num_classes=len(MULTI_LABELS)).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print(f"[INFO] Model loaded | Labels: {MULTI_LABELS} | Device: {DEVICE}")

# ──────────────────────────────────────────────
# AGENTS
# ──────────────────────────────────────────────

orchestrator = AgentOrchestrator()

# ──────────────────────────────────────────────
# PREDICTION
# ──────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def predict(text: str) -> dict:
    cleaned  = clean_text(text)
    encoding = tokenizer(cleaned, truncation=True, padding='max_length',
                         max_length=MAX_LEN, return_tensors='pt')
    input_ids      = encoding['input_ids'].to(DEVICE)
    attention_mask = encoding['attention_mask'].to(DEVICE)

    with torch.no_grad():
        logits, _ = model(input_ids, attention_mask)
        probs     = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx   = int(np.argmax(probs))
    pred_label = MULTI_LABELS[pred_idx]
    confidence = float(probs[pred_idx])
    meta       = LABEL_META.get(pred_label, {"emoji":"❓","color":"#6b7280","bg":"rgba(107,114,128,0.15)"})

    all_scores = [
        {
            "label":      lbl,
            "score":      round(float(p), 4),
            "percentage": round(float(p) * 100, 1),
            **LABEL_META.get(lbl, {"emoji":"❓","color":"#6b7280","bg":"rgba(107,114,128,0.15)"})
        }
        for lbl, p in sorted(zip(MULTI_LABELS, probs), key=lambda x: -x[1])
    ]

    return {
        "label":      pred_label,
        "confidence": round(confidence * 100, 1),
        "all_scores": all_scores,
        **meta,
    }

# ──────────────────────────────────────────────
# FASTAPI
# ──────────────────────────────────────────────

app = FastAPI(title="MindSense Agentic")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Register auth routes
app.include_router(auth_router)


# ──────────────────────────────────────────────
# SCHEMAS
# ──────────────────────────────────────────────

class AnalyseRequest(BaseModel):
    text:       str
    session_id: str = "default"


class ChatRequest(BaseModel):
    text:       str
    session_id: str = "default"


# ──────────────────────────────────────────────
# PAGES
# ──────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/metrics-page", response_class=HTMLResponse)
async def metrics_page(request: Request):
    return templates.TemplateResponse("metrics.html", {"request": request})


# ──────────────────────────────────────────────
# FIX 2 — PROTECTED PREDICT / ANALYSE ROUTES
# Auth is optional on these — pass token for user-linked history,
# or omit for anonymous use (user_id defaults to 1 = guest).
# ──────────────────────────────────────────────

def get_optional_user(request: Request) -> dict:
    """Returns user dict if authenticated, else guest."""
    try:
        return get_current_user(request)
    except HTTPException:
        return {"user_id": 1, "username": "guest"}


@app.post("/predict")
async def predict_endpoint(payload: AnalyseRequest, request: Request):
    if not payload.text.strip():
        return JSONResponse(status_code=400, content={"error": "Empty input."})
    result = predict(payload.text)
    return JSONResponse(content=result)


@app.post("/analyse")
async def analyse_endpoint(payload: AnalyseRequest, request: Request):
    if not payload.text.strip():
        return JSONResponse(status_code=400, content={"error": "Empty input."})

    user       = get_optional_user(request)
    prediction = predict(payload.text)
    memory     = SessionMemory(payload.session_id, user_id=user["user_id"])
    history    = memory.get_history()

    result = await orchestrator.run_analysis(payload.text, prediction, history)
    result["prediction"] = prediction
    return JSONResponse(content=result)


@app.post("/therapy/stream")
async def therapy_stream(payload: ChatRequest, request: Request):
    if not payload.text.strip():
        return JSONResponse(status_code=400, content={"error": "Empty input."})

    user       = get_optional_user(request)
    prediction = predict(payload.text)
    memory     = SessionMemory(payload.session_id, user_id=user["user_id"])
    history    = memory.get_history()

    analysis_result = await orchestrator.run_analysis(payload.text, prediction, history)
    analysis        = analysis_result.get("analysis", {})

    full_response = []

    async def generate():
        # FIX 4 — Gemini fallback: if agent returns unavailable message, stream a graceful note
        got_real_content = False
        async for token in orchestrator.stream_therapy(
            payload.text, prediction["label"], analysis, history
        ):
            if "[Agent unavailable" in token or "[Streaming unavailable" in token:
                yield ("⚠️ The AI therapy agent is temporarily unavailable. "
                       "Your mental health classification is still shown above. "
                       "Please try again in a moment or consult a professional if urgent.")
                return
            got_real_content = True
            full_response.append(token)
            yield token

        if got_real_content:
            response_text = "".join(full_response)
            summary = await orchestrator.summarize_session(
                payload.text, prediction["label"], response_text
            )
            memory.add_entry(
                label        = prediction["label"],
                confidence   = prediction["confidence"],
                summary      = summary,
                text_snippet = payload.text,
            )

    return StreamingResponse(generate(), media_type="text/plain")


# ──────────────────────────────────────────────
# FIX 3 — METRICS ENDPOINT
# ──────────────────────────────────────────────

@app.get("/metrics")
async def get_metrics():
    """Returns all stored model evaluation metrics (accuracy, F1, confusion matrix, comparison)."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT model_name, accuracy, f1_macro, f1_weighted, metrics_json FROM model_metrics ORDER BY accuracy DESC"
    ).fetchall()
    conn.close()

    if not rows:
        return JSONResponse(content={
            "error": "No metrics found. Run seed_metrics.py first.",
            "models": []
        })

    models = []
    for row in rows:
        m = dict(row)
        try:
            m["details"] = json.loads(m.pop("metrics_json"))
        except Exception:
            m["details"] = {}
        models.append(m)

    # Mark best model
    best_acc = max(m["accuracy"] for m in models)
    for m in models:
        m["is_best"] = (m["accuracy"] == best_acc)

    return JSONResponse(content={"models": models})


# ──────────────────────────────────────────────
# HISTORY ROUTES (now user-isolated via SQLite)
# ──────────────────────────────────────────────

@app.get("/history/{session_id}")
async def get_history(session_id: str, request: Request):
    user   = get_optional_user(request)
    memory = SessionMemory(session_id, user_id=user["user_id"])
    return JSONResponse(content=memory.get_mood_trend())


@app.delete("/history/{session_id}")
async def clear_history(session_id: str, request: Request):
    user   = get_optional_user(request)
    memory = SessionMemory(session_id, user_id=user["user_id"])
    memory.clear()
    return JSONResponse(content={"status": "cleared"})


@app.get("/health")
async def health():
    return {"status": "ok", "device": str(DEVICE), "labels": MULTI_LABELS}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)