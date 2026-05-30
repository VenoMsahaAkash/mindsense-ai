"""
auth.py — Simple JWT Authentication for MindSense
Endpoints: /auth/register, /auth/login
Token passed as Bearer in Authorization header or as cookie.
"""

import hashlib
import secrets
import time
import base64
import json
from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from database import get_conn

router = APIRouter(prefix="/auth", tags=["auth"])

SECRET_KEY = "mindsense-secret-change-in-production"   # change before deployment
TOKEN_TTL  = 60 * 60 * 24 * 7   # 7 days in seconds


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def make_token(user_id: int, username: str) -> str:
    """Minimal signed token (no PyJWT dependency)."""
    payload = {"user_id": user_id, "username": username, "exp": int(time.time()) + TOKEN_TTL}
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    sig = hashlib.sha256(f"{payload_b64}{SECRET_KEY}".encode()).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_token(token: str) -> dict:
    try:
        payload_b64, sig = token.rsplit(".", 1)
        expected = hashlib.sha256(f"{payload_b64}{SECRET_KEY}".encode()).hexdigest()
        if sig != expected:
            raise ValueError("bad signature")
        payload = json.loads(base64.urlsafe_b64decode(payload_b64 + "=="))
        if payload["exp"] < time.time():
            raise ValueError("expired")
        return payload
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")


def get_current_user(request: Request) -> dict:
    """Dependency — extracts user from Bearer token or cookie."""
    token = None
    auth  = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        token = auth[7:]
    if not token:
        token = request.cookies.get("ms_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return verify_token(token)


# ──────────────────────────────────────────────
# SCHEMAS
# ──────────────────────────────────────────────

class AuthRequest(BaseModel):
    username: str
    password: str


# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────

@router.post("/register")
def register(body: AuthRequest):
    if len(body.username) < 3 or len(body.password) < 6:
        raise HTTPException(400, "Username ≥3 chars, password ≥6 chars.")
    conn = get_conn()
    existing = conn.execute("SELECT id FROM users WHERE username=?", (body.username,)).fetchone()
    if existing:
        conn.close()
        raise HTTPException(400, "Username already taken.")
    conn.execute("INSERT INTO users (username, password) VALUES (?,?)",
                 (body.username, hash_password(body.password)))
    conn.commit()
    user_id = conn.execute("SELECT id FROM users WHERE username=?", (body.username,)).fetchone()["id"]
    conn.close()
    token = make_token(user_id, body.username)
    resp  = JSONResponse({"message": "Registered successfully.", "username": body.username, "token": token})
    resp.set_cookie("ms_token", token, httponly=True, max_age=TOKEN_TTL)
    return resp


@router.post("/login")
def login(body: AuthRequest):
    conn = get_conn()
    user = conn.execute("SELECT * FROM users WHERE username=?", (body.username,)).fetchone()
    conn.close()
    if not user or user["password"] != hash_password(body.password):
        raise HTTPException(401, "Invalid username or password.")
    token = make_token(user["id"], body.username)
    resp  = JSONResponse({"message": "Login successful.", "username": body.username, "token": token})
    resp.set_cookie("ms_token", token, httponly=True, max_age=TOKEN_TTL)
    return resp


@router.get("/me")
def me(user=Depends(get_current_user)):
    return {"user_id": user["user_id"], "username": user["username"]}


@router.post("/logout")
def logout():
    resp = JSONResponse({"message": "Logged out."})
    resp.delete_cookie("ms_token")
    return resp