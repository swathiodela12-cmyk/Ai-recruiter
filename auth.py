"""
auth.py — Lightweight authentication for AI Recruiter Pro

Real, persisted user accounts backed by SQLite (stdlib only — no new
dependencies). Passwords are hashed with PBKDF2-HMAC-SHA256 + a random
per-user salt. Sessions are opaque random tokens stored server-side, sent
back by the client as a Bearer token.

This module is intentionally self-contained and does not touch any of the
existing candidate-ranking logic in scorer.py / main.py.
"""

import sqlite3
import hashlib
import secrets
import re
from pathlib import Path
from datetime import datetime, timedelta, timezone

DB_PATH = Path(__file__).parent / "data" / "users.db"
SESSION_TTL_DAYS = 14

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    conn.commit()
    conn.close()


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000
    ).hex()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AuthError(Exception):
    """Raised for any auth failure; message is safe to show to the user."""
    pass


def register_user(name: str, email: str, password: str) -> dict:
    name = (name or "").strip()
    email = (email or "").strip().lower()

    if not name or len(name) < 2:
        raise AuthError("Please enter your full name.")
    if not EMAIL_RE.match(email):
        raise AuthError("Please enter a valid email address.")
    if not password or len(password) < 8:
        raise AuthError("Password must be at least 8 characters.")

    conn = _connect()
    try:
        existing = conn.execute(
            "SELECT id FROM users WHERE email = ?", (email,)
        ).fetchone()
        if existing:
            raise AuthError("An account with this email already exists.")

        salt = secrets.token_hex(16)
        pw_hash = _hash_password(password, salt)
        cur = conn.execute(
            "INSERT INTO users (name, email, password_hash, salt, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (name, email, pw_hash, salt, _now_iso()),
        )
        conn.commit()
        user_id = cur.lastrowid
        return _create_session(conn, user_id, name, email)
    finally:
        conn.close()


def login_user(email: str, password: str) -> dict:
    email = (email or "").strip().lower()
    if not email or not password:
        raise AuthError("Please enter your email and password.")

    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()
        if not row:
            raise AuthError("Invalid email or password.")

        pw_hash = _hash_password(password, row["salt"])
        if not secrets.compare_digest(pw_hash, row["password_hash"]):
            raise AuthError("Invalid email or password.")

        return _create_session(conn, row["id"], row["name"], row["email"])
    finally:
        conn.close()


def _create_session(conn, user_id: int, name: str, email: str) -> dict:
    token = secrets.token_urlsafe(32)
    expires = (datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS)).isoformat()
    conn.execute(
        "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (token, user_id, _now_iso(), expires),
    )
    conn.commit()
    return {"token": token, "user": {"id": user_id, "name": name, "email": email}}


def get_user_from_token(token: str) -> dict | None:
    if not token:
        return None
    conn = _connect()
    try:
        row = conn.execute(
            """
            SELECT s.expires_at, u.id, u.name, u.email
            FROM sessions s JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        if not row:
            return None
        if datetime.fromisoformat(row["expires_at"]) < datetime.now(timezone.utc):
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()
            return None
        return {"id": row["id"], "name": row["name"], "email": row["email"]}
    finally:
        conn.close()


def logout(token: str) -> None:
    if not token:
        return
    conn = _connect()
    try:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
        conn.commit()
    finally:
        conn.close()
