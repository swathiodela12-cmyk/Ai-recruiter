"""
server.py — FastAPI backend for AI Recruiter Pro

Serves the HTML frontend at / and exposes a REST API.

Run:   python server.py
Open:  http://localhost:8000
Docs:  http://localhost:8000/docs
"""

import json
import csv
import io
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Header
from fastapi.responses import FileResponse, StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from scorer import rank_candidates, calculate_score, build_reasoning, WEIGHTS
import auth

app = FastAPI(
    title="AI Recruiter Pro API",
    description="India Runs Data & AI Challenge — Candidate Ranking Engine",
    version="1.0.0",
)

auth.init_db()


# ── Auth models ────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


def _bearer_token(authorization: str | None) -> str | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    return authorization.split(" ", 1)[1].strip()


# ── Auth routes ───────────────────────────────────────────────────────────

@app.post("/api/auth/register")
def api_register(body: RegisterRequest):
    try:
        return auth.register_user(body.name, body.email, body.password)
    except auth.AuthError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/auth/login")
def api_login(body: LoginRequest):
    try:
        return auth.login_user(body.email, body.password)
    except auth.AuthError as e:
        raise HTTPException(status_code=401, detail=str(e))


@app.post("/api/auth/logout")
def api_logout(authorization: str | None = Header(default=None)):
    auth.logout(_bearer_token(authorization))
    return {"message": "Logged out"}


@app.get("/api/auth/me")
def api_me(authorization: str | None = Header(default=None)):
    user = auth.get_user_from_token(_bearer_token(authorization))
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {"user": user}

# ── Helpers ──────────────────────────────────────────────────────────────────

def _data_path():
    if Path("data/candidates.jsonl").exists():
        return "data/candidates.jsonl"
    if Path("data/sample_candidates.json").exists():
        return "data/sample_candidates.json"
    raise FileNotFoundError("No data file found in data/ folder")


def _load_sample():
    with open("data/sample_candidates.json", "r", encoding="utf-8") as f:
        candidates = json.load(f)
    results = []
    for c in candidates:
        sd = calculate_score(c)
        results.append({"candidate": c, "score_data": sd, "composite": sd["composite"]})
    results.sort(key=lambda x: (-x["composite"], x["candidate"]["candidate_id"]))
    return results


# ── API Routes ────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "data_file": Path("data/candidates.jsonl").exists(),
        "sample_file": Path("data/sample_candidates.json").exists(),
        "submission_ready": Path("output/final_submission.csv").exists(),
    }


@app.get("/api/weights")
def get_weights():
    return WEIGHTS


@app.get("/api/candidates/top")
def get_top_candidates(limit: int = Query(100, le=100, ge=1), use_sample: bool = False):
    """Return top N ranked candidates."""
    try:
        if use_sample or not Path("data/candidates.jsonl").exists():
            ranked = _load_sample()
        else:
            ranked = rank_candidates("data/candidates.jsonl", top_n=limit)

        max_score = ranked[0]["composite"] if ranked else 1.0
        results = []
        for rank, item in enumerate(ranked[:limit], 1):
            c = item["candidate"]
            p = c.get("profile", {})
            s = c.get("redrob_signals", {})
            skills = [sk.get("name", "") for sk in c.get("skills", [])[:6]]
            results.append({
                "rank": rank,
                "candidate_id": c["candidate_id"],
                "score": round(item["composite"] / max_score, 4),
                "name": p.get("anonymized_name", ""),
                "title": p.get("current_title", ""),
                "years_of_experience": p.get("years_of_experience", 0),
                "location": p.get("location", ""),
                "country": p.get("country", ""),
                "open_to_work": s.get("open_to_work_flag", False),
                "github_score": s.get("github_activity_score", -1),
                "recruiter_response_rate": s.get("recruiter_response_rate", 0),
                "notice_period_days": s.get("notice_period_days", 0),
                "top_skills": skills,
                "score_components": item["score_data"]["components"],
                "reasoning": build_reasoning(c, rank, item["score_data"]),
            })
        return {"total_ranked": len(ranked), "returned": len(results), "results": results}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/candidates/{candidate_id}")
def get_candidate_detail(candidate_id: str):
    """Full profile + score breakdown for a single candidate."""
    data_path = "data/sample_candidates.json" if not Path("data/candidates.jsonl").exists() else "data/candidates.jsonl"

    if data_path.endswith(".json"):
        with open(data_path, "r", encoding="utf-8") as f:
            candidates = json.load(f)
        for c in candidates:
            if c["candidate_id"] == candidate_id:
                sd = calculate_score(c)
                return {**c, "score_data": sd}
    else:
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                if c["candidate_id"] == candidate_id:
                    sd = calculate_score(c)
                    return {**c, "score_data": sd}

    raise HTTPException(status_code=404, detail=f"Candidate {candidate_id} not found")


@app.post("/api/submission/generate")
def generate_submission_api(use_sample: bool = False):
    """Generate final_submission.csv and save to output/."""
    try:
        if use_sample or not Path("data/candidates.jsonl").exists():
            ranked = _load_sample()
        else:
            ranked = rank_candidates("data/candidates.jsonl")

        max_score = ranked[0]["composite"] if ranked else 1.0
        top = ranked[:100]

        Path("output").mkdir(exist_ok=True)
        out = "output/final_submission.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["candidate_id", "rank", "score", "reasoning"])
            for rank, item in enumerate(top, 1):
                c = item["candidate"]
                norm = round(item["composite"] / max_score, 4)
                reason = build_reasoning(c, rank, item["score_data"])
                w.writerow([c["candidate_id"], rank, norm, reason])

        return {"message": "Generated", "rows": len(top), "file": out}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/submission/download")
def download_submission():
    """Download generated submission CSV."""
    path = "output/final_submission.csv"
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail="Not generated yet — POST /api/submission/generate first."
        )
    return FileResponse(path, media_type="text/csv", filename="final_submission.csv")


@app.get("/api/submission/stream")
def stream_submission(use_sample: bool = False):
    """Stream submission CSV directly without saving to disk."""
    try:
        if use_sample or not Path("data/candidates.jsonl").exists():
            ranked = _load_sample()
        else:
            ranked = rank_candidates("data/candidates.jsonl")

        max_score = ranked[0]["composite"] if ranked else 1.0

        def generate():
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["candidate_id", "rank", "score", "reasoning"])
            yield buf.getvalue()
            for rank, item in enumerate(ranked[:100], 1):
                buf = io.StringIO()
                c = item["candidate"]
                norm = round(item["composite"] / max_score, 4)
                reason = build_reasoning(c, rank, item["score_data"])
                w = csv.writer(buf)
                w.writerow([c["candidate_id"], rank, norm, reason])
                yield buf.getvalue()

        return StreamingResponse(
            generate(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=final_submission.csv"},
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ── Serve HTML frontend ───────────────────────────────────────────────────────
# "/"          -> Login page (entry point)
# "/register"  -> Registration page
# "/dashboard" -> Existing dashboard (unchanged features), client-side guarded
#                 by a valid session token in localStorage

app.mount("/static", StaticFiles(directory="static"), name="static")


def _serve(filename: str) -> HTMLResponse:
    html = Path("static") / filename
    if html.exists():
        return HTMLResponse(content=html.read_text(encoding="utf-8"))
    return HTMLResponse(f"<h2>Missing static/{filename}</h2>", status_code=500)


@app.get("/", response_class=HTMLResponse)
def root():
    return _serve("login.html")


@app.get("/login", response_class=HTMLResponse)
def login_page():
    return _serve("login.html")


@app.get("/register", response_class=HTMLResponse)
def register_page():
    return _serve("register.html")


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page():
    return _serve("index.html")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🤖  AI Recruiter Pro — Full Stack Server")
    print("─" * 42)
    print("  Frontend : http://localhost:8000")
    print("  API docs : http://localhost:8000/docs")
    print("─" * 42 + "\n")
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
