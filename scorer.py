"""
scorer.py — Core candidate scoring engine for India Runs Data & AI Challenge

Scoring components (all weighted, total normalized to 0–1):
  1. Skills match        — AI/ML core skills, proficiency, endorsements, duration
  2. Title & career      — current title relevance, career trajectory
  3. Experience years    — sweet-spot curve (5–12 yrs ideal for senior ML role)
  4. Education           — tier + relevant field of study
  5. Redrob signals      — platform behaviour signals (open_to_work, response rate, etc.)
  6. Assessment scores   — actual skill-test results on platform
"""

import json
import re
from pathlib import Path

# ── Target role definition (from job_description.docx) ──────────────────────
TARGET_TITLES = {
    "senior machine learning engineer", "ml engineer", "senior ml engineer",
    "ai engineer", "senior ai engineer", "data scientist", "senior data scientist",
    "machine learning scientist", "research engineer", "applied scientist",
    "nlp engineer", "llm engineer", "ai researcher",
}

CORE_AI_SKILLS = {
    "python", "machine learning", "deep learning", "nlp", "natural language processing",
    "llm", "large language models", "rag", "retrieval augmented generation",
    "pytorch", "tensorflow", "transformers", "hugging face", "langchain",
    "generative ai", "computer vision", "reinforcement learning",
    "mlops", "model deployment", "vector databases", "embeddings",
    "kubernetes", "docker", "aws", "gcp", "azure",
}

BONUS_SKILLS = {
    "spark", "airflow", "kafka", "sql", "pyspark", "dbt", "ray",
    "fastapi", "flask", "redis", "elasticsearch", "faiss",
    "scikit-learn", "xgboost", "lightgbm",
}

PREFERRED_FIELDS = {
    "computer science", "machine learning", "artificial intelligence",
    "data science", "statistics", "mathematics", "information technology",
    "electrical engineering", "electronics",
}

PROFICIENCY_WEIGHT = {"expert": 1.0, "advanced": 0.8, "intermediate": 0.55, "beginner": 0.3}

# ── Helper ───────────────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    return text.lower().strip() if text else ""


def _title_score(candidate: dict) -> float:
    """0–1: how well current title matches target role."""
    title = _norm(candidate.get("profile", {}).get("current_title", ""))
    for t in TARGET_TITLES:
        if t in title or title in t:
            return 1.0
    # Partial credit
    keywords = {"machine learning", "ml", "ai", "data science", "nlp", "deep learning",
                "llm", "research", "applied", "engineer"}
    hits = sum(1 for kw in keywords if kw in title)
    return min(hits * 0.25, 0.85)


def _skills_score(candidate: dict) -> float:
    """0–1: quality-weighted skill match."""
    skills = candidate.get("skills", [])
    if not skills:
        return 0.0

    core_hit = 0.0
    bonus_hit = 0.0
    total_core = len(CORE_AI_SKILLS)

    for skill in skills:
        name = _norm(skill.get("name", ""))
        prof = PROFICIENCY_WEIGHT.get(skill.get("proficiency", ""), 0.3)
        endorse_bonus = min(skill.get("endorsements", 0) / 50, 0.2)
        duration_bonus = min(skill.get("duration_months", 0) / 60, 0.15)
        quality = prof + endorse_bonus + duration_bonus

        if name in CORE_AI_SKILLS:
            core_hit += quality
        elif name in BONUS_SKILLS:
            bonus_hit += quality * 0.4

    score = (core_hit / total_core) * 0.85 + min(bonus_hit / 5, 0.15)
    return min(score, 1.0)


def _experience_score(candidate: dict) -> float:
    """0–1: sweet-spot curve. 5–12 years is ideal for a senior ML role."""
    yrs = candidate.get("profile", {}).get("years_of_experience", 0)
    if yrs < 2:
        return yrs / 2 * 0.4
    elif yrs < 5:
        return 0.4 + (yrs - 2) / 3 * 0.4
    elif yrs <= 12:
        return 0.8 + (yrs - 5) / 7 * 0.2
    else:
        # Slight decay for very senior — might be overqualified
        return max(1.0 - (yrs - 12) / 30, 0.65)


def _education_score(candidate: dict) -> float:
    """0–1: education tier + field relevance."""
    education = candidate.get("education", [])
    if not education:
        return 0.3  # Don't penalise too hard — experience matters more

    tier_map = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.5, "tier_4": 0.3, "unknown": 0.4}
    best = 0.0
    for edu in education:
        tier = tier_map.get(edu.get("tier", "unknown"), 0.4)
        field = _norm(edu.get("field_of_study", ""))
        field_bonus = 0.15 if any(f in field for f in PREFERRED_FIELDS) else 0.0
        degree = _norm(edu.get("degree", ""))
        degree_bonus = 0.1 if any(d in degree for d in ["phd", "m.tech", "m.sc", "master"]) else 0.0
        best = max(best, min(tier + field_bonus + degree_bonus, 1.0))
    return best


def _redrob_signals_score(candidate: dict) -> float:
    """0–1: platform signals score."""
    s = candidate.get("redrob_signals", {})
    if not s:
        return 0.3

    score = 0.0

    # Open to work — critical signal
    score += 0.25 if s.get("open_to_work_flag", False) else 0.0

    # Profile completeness
    score += s.get("profile_completeness_score", 0) / 100 * 0.15

    # Recruiter responsiveness
    rr = s.get("recruiter_response_rate", 0)
    score += rr * 0.15

    # Interview commitment
    ic = s.get("interview_completion_rate", 0)
    score += ic * 0.1

    # GitHub activity (skip -1 = no github)
    gh = s.get("github_activity_score", -1)
    if gh >= 0:
        score += gh / 100 * 0.15

    # Verifications
    verified = sum([
        s.get("verified_email", False),
        s.get("verified_phone", False),
        s.get("linkedin_connected", False),
    ])
    score += verified / 3 * 0.1

    # Notice period — shorter is better (up to 90d is ok)
    np_days = s.get("notice_period_days", 90)
    score += max(0, (90 - np_days) / 90) * 0.05

    # Offer acceptance rate (skip -1 = no history)
    oar = s.get("offer_acceptance_rate", -1)
    if oar >= 0:
        score += oar * 0.05

    return min(score, 1.0)


def _assessment_score(candidate: dict) -> float:
    """0–1: skill assessment test results."""
    assessments = candidate.get("redrob_signals", {}).get("skill_assessment_scores", {})
    if not assessments:
        return 0.3  # Neutral if no assessments taken

    relevant_scores = []
    for skill, score in assessments.items():
        if _norm(skill) in CORE_AI_SKILLS:
            relevant_scores.append(score)
        else:
            relevant_scores.append(score * 0.5)

    return min(sum(relevant_scores) / max(len(relevant_scores) * 100, 1), 1.0)


# ── Main scoring function ────────────────────────────────────────────────────

WEIGHTS = {
    "skills":     0.35,
    "title":      0.20,
    "experience": 0.15,
    "signals":    0.15,
    "education":  0.10,
    "assessment": 0.05,
}


def calculate_score(candidate: dict) -> dict:
    """Return dict with composite score (0–1) and per-component breakdown."""
    components = {
        "skills":     _skills_score(candidate),
        "title":      _title_score(candidate),
        "experience": _experience_score(candidate),
        "signals":    _redrob_signals_score(candidate),
        "education":  _education_score(candidate),
        "assessment": _assessment_score(candidate),
    }
    composite = sum(components[k] * WEIGHTS[k] for k in components)
    return {"composite": round(composite, 6), "components": components}


def build_reasoning(candidate: dict, rank: int, score_data: dict) -> str:
    """Generate the 'reasoning' field required by the submission spec."""
    p = candidate.get("profile", {})
    s = candidate.get("redrob_signals", {})
    comps = score_data["components"]

    title = p.get("current_title", "Unknown")
    yrs = p.get("years_of_experience", 0)
    rr = s.get("recruiter_response_rate", 0)
    gh = s.get("github_activity_score", -1)

    skills = [sk.get("name", "") for sk in candidate.get("skills", [])
              if _norm(sk.get("name", "")) in CORE_AI_SKILLS][:5]
    skill_str = ", ".join(skills) if skills else "general"

    gh_part = f"; GitHub {int(gh)}/100" if gh >= 0 else ""
    return (
        f"{title} | {yrs:.1f} yrs exp | "
        f"Skills: {skill_str} | "
        f"Response rate {rr:.0%}{gh_part} | "
        f"Skill score {comps['skills']:.2f}, "
        f"Signal score {comps['signals']:.2f}"
    )


# ── Batch processing ─────────────────────────────────────────────────────────

def rank_candidates(data_path: str = "data/candidates.jsonl", top_n: int = None):
    """Read JSONL, score all candidates, return sorted list."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
                score_data = calculate_score(candidate)
                results.append({
                    "candidate": candidate,
                    "score_data": score_data,
                    "composite": score_data["composite"],
                })
            except json.JSONDecodeError:
                continue

    # Sort: score descending, then candidate_id ascending for tie-breaking
    results.sort(key=lambda x: (-x["composite"], x["candidate"]["candidate_id"]))
    return results[:top_n] if top_n else results
