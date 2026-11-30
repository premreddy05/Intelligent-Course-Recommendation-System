"""FastAPI service.  Run:  uvicorn api.main:app --reload     (docs at /docs)"""
import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd                                           # noqa: E402
from fastapi import FastAPI, HTTPException                    # noqa: E402
from pydantic import BaseModel, Field                         # noqa: E402

from src.careers import CAREERS                               # noqa: E402
from src.pipeline import load_artifacts, train_all            # noqa: E402
from src.planner import plan_path                             # noqa: E402
from src.profile import StudentProfile                        # noqa: E402
from src.recommender import Recommender                       # noqa: E402

app = FastAPI(title="Course Recommendation & Academic Path Planning API")
_state: dict = {}


def system() -> Recommender:
    if "rec" not in _state:
        if not (ROOT / "models" / "artifacts.joblib").exists():
            train_all(ROOT / "data", ROOT / "models")
        _state["rec"] = Recommender(load_artifacts(ROOT / "models"))
    return _state["rec"]


class Taken(BaseModel):
    course_id: str
    grade: float = Field(ge=0, le=10)
    semester_idx: int = Field(ge=1)


class StudentIn(BaseModel):
    history: list[Taken] = []
    interests: list[str] = []
    career_goal: Optional[str] = None
    next_semester: int = Field(ge=1, le=12)
    k: int = 10
    min_pass_prob: float = 0.5


def _profile(b: StudentIn) -> StudentProfile:
    rec = system()
    for t in b.history:
        if t.course_id not in rec.courses.index:
            raise HTTPException(422, f"Unknown course {t.course_id}")
    if b.career_goal and b.career_goal not in CAREERS:
        raise HTTPException(422, f"Unknown career {b.career_goal}")
    h = pd.DataFrame([t.model_dump() for t in b.history], columns=["course_id", "grade", "semester_idx"])
    return StudentProfile("api", h, b.interests, b.career_goal, b.next_semester)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/courses")
def courses():
    r = system()
    return json.loads(r.courses_df.drop(columns=["skills"]).assign(
        skills=r.courses_df.skills.apply(";".join)).to_json(orient="records"))


@app.get("/careers")
def careers():
    return CAREERS


@app.post("/eligibility")
def eligibility(b: StudentIn):
    rec, p = system(), _profile(b)
    return {"eligible": rec.graph.eligible(p.completed(), p.term), "term": p.term}


@app.post("/recommend")
def recommend(b: StudentIn):
    rec, p = system(), _profile(b)
    return json.loads(rec.recommend(p, k=b.k, min_pass_prob=b.min_pass_prob).to_json(orient="records"))


@app.post("/path")
def path(b: StudentIn):
    rec, p = system(), _profile(b)
    if not p.career_goal:
        raise HTTPException(422, "career_goal is required")
    return plan_path(rec, p, p.career_goal)
