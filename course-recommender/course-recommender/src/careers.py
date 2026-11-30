"""Career profiles (required skills with importance weights) and skill-gap analysis."""
from __future__ import annotations

CAREERS: dict[str, dict[str, float]] = {
    "Data Scientist": {"python": 1.0, "statistics": 1.0, "machine learning": 1.0, "data analysis": 1.0,
                       "visualization": 0.6, "linear algebra": 0.6, "data mining": 0.6},
    "Machine Learning Engineer": {"python": 0.8, "machine learning": 1.0, "deep learning": 1.0, "optimization": 0.8,
                                  "linear algebra": 0.8, "software engineering": 0.8, "algorithms": 0.8},
    "Software Engineer": {"programming": 0.8, "data structures": 1.0, "algorithms": 1.0, "databases": 0.8,
                          "software engineering": 1.0, "operating systems": 0.7, "web": 0.6, "oop": 0.8},
    "Data Engineer": {"databases": 1.0, "sql": 0.8, "big data": 1.0, "cloud": 1.0, "python": 0.7, "data structures": 0.7},
    "Cybersecurity Analyst": {"networking": 1.0, "security": 1.0, "cryptography": 1.0, "operating systems": 0.8,
                              "algorithms": 0.6},
    "AI Researcher": {"machine learning": 1.0, "deep learning": 1.0, "reinforcement learning": 0.8,
                      "artificial intelligence": 1.0, "optimization": 0.8, "statistics": 0.8, "linear algebra": 0.8,
                      "nlp": 0.5, "computer vision": 0.5},
}


def acquired_skills(history, courses_idx, min_grade: float = 5.0) -> set:
    """Skills taught by courses the student passed with at least `min_grade`."""
    out = set()
    for c, g in zip(history.course_id, history.grade):
        if g >= min_grade and c in courses_idx.index:
            out.update(courses_idx.loc[c, "skills"])
    return out


def skill_gap(acquired: set, career: dict[str, float]) -> dict[str, float]:
    return {s: w for s, w in career.items() if s not in acquired}


def readiness(acquired: set, career: dict[str, float]) -> float:
    tot = sum(career.values())
    return sum(w for s, w in career.items() if s in acquired) / tot if tot else 0.0


def gap_coverage(course_skills, gap: dict[str, float]) -> tuple[float, list[str]]:
    """Fraction of the (weighted) gap this course closes, and which skills it closes."""
    hit = [s for s in course_skills if s in gap]
    tot = sum(gap.values())
    return (sum(gap[s] for s in hit) / tot if tot else 0.0), hit
