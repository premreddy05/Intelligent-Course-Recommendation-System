"""Course statistics, student performance features and the XGBoost training table.

All features for a (student, course, semester) row are computed ONLY from semesters
strictly before that semester, so there is no label leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PASS_MARK = 4.0
GOOD_MARK = 7.0

MODEL_FEATURES = [
    "prior_gpa", "prior_last_sem_gpa", "prior_n_courses", "prior_fail_count",
    "domain_avg", "domain_n", "prereq_mean", "prereq_min", "n_prereq_done",
    "course_level", "course_credits", "course_difficulty", "semester_idx", "is_fall",
]


# ---------------------------------------------------------------- course knowledge
def add_course_stats(courses: pd.DataFrame, enrollments: pd.DataFrame) -> pd.DataFrame:
    """Adds avg_grade, fail_rate, n_enrolled and a 0-1 difficulty score from historical results."""
    base = courses.drop(columns=[c for c in ["avg_grade", "fail_rate", "n_enrolled", "difficulty"] if c in courses],
                        errors="ignore")
    agg = enrollments.groupby("course_id").grade.agg(avg_grade="mean", n_enrolled="count")
    fail = (enrollments.grade < PASS_MARK).groupby(enrollments.course_id).mean().rename("fail_rate")
    out = base.merge(agg, on="course_id", how="left").merge(fail, on="course_id", how="left")
    level_mean = out.groupby("level").avg_grade.transform("mean")
    out["avg_grade"] = out.avg_grade.fillna(level_mean).fillna(enrollments.grade.mean())
    out["fail_rate"] = out.fail_rate.fillna(0.0)
    out["n_enrolled"] = out.n_enrolled.fillna(0).astype(int)
    raw = (10 - out.avg_grade) + 10 * out.fail_rate
    rng = raw.max() - raw.min()
    out["difficulty"] = (raw - raw.min()) / rng if rng > 0 else 0.5
    return out


# ---------------------------------------------------------------- history helpers
def attach_meta(history: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    cols = ["course_id", "grade", "semester_idx"]
    h = history[cols].copy() if len(history) else pd.DataFrame({c: [] for c in cols})
    h = h.merge(courses[["course_id", "credits", "domain"]], on="course_id", how="left")
    return h.astype({"grade": float, "semester_idx": int, "credits": float})


class HistoryStats:
    """Pre-computed aggregates of a student's history; cheap per-course feature rows."""

    def __init__(self, h: pd.DataFrame, global_mean: float):
        self.n = len(h)
        if self.n == 0:
            self.gpa = self.last = global_mean
            self.fails = 0
            self.g = self.cr = np.array([])
            self.dom = np.array([], dtype=object)
            self.latest: dict = {}
            return
        g, cr, s = h.grade.to_numpy(float), h.credits.to_numpy(float), h.semester_idx.to_numpy(int)
        self.g, self.cr, self.dom = g, cr, h.domain.to_numpy(object)
        self.gpa = float(np.average(g, weights=cr))
        m = s == s.max()
        self.last = float(np.average(g[m], weights=cr[m]))
        self.fails = int((g < PASS_MARK).sum())
        order = np.argsort(s, kind="stable")
        self.latest = dict(zip(h.course_id.to_numpy()[order], g[order]))  # most recent grade per course

    def features(self, course_id: str, sem: int, cinfo: dict, prereq_ids: dict) -> dict:
        c = cinfo[course_id]
        m = self.dom == c["domain"] if self.n else np.array([], dtype=bool)
        dom_avg = float(np.average(self.g[m], weights=self.cr[m])) if m.any() else self.gpa
        pg = [self.latest[p] for p in prereq_ids[course_id] if p in self.latest]
        return {
            "prior_gpa": self.gpa, "prior_last_sem_gpa": self.last, "prior_n_courses": self.n,
            "prior_fail_count": self.fails, "domain_avg": dom_avg, "domain_n": int(m.sum()),
            "prereq_mean": float(np.mean(pg)) if pg else self.gpa,
            "prereq_min": float(np.min(pg)) if pg else self.gpa,
            "n_prereq_done": len(pg),
            "course_level": c["level"], "course_credits": c["credits"], "course_difficulty": c["difficulty"],
            "semester_idx": sem, "is_fall": int(sem % 2 == 1),
        }


def course_info(courses: pd.DataFrame) -> dict:
    return courses.set_index("course_id")[["credits", "level", "domain", "difficulty"]].to_dict("index")


# ---------------------------------------------------------------- training table
def build_training_table(enrollments, courses, prereq_ids, global_mean) -> pd.DataFrame:
    enr = enrollments.merge(courses[["course_id", "credits", "domain"]], on="course_id")
    cinfo, rows = course_info(courses), []
    for sid, g in enr.groupby("student_id"):
        g = g.sort_values("semester_idx")
        for sem, cur in g.groupby("semester_idx"):
            st = HistoryStats(g[g.semester_idx < sem], global_mean)
            for cid, grade in zip(cur.course_id, cur.grade):
                f = st.features(cid, int(sem), cinfo, prereq_ids)
                f.update(student_id=sid, course_id=cid, grade=float(grade))
                rows.append(f)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- student-level features
def profile_features(history: pd.DataFrame, courses: pd.DataFrame, domains: list, global_mean: float) -> pd.Series:
    """Academic-performance analysis: GPA, trend, risk and domain-wise strengths/shares."""
    h = attach_meta(history, courses)
    st = HistoryStats(h, global_mean)
    out = {"gpa": st.gpa, "last_sem_gpa": st.last, "n_courses": st.n, "fail_count": st.fails}
    if st.n:
        w = h.grade * h.credits
        sem_gpa = w.groupby(h.semester_idx).sum() / h.credits.groupby(h.semester_idx).sum()
        out["trend"] = float(np.polyfit(sem_gpa.index.to_numpy(float), sem_gpa.to_numpy(), 1)[0]) if len(sem_gpa) > 1 else 0.0
        out["avg_credits_per_sem"] = float(h.credits.groupby(h.semester_idx).sum().mean())
        out["credits_passed"] = float(h.loc[h.grade >= PASS_MARK, "credits"].sum())
    else:
        out.update(trend=0.0, avg_credits_per_sem=0.0, credits_passed=0.0)
    tot = h.credits.sum() if st.n else 0.0
    for d in domains:
        m = (h.domain == d).to_numpy() if st.n else np.array([], dtype=bool)
        out[f"dom_avg_{d}"] = float(np.average(h.grade[m], weights=h.credits[m])) if m.any() else st.gpa
        out[f"dom_share_{d}"] = float(h.credits[m].sum() / tot) if tot else 0.0
    return pd.Series(out)


def cluster_columns(domains: list) -> list[str]:
    return ["gpa", "trend"] + [f"dom_avg_{d}" for d in domains] + [f"dom_share_{d}" for d in domains]


def student_feature_frame(enrollments, courses, domains, global_mean) -> pd.DataFrame:
    rows = {sid: profile_features(g[["course_id", "grade", "semester_idx"]], courses, domains, global_mean)
            for sid, g in enrollments.groupby("student_id")}
    return pd.DataFrame(rows).T
