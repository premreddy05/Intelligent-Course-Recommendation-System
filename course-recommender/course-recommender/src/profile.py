"""Student Profile module."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import pandas as pd

PASS_MARK = 4.0


def term_of(semester_idx: int) -> str:
    return "Fall" if semester_idx % 2 == 1 else "Spring"


@dataclass
class StudentProfile:
    student_id: str
    history: pd.DataFrame            # columns: course_id, grade, semester_idx
    interests: list = field(default_factory=list)
    career_goal: Optional[str] = None
    next_semester: int = 1

    @property
    def term(self) -> str:
        return term_of(self.next_semester)

    def completed(self) -> set:
        return {c for c, g in zip(self.history.course_id, self.history.grade) if g >= PASS_MARK}

    def with_history(self, history: pd.DataFrame, next_semester: int | None = None) -> "StudentProfile":
        return replace(self, history=history,
                       next_semester=self.next_semester if next_semester is None else next_semester)


def load_profile(student_id: str, students: pd.DataFrame, enrollments: pd.DataFrame) -> StudentProfile:
    s = students[students.student_id == student_id].iloc[0]
    h = enrollments[enrollments.student_id == student_id][["course_id", "grade", "semester_idx"]].reset_index(drop=True)
    interests = [x for x in (s.interests if isinstance(s.interests, list) else str(s.interests).split(";")) if x]
    return StudentProfile(student_id, h, interests, s.career_goal, int(s.next_semester))


def truncate(profile: StudentProfile, before_semester: int) -> StudentProfile:
    """History strictly before `before_semester`; used for leakage-free evaluation."""
    h = profile.history[profile.history.semester_idx < before_semester].reset_index(drop=True)
    return profile.with_history(h, before_semester)
