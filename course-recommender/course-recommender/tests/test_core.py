"""Run with:  pytest -q      (eligibility tests are the most important ones)"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.generate_data import generate                      # noqa: E402
from src.graph import PrereqGraph                            # noqa: E402
from src.pipeline import fit_artifacts, load_data            # noqa: E402
from src.planner import plan_path                            # noqa: E402
from src.profile import load_profile, term_of                # noqa: E402
from src.recommender import Recommender                      # noqa: E402


@pytest.fixture(scope="module")
def system(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    generate(d, n_students=150, seed=3)
    courses, prereqs, students, enrollments = load_data(d)
    art = fit_artifacts(courses, prereqs, students, enrollments)
    return art, Recommender(art)


def test_graph_is_valid_dag(system):
    _, rec = system
    assert rec.graph.validate() == []


def test_cycle_detection():
    courses = pd.DataFrame({"course_id": ["A", "B"], "name": ["a", "b"], "credits": [3, 3],
                            "level": [1, 2], "offered": ["Both", "Both"]})
    g = PrereqGraph(courses, {"A": [["B"]], "B": [["A"]]})
    assert any("cycle" in p for p in g.validate())


def test_and_or_eligibility(system):
    _, rec = system
    g = rec.graph
    assert not g.is_eligible("CS320", set())                 # needs CS201 OR CS202
    assert g.is_eligible("CS320", {"CS202"})
    assert g.is_eligible("CS320", {"CS201"})
    assert not g.is_eligible("AI301", {"MA102", "CS201"})    # also needs MA201 (AND)
    assert g.is_eligible("AI301", {"MA102", "MA201", "DS201"})


def test_recommendations_never_violate_constraints(system):
    art, rec = system
    checked = 0
    for sid in art["students"].student_id.head(60):
        p = load_profile(sid, art["students"], art["enrollments"])
        done = p.completed()
        for c in rec.recommend(p, k=10, explain=False).course_id:
            assert c not in done
            assert rec.graph.is_eligible(c, done), f"{sid}: {c} prerequisites not met"
            assert rec.graph.offered_in(c, p.term), f"{sid}: {c} not offered in {p.term}"
            checked += 1
    assert checked > 0


def test_planner_respects_all_constraints(system):
    art, rec = system
    g = rec.graph
    for sid in art["students"].student_id.head(25):
        p = load_profile(sid, art["students"], art["enrollments"])
        if not p.career_goal:
            continue
        plan = plan_path(rec, p, p.career_goal, max_credits=18)
        done = set(p.completed())
        for s in plan["semesters"]:
            assert s["credits"] <= 18
            assert s["term"] == term_of(s["semester"])
            for c in s["courses"]:
                assert g.is_eligible(c["course_id"], done)
                assert g.offered_in(c["course_id"], s["term"])
                assert c["course_id"] not in done
            done |= {c["course_id"] for c in s["courses"]}


def test_closure_includes_needed_prereqs(system):
    _, rec = system
    need = rec.graph.closure("AI401", set())
    assert {"AI301", "MA102", "MA201", "CS101"} <= need
