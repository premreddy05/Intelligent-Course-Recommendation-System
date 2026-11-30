"""Academic path generation: constraint-aware, semester-by-semester planning to a career goal."""
from __future__ import annotations

import pandas as pd

from .careers import CAREERS, acquired_skills, readiness, skill_gap
from .features import PASS_MARK
from .profile import StudentProfile, term_of


def select_targets(rec, profile: StudentProfile, career: str, max_targets: int = 8):
    """Greedy weighted set-cover of the skill gap. Cost = credits of the course plus whatever
    prerequisites it still needs (resolved through the prerequisite graph)."""
    g, courses = rec.graph, rec.courses
    have = set(profile.completed())
    gap = skill_gap(acquired_skills(profile.history, courses), CAREERS[career])
    plan, targets = set(), []
    remaining = dict(gap)
    while remaining and len(targets) < max_targets:
        best, best_ratio = None, 0.0
        for c in g.course_ids:
            if c in have or c in plan:
                continue
            gain = sum(wt for s, wt in remaining.items() if s in courses.loc[c, "skills"])
            if gain <= 0:
                continue
            extra = g.closure(c, have | plan)
            ratio = gain / sum(g.credits[x] for x in extra)
            if ratio > best_ratio:
                best, best_ratio = c, ratio
        if best is None:
            break
        extra = g.closure(best, have | plan)
        plan |= extra
        targets.append(best)
        for x in extra:
            for s in courses.loc[x, "skills"]:
                remaining.pop(s, None)
    return targets, plan, gap


def plan_path(rec, profile: StudentProfile, career: str, max_credits: int = 20, min_credits: int = 12,
              last_semester: int = 8, fill_electives: bool = True) -> dict:
    g, courses = rec.graph, rec.courses
    targets, plan, gap = select_targets(rec, profile, career)
    done = set(profile.completed())
    sim_hist = profile.history[["course_id", "grade", "semester_idx"]].copy()
    remaining = set(plan)
    semesters = []

    for sem in range(profile.next_semester, last_semester + 1):
        term = term_of(sem)
        avail = [c for c in remaining if g.is_eligible(c, done) and g.offered_in(c, term)]
        # critical-path priority: courses that unlock the most remaining plan courses go first
        avail.sort(key=lambda c: (-len(g.descendants(c) & remaining), g.level[c], c))
        chosen, credits, kind = [], 0, {}
        for c in avail:
            if credits + g.credits[c] <= max_credits:
                chosen.append(c)
                credits += g.credits[c]
                kind[c] = "target" if c in targets else "prerequisite"

        if fill_electives and remaining and credits < min_credits:
            prof_sim = profile.with_history(sim_hist, sem)
            for r in rec.recommend(prof_sim, k=20, explain=False).itertuples():
                if r.course_id in chosen or r.course_id in plan:
                    continue
                if credits + r.credits <= min_credits:
                    chosen.append(r.course_id)
                    credits += int(r.credits)
                    kind[r.course_id] = "elective"

        rows = []
        for c in chosen:
            pg = rec.predict_grade(sim_hist, c, sem)
            rows.append({"course_id": c, "name": g.name[c], "credits": g.credits[c],
                         "type": kind[c], "predicted_grade": round(pg, 1)})
        for r in rows:  # predicted grades feed later semesters' features
            sim_hist = pd.concat([sim_hist, pd.DataFrame([{"course_id": r["course_id"],
                               "grade": max(r["predicted_grade"], PASS_MARK), "semester_idx": sem}])], ignore_index=True)
        done |= set(chosen)
        remaining -= set(chosen)
        semesters.append({"semester": sem, "term": term, "credits": credits, "courses": rows})
        if not remaining:
            break

    planned = [r for s in semesters for r in s["courses"]]
    acq_before = acquired_skills(profile.history, courses)
    acq_after = acquired_skills(sim_hist, courses)
    summary = {
        "career": career,
        "semesters_needed": sum(1 for s in semesters if s["courses"]),
        "total_credits": sum(r["credits"] for r in planned),
        "mean_predicted_grade": round(float(pd.Series([r["predicted_grade"] for r in planned]).mean()), 2) if planned else None,
        "readiness_before": round(readiness(acq_before, CAREERS[career]), 3),
        "readiness_after": round(readiness(acq_after, CAREERS[career]), 3),
        "finishes_in_semester": semesters[-1]["semester"] if planned else None,
    }
    return {"career": career, "gap": gap, "targets": targets, "semesters": semesters,
            "unscheduled": sorted(remaining), "summary": summary}
