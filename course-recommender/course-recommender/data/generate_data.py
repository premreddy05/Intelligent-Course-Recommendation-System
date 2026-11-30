"""Synthetic-but-realistic data generator.

Produces courses.csv, prerequisites.json, students.csv and enrollments.csv.
Grades use a 0-10 scale (pass >= 4) and depend on student ability, domain aptitude,
course difficulty and performance in prerequisites, so the ML signals are learnable.

Prerequisites are in CNF: [["CS201"], ["MA201", "DS201"]] == CS201 AND (MA201 OR DS201).
Run:  python -m data.generate_data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# id, name, credits, level, domain, skills, offered, prerequisites (CNF)
COURSES = [
    ("MA101", "Calculus I", 4, 1, "Math", ["calculus"], "Both", []),
    ("MA102", "Linear Algebra", 4, 1, "Math", ["linear algebra"], "Both", []),
    ("CS101", "Introduction to Programming", 4, 1, "Programming", ["programming", "python"], "Both", []),
    ("CS102", "Discrete Mathematics", 3, 1, "Math", ["discrete math", "logic"], "Both", []),
    ("HU101", "Communication Skills", 2, 1, "Communication", ["communication"], "Both", []),
    ("MA201", "Probability and Statistics", 4, 2, "Math", ["statistics", "probability"], "Fall", [["MA101"]]),
    ("CS201", "Data Structures", 4, 2, "Programming", ["data structures", "programming"], "Both", [["CS101"]]),
    ("CS202", "Object Oriented Programming", 3, 2, "Programming", ["oop", "software design"], "Spring", [["CS101"]]),
    ("CS210", "Database Systems", 4, 2, "Data", ["databases", "sql"], "Fall", [["CS201"]]),
    ("CS220", "Computer Organization", 3, 2, "Systems", ["computer architecture"], "Spring", [["CS101"]]),
    ("DS201", "Python for Data Science", 3, 2, "Data", ["python", "data analysis"], "Both", [["CS101"]]),
    ("EC201", "Engineering Economics", 3, 2, "Management", ["economics", "management"], "Both", [["MA101"]]),
    ("CS230", "Algorithms", 4, 3, "Programming", ["algorithms", "data structures"], "Fall", [["CS201"], ["CS102"]]),
    ("CS301", "Operating Systems", 4, 3, "Systems", ["operating systems", "systems programming"], "Fall", [["CS201"], ["CS220"]]),
    ("CS310", "Computer Networks", 3, 3, "Systems", ["networking"], "Spring", [["CS220"]]),
    ("CS320", "Web Development", 3, 3, "Web", ["web", "javascript"], "Spring", [["CS201", "CS202"]]),
    ("CS330", "Software Engineering", 3, 3, "Programming", ["software engineering", "software design"], "Fall", [["CS202"], ["CS210"]]),
    ("DS301", "Data Mining", 3, 3, "Data", ["data mining", "data analysis", "statistics"], "Spring", [["DS201"], ["MA201"]]),
    ("DS302", "Data Visualization", 3, 3, "Data", ["visualization", "data analysis"], "Fall", [["DS201"]]),
    ("AI301", "Machine Learning", 4, 3, "AI", ["machine learning", "python", "statistics"], "Fall", [["MA102"], ["MA201"], ["CS201", "DS201"]]),
    ("AI302", "Artificial Intelligence", 3, 3, "AI", ["artificial intelligence", "search algorithms"], "Spring", [["CS230"], ["MA201"]]),
    ("MA301", "Optimization Methods", 3, 3, "Math", ["optimization", "linear algebra"], "Spring", [["MA102"], ["MA201"]]),
    ("CY301", "Cryptography", 3, 3, "Security", ["cryptography", "security"], "Spring", [["CS102"], ["CS310"]]),
    ("MG301", "Product Management", 3, 3, "Management", ["management", "product"], "Spring", [["EC201"]]),
    ("AI401", "Deep Learning", 4, 4, "AI", ["deep learning", "machine learning", "python"], "Spring", [["AI301"], ["MA301", "CS230"]]),
    ("AI402", "Natural Language Processing", 3, 4, "AI", ["nlp", "machine learning"], "Fall", [["AI301"]]),
    ("AI403", "Computer Vision", 3, 4, "AI", ["computer vision", "deep learning"], "Both", [["AI301"]]),
    ("AI404", "Reinforcement Learning", 3, 4, "AI", ["reinforcement learning", "optimization"], "Fall", [["AI301"], ["AI302"]]),
    ("DS401", "Big Data Analytics", 4, 4, "Data", ["big data", "databases", "cloud"], "Fall", [["CS210"], ["DS301"]]),
    ("SE401", "Cloud Computing", 3, 4, "Systems", ["cloud", "distributed systems"], "Fall", [["CS301", "CS310"]]),
    ("CY401", "Network Security", 3, 4, "Security", ["security", "networking"], "Fall", [["CY301"]]),
]

CAREER_DOMAINS = {
    "Data Scientist": ["Data", "AI", "Math"],
    "Machine Learning Engineer": ["AI", "Math", "Programming"],
    "Software Engineer": ["Programming", "Web", "Systems"],
    "Data Engineer": ["Data", "Systems", "Programming"],
    "Cybersecurity Analyst": ["Security", "Systems", "Math"],
    "AI Researcher": ["AI", "Math"],
}


def _prereq_ok(cnf, done) -> bool:
    return all(any(o in done for o in clause) for clause in cnf)


def _prereq_text(cnf) -> str:
    if not cnf:
        return "None"
    return " AND ".join(cl[0] if len(cl) == 1 else "(" + " OR ".join(cl) + ")" for cl in cnf)


def generate(out_dir="data", n_students: int = 600, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cdf = pd.DataFrame(COURSES, columns=["course_id", "name", "credits", "level", "domain", "skills", "offered", "prereq"])
    prereqs = dict(zip(cdf.course_id, cdf.prereq))
    domains = sorted(cdf.domain.unique())
    difficulty = {c: 0.2 + 0.25 * lvl + rng.normal(0, 0.15) for c, lvl in zip(cdf.course_id, cdf.level)}
    by_domain = {d: cdf[cdf.domain == d].reset_index(drop=True) for d in domains}
    careers = list(CAREER_DOMAINS)

    student_rows, enroll_rows = [], []
    for i in range(n_students):
        sid = f"S{i + 1:04d}"
        ability = rng.normal(0, 1)
        apt = {d: rng.normal(0, 0.7) for d in domains}
        interest = rng.dirichlet(np.full(len(domains), 0.5))
        iw = dict(zip(domains, interest))

        cs = np.array([sum(iw[d] for d in CAREER_DOMAINS[c]) for c in careers])
        p = np.exp(6 * cs)
        p /= p.sum()
        career = careers[int(rng.choice(len(careers), p=p))]

        skills: list[str] = []
        for _ in range(40):
            if len(skills) >= 4:
                break
            d = domains[int(rng.choice(len(domains), p=interest))]
            row = by_domain[d].iloc[int(rng.integers(len(by_domain[d])))]
            s = row.skills[int(rng.integers(len(row.skills)))]
            if s not in skills:
                skills.append(s)

        n_sem = int(rng.integers(2, 8))
        passed: dict[str, float] = {}
        last_sem = 0
        for sem in range(1, n_sem + 1):
            term = "Fall" if sem % 2 == 1 else "Spring"
            cand = cdf[cdf.offered.isin(["Both", term]) & ~cdf.course_id.isin(list(passed))]
            cand = cand[[_prereq_ok(prereqs[c], passed) for c in cand.course_id]].reset_index(drop=True)
            if cand.empty:
                break
            target_level = min(4, 1 + (sem - 1) // 2)
            w = np.array([(iw[r.domain] + 0.05) * np.exp(-0.7 * abs(r.level - target_level)) for r in cand.itertuples()])
            n_take = int(min(len(cand), rng.integers(4, 7)))
            chosen = rng.choice(len(cand), size=n_take, replace=False, p=w / w.sum())
            credits = 0
            for j in chosen:
                r = cand.iloc[int(j)]
                if credits + r.credits > 21:
                    continue
                credits += int(r.credits)
                pre_ids = {o for cl in prereqs[r.course_id] for o in cl}
                pg = [passed[o] for o in pre_ids if o in passed]
                pm = float(np.mean(pg)) if pg else 7.0
                mu = 7.0 + 1.0 * ability + 0.8 * apt[r.domain] - 1.5 * (difficulty[r.course_id] - 0.8) + 0.25 * (pm - 7.0)
                g = float(np.clip(round(rng.normal(mu, 0.8), 1), 0, 10))
                enroll_rows.append((sid, r.course_id, sem, term, g))
                if g >= 4:
                    passed[r.course_id] = g
            last_sem = sem
        student_rows.append((sid, career, ";".join(skills), last_sem + 1))

    out_courses = cdf.drop(columns=["prereq"]).copy()
    out_courses["skills"] = out_courses.skills.apply(";".join)
    out_courses["prereq_text"] = [_prereq_text(c) for c in cdf.prereq]
    out_courses.to_csv(out / "courses.csv", index=False)
    (out / "prerequisites.json").write_text(json.dumps(prereqs, indent=1))
    pd.DataFrame(student_rows, columns=["student_id", "career_goal", "interests", "next_semester"]).to_csv(out / "students.csv", index=False)
    pd.DataFrame(enroll_rows, columns=["student_id", "course_id", "semester_idx", "term", "grade"]).to_csv(out / "enrollments.csv", index=False)
    print(f"Wrote {len(cdf)} courses, {n_students} students, {len(enroll_rows)} enrollments to {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    generate(a.out, a.students, a.seed)
