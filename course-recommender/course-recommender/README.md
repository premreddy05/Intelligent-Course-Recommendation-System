# Intelligent Course Recommendation & Academic Path Planning System

Constraints first, ranking second: a prerequisite graph and offering rules decide what a student
*can* take; an ML-driven hybrid score ranks only what is eligible.

## Quick start
```bash
pip install -r requirements.txt
python -m data.generate_data        # synthetic courses, students, enrollments (skip if you have real data)
python -m src.pipeline              # fit XGBoost, clustering, peer stats -> models/artifacts.joblib
python evaluate.py                  # offline metrics + ablation -> reports/evaluation.csv
pytest -q                           # eligibility / planner tests
streamlit run app/streamlit_app.py  # dashboard (auto-trains on first launch)
uvicorn api.main:app --reload       # REST API, docs at /docs
```

## Architecture
| Module | File |
|---|---|
| Student Profile | `src/profile.py` |
| Course Knowledge Base (+difficulty) | `data/`, `src/features.py::add_course_stats` |
| Prerequisite Graph + Eligibility | `src/graph.py` (NetworkX DAG, AND/OR via auxiliary nodes) |
| Performance Analysis | `src/features.py::profile_features` |
| Success prediction (XGBoost) | `src/success_model.py` |
| Student Clustering | `src/clustering.py` |
| Recommendation (hybrid) | `src/recommender.py` |
| Career-oriented | `src/careers.py`, `src/planner.py::select_targets` |
| Path generation | `src/planner.py::plan_path` |
| Explanations | `src/explain.py` |
| Dashboard / API | `app/streamlit_app.py`, `api/main.py` |

## Score
`score = w1*interest + w2*career + w3*predicted_success + w4*peer + w5*unlock` (components scaled to 0-1,
weights renormalised if interests or a career goal are absent). Defaults 0.25/0.25/0.25/0.15/0.10.

## Using real data
Replace the four files in `data/` keeping the same columns:
`courses.csv` (course_id,name,credits,level,domain,skills;joined,offered[Fall|Spring|Both]),
`prerequisites.json` (CNF lists), `students.csv` (student_id,career_goal,interests;joined,next_semester),
`enrollments.csv` (student_id,course_id,semester_idx,term,grade 0-10). Edit `src/careers.py` for your careers.

## Known limitations
Corequisites, program-specific degree rules, and instructor/timetable clashes are not modelled; add them
in `PrereqGraph.is_eligible` / the planner. The planner is greedy with critical-path priority, not optimal.
