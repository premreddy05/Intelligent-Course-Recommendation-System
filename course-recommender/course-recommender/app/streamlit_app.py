"""Student dashboard.  Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd                                           # noqa: E402
import streamlit as st                                        # noqa: E402

from data.generate_data import generate                       # noqa: E402
from src.careers import CAREERS, acquired_skills, skill_gap   # noqa: E402
from src.features import cluster_columns, profile_features    # noqa: E402
from src.pipeline import load_artifacts, train_all            # noqa: E402
from src.planner import plan_path                             # noqa: E402
from src.profile import StudentProfile, load_profile          # noqa: E402
from src.recommender import COMPONENTS, DEFAULT_WEIGHTS, Recommender  # noqa: E402

st.set_page_config(page_title="Course Recommender", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading models (first run trains them, about a minute)...")
def load_system():
    if not (ROOT / "models" / "artifacts.joblib").exists():
        if not (ROOT / "data" / "courses.csv").exists():
            generate(ROOT / "data")
        train_all(ROOT / "data", ROOT / "models")
    art = load_artifacts(ROOT / "models")
    return art, Recommender(art)


art, rec = load_system()
courses, students, enrollments = rec.courses_df, art["students"], art["enrollments"]
name_of = dict(zip(courses.course_id, courses.name))
all_skills = sorted({s for sk in courses.skills for s in sk})

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🎓 Course Recommender")
mode = st.sidebar.radio("Student", ["Existing student", "Build my own"])
if mode == "Existing student":
    sid = st.sidebar.selectbox("Student ID", students.student_id)
    base = load_profile(sid, students, enrollments)
    career = st.sidebar.selectbox("Career goal", list(CAREERS), index=list(CAREERS).index(base.career_goal))
    interests = st.sidebar.multiselect("Interests", all_skills, default=[i for i in base.interests if i in all_skills])
    profile = StudentProfile(sid, base.history, interests, career, base.next_semester)
else:
    career = st.sidebar.selectbox("Career goal", list(CAREERS))
    interests = st.sidebar.multiselect("Interests", all_skills)
    nxt = st.sidebar.number_input("Upcoming semester number", 1, 12, 3)
    sel = st.sidebar.multiselect("Completed courses", list(courses.course_id), format_func=lambda c: f"{c} - {name_of[c]}")
    default = pd.DataFrame({"course_id": sel, "grade": 7.0, "semester_idx": 1})
    with st.expander("Enter grades (0-10) and the semester each course was taken in", expanded=True):
        edited = st.data_editor(default, key=f"ed_{'_'.join(sel)}", disabled=["course_id"], hide_index=True)
    done_ids = set(edited.course_id)
    for c in edited.course_id:
        if not rec.graph.is_eligible(c, done_ids - {c}):
            st.warning(f"{c} is listed as completed but its prerequisites are not all listed.")
    profile = StudentProfile("custom", edited[["course_id", "grade", "semester_idx"]].reset_index(drop=True),
                             interests, career, int(nxt))

k = st.sidebar.slider("Number of recommendations", 3, 15, 8)
min_pp = st.sidebar.slider("Minimum pass probability", 0.0, 0.95, 0.5, 0.05)
with st.sidebar.expander("Scoring weights"):
    weights = {n: st.slider(n, 0.0, 1.0, DEFAULT_WEIGHTS[n], 0.05) for n in COMPONENTS}

completed = profile.completed()
pf = profile_features(profile.history, courses, rec.domains, rec.global_mean)

tab_p, tab_r, tab_g, tab_c, tab_peer, tab_why = st.tabs(
    ["Profile", "Recommendations", "Prerequisite graph", "Career path", "Peers", "Why not?"])

# ------------------------------------------------------------------ profile
with tab_p:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("GPA (credit-weighted, /10)", f"{pf.gpa:.2f}")
    c2.metric("GPA trend / semester", f"{pf.trend:+.2f}")
    c3.metric("Credits passed", int(pf.credits_passed))
    c4.metric("Next semester", f"{profile.next_semester} ({profile.term})")
    left, right = st.columns(2)
    with left:
        st.subheader("Domain strengths")
        st.bar_chart(pd.Series({d: pf[f"dom_avg_{d}"] for d in rec.domains}, name="avg grade"))
    with right:
        st.subheader("Skills acquired")
        st.write(", ".join(sorted(acquired_skills(profile.history, rec.courses))) or "None yet")
    st.subheader("History")
    h = profile.history.assign(name=profile.history.course_id.map(name_of)).sort_values("semester_idx")
    st.dataframe(h, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ recommendations
with tab_r:
    recs = rec.recommend(profile, k=k, min_pass_prob=min_pp, weights=weights)
    if recs.empty:
        st.info("No eligible courses meet the constraints this term. Try lowering the pass-probability threshold.")
    else:
        st.caption(f"Only courses whose prerequisites you have met and that are offered in {profile.term} are ranked.")
        st.dataframe(recs.drop(columns=["explanation"]).round(2), hide_index=True, use_container_width=True)
        st.subheader("Score components")
        st.bar_chart(recs.set_index("course_id")[COMPONENTS])
        st.subheader("Explanations")
        for r in recs.itertuples():
            with st.expander(f"{r.course_id} - {r.name}  (score {r.score:.2f})"):
                st.markdown("\n".join(f"- {x}" for x in r.explanation))

# ------------------------------------------------------------------ graph
with tab_g:
    elig = rec.graph.eligible(completed, profile.term)
    st.caption("Green = completed, blue = eligible next term, grey = locked. Yellow diamonds are OR-groups.")
    st.graphviz_chart(rec.graph.to_dot(completed, elig), use_container_width=True)

# ------------------------------------------------------------------ career path
with tab_c:
    a, b, c = st.columns(3)
    max_cr = a.slider("Max credits / semester", 8, 24, 20)
    min_cr = b.slider("Fill electives up to (credits)", 0, 20, 12)
    last_sem = c.slider("Program ends after semester", profile.next_semester, 12, max(8, profile.next_semester))
    plan = plan_path(rec, profile, career, max_credits=max_cr, min_credits=min_cr, last_semester=last_sem)
    s = plan["summary"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Readiness now", f"{s['readiness_before']:.0%}")
    m2.metric("Readiness after plan", f"{s['readiness_after']:.0%}")
    m3.metric("Semesters of coursework", s["semesters_needed"])
    m4.metric("Mean predicted grade", s["mean_predicted_grade"] if s["mean_predicted_grade"] else "-")
    st.write("**Skill gap:** " + (", ".join(plan["gap"]) or "none"))
    st.write("**Target courses:** " + (", ".join(f"{t} ({name_of[t]})" for t in plan["targets"]) or "none"))
    for sem in plan["semesters"]:
        if sem["courses"]:
            st.markdown(f"**Semester {sem['semester']} ({sem['term']}) - {sem['credits']} credits**")
            st.dataframe(pd.DataFrame(sem["courses"]), hide_index=True, use_container_width=True)
    if plan["unscheduled"]:
        st.warning("Could not fit before the program ends: " + ", ".join(plan["unscheduled"]))

# ------------------------------------------------------------------ peers
with tab_peer:
    label = rec.cluster_of(profile.history)
    st.write(f"You belong to cluster **{label}** (k = {rec.clusterer.best_k}, chosen by silhouette score).")
    pts = art["coords"].assign(cluster=art["labels"].astype(str))
    st.scatter_chart(pts, x="pc1", y="pc2", color="cluster")
    top = rec.peer.loc[label].sort_values("adoption", ascending=False).head(10)
    top = top.assign(name=[name_of[i] for i in top.index])[["name", "adoption", "success_rate"]]
    st.write("Most common courses among similar students")
    st.dataframe(top.round(2), use_container_width=True)

# ------------------------------------------------------------------ why not
with tab_why:
    target = st.selectbox("Course", list(courses.course_id), format_func=lambda c: f"{c} - {name_of[c]}")
    for reason in rec.why_not(target, profile):
        st.write("- " + reason)
