"""Data loading, model fitting and artifact persistence.   Run:  python -m src.pipeline"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from .clustering import StudentClusterer, peer_course_stats
from .features import (add_course_stats, build_training_table, cluster_columns, student_feature_frame)
from .graph import PrereqGraph
from .success_model import SuccessModel


def load_data(data_dir="data"):
    d = Path(data_dir)
    courses = pd.read_csv(d / "courses.csv")
    courses["skills"] = courses.skills.str.split(";")
    prereqs = json.loads((d / "prerequisites.json").read_text())
    students = pd.read_csv(d / "students.csv")
    students["interests"] = students.interests.fillna("").str.split(";")
    enrollments = pd.read_csv(d / "enrollments.csv")
    return courses, prereqs, students, enrollments


def fit_artifacts(courses, prereqs, students, enrollments) -> dict:
    graph = PrereqGraph(courses, prereqs)
    problems = graph.validate()
    if problems:
        raise ValueError("Invalid prerequisite data: " + "; ".join(problems))

    courses = add_course_stats(courses, enrollments)
    gm = float(enrollments.grade.mean())
    table = build_training_table(enrollments, courses, graph.prereq_ids(), gm)
    model = SuccessModel().fit(table)

    domains = sorted(courses.domain.unique())
    feats = student_feature_frame(enrollments, courses, domains, gm)
    cols = cluster_columns(domains)
    clusterer = StudentClusterer().fit(feats[cols])
    labels = pd.Series(clusterer.predict(feats[cols]), index=feats.index)
    coords = clusterer.embed(feats[cols])
    peer = peer_course_stats(enrollments, labels)
    return {"courses": courses, "prereqs": prereqs, "students": students, "enrollments": enrollments,
            "model": model, "clusterer": clusterer, "peer_stats": peer, "global_mean": gm, "domains": domains,
            "features": feats, "labels": labels,
            "coords": pd.DataFrame(coords, index=feats.index, columns=["pc1", "pc2"])}


def train_all(data_dir="data", model_dir="models") -> dict:
    art = fit_artifacts(*load_data(data_dir))
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(art, Path(model_dir) / "artifacts.joblib")
    return art


def load_artifacts(model_dir="models") -> dict:
    return joblib.load(Path(model_dir) / "artifacts.joblib")


if __name__ == "__main__":
    a = train_all()
    print(f"Trained ({a['model'].backend}); clusters k={a['clusterer'].best_k}; silhouettes={a['clusterer'].silhouettes}")
