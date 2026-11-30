"""Offline evaluation.  Run:  python evaluate.py

Protocol: split STUDENTS 80/20. Everything (course stats, XGBoost, clusters, peer stats) is fitted on
train students only. For every test student the most recent semester is hidden; we recommend for that
semester using the earlier history and score against the courses they actually took and passed with
grade >= 7.  Also reports the constraint-violation rate (must be 0 for constrained methods).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.features import GOOD_MARK, build_training_table
from src.pipeline import fit_artifacts, load_data
from src.profile import load_profile, truncate
from src.recommender import Recommender


def ndcg_at_k(recs, truth, k):
    dcg = sum(1 / np.log2(i + 2) for i, c in enumerate(recs[:k]) if c in truth)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(truth), k)))
    return dcg / idcg if idcg else 0.0


def violates(rec, course, profile) -> bool:
    done = profile.completed()
    return course in done or not rec.graph.is_eligible(course, done) or not rec.graph.offered_in(course, profile.term)


def evaluate(data_dir="data", k=5, seed=0):
    courses, prereqs, students, enrollments = load_data(data_dir)
    rng = np.random.default_rng(seed)
    ids = students.student_id.to_numpy()
    test_ids = set(rng.choice(ids, size=int(0.2 * len(ids)), replace=False))
    tr_s, te_s = students[~students.student_id.isin(test_ids)], students[students.student_id.isin(test_ids)]
    tr_e, te_e = enrollments[~enrollments.student_id.isin(test_ids)], enrollments[enrollments.student_id.isin(test_ids)]

    art = fit_artifacts(courses, prereqs, tr_s, tr_e)
    rec = Recommender(art)

    # ---- success model on unseen students
    table = build_training_table(te_e, art["courses"], rec.prereq_ids, art["global_mean"])
    model_metrics = art["model"].evaluate(table)

    # ---- ranking quality
    methods = ["similarity_only", "similarity+eligibility", "popularity+eligibility", "hybrid"]
    res = {m: {"P@k": [], "R@k": [], "NDCG@k": [], "violations": [], "n_recs": []} for m in methods}
    n_eval = 0
    for sid in te_s.student_id:
        full = load_profile(sid, te_s, te_e)
        if full.history.empty or full.history.semester_idx.nunique() < 2:
            continue
        last = int(full.history.semester_idx.max())
        truth = set(full.history[(full.history.semester_idx == last) & (full.history.grade >= GOOD_MARK)].course_id)
        if not truth:
            continue
        prof = truncate(full, last)
        n_eval += 1
        for m in methods:
            recs = (rec.recommend(prof, k=k, explain=False).course_id.tolist() if m == "hybrid"
                    else rec.recommend_baseline(prof, m, k))
            hits = len(set(recs) & truth)
            res[m]["P@k"].append(hits / k)
            res[m]["R@k"].append(hits / len(truth))
            res[m]["NDCG@k"].append(ndcg_at_k(recs, truth, k))
            res[m]["n_recs"].append(len(recs))
            res[m]["violations"].append(sum(violates(rec, c, prof) for c in recs))

    rows = []
    for m, d in res.items():
        tot = max(sum(d["n_recs"]), 1)
        rows.append({"method": m, f"P@{k}": np.mean(d["P@k"]), f"Recall@{k}": np.mean(d["R@k"]),
                     f"NDCG@{k}": np.mean(d["NDCG@k"]), "constraint_violation_rate": sum(d["violations"]) / tot})
    return pd.DataFrame(rows), model_metrics, n_eval, art["clusterer"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    table, mm, n, cl = evaluate(k=a.k)
    print(f"\nSuccess model ({mm['backend']}) on unseen students: MAE={mm['MAE']:.3f}  RMSE={mm['RMSE']:.3f}  "
          f"AUC(grade>=7)={mm['AUC(grade>=7)']:.3f}  (n={mm['n']})")
    print(f"Clustering: k={cl.best_k}, silhouette={cl.silhouettes[cl.best_k]:.3f}")
    print(f"\nRanking on {n} test students (hidden last semester):\n")
    print(table.round(3).to_string(index=False))
    table.to_csv("reports/evaluation.csv", index=False)
