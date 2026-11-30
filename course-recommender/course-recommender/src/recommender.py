"""Hybrid recommender: hard eligibility filter first, then weighted ML/graph/content scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .careers import CAREERS, acquired_skills, gap_coverage, readiness, skill_gap
from .explain import build_explanation
from .features import (MODEL_FEATURES, PASS_MARK, HistoryStats, attach_meta, cluster_columns,
                       course_info, profile_features)
from .graph import PrereqGraph
from .profile import StudentProfile, term_of

DEFAULT_WEIGHTS = {"interest": 0.25, "career": 0.25, "success": 0.25, "peer": 0.15, "unlock": 0.10}
COMPONENTS = ["interest", "career", "success", "peer", "unlock"]


def _norm(a: np.ndarray) -> np.ndarray:
    m = a.max() if len(a) else 0
    return a / m if m > 0 else np.zeros_like(a, dtype=float)


class Recommender:
    def __init__(self, art: dict):
        self.courses_df = art["courses"]
        self.courses = art["courses"].set_index("course_id", drop=False)
        self.courses.index.name = None          # avoid index/column name ambiguity in merges
        self.graph = PrereqGraph(art["courses"], art["prereqs"])
        self.model, self.clusterer = art["model"], art["clusterer"]
        self.domains, self.global_mean = art["domains"], art["global_mean"]
        self.cluster_cols = cluster_columns(self.domains)
        self.peer = art["peer_stats"].set_index(["cluster", "course_id"])
        self.peer_max = art["peer_stats"].groupby("cluster").adoption.max().to_dict()
        self.peer_prior = float(art["peer_stats"].success_rate.mean())
        self.prereq_ids = self.graph.prereq_ids()
        self.cinfo = course_info(self.courses_df)
        counts = art["enrollments"].groupby("course_id").student_id.nunique()
        self.popularity = (counts / counts.max()).reindex(self.courses.index).fillna(0.0)

        text = [" ".join([s.replace(" ", "_") for s in r.skills] * 2 + [r.domain.lower()] + r["name"].lower().split())
                for _, r in self.courses.iterrows()]
        self.tfidf = TfidfVectorizer(token_pattern=r"[A-Za-z0-9_]+")
        self.course_vecs = self.tfidf.fit_transform(text)
        self.row_of = {c: i for i, c in enumerate(self.courses.index)}
        self.n_unlock = {c: len(self.graph.descendants(c)) for c in self.courses.index}
        self.max_unlock = max(self.n_unlock.values()) or 1

    # ------------------------------------------------------------ helpers
    def stats(self, history: pd.DataFrame) -> HistoryStats:
        return HistoryStats(attach_meta(history, self.courses_df), self.global_mean)

    def _features(self, st: HistoryStats, cids, sem: int) -> pd.DataFrame:
        return pd.DataFrame([st.features(c, sem, self.cinfo, self.prereq_ids) for c in cids])[MODEL_FEATURES]

    def predict_grade(self, history: pd.DataFrame, course_id: str, sem: int) -> float:
        X = self._features(self.stats(history), [course_id], sem)
        return float(self.model.predict_grade(X)[0])

    def cluster_of(self, history: pd.DataFrame) -> int:
        pf = profile_features(history, self.courses_df, self.domains, self.global_mean)
        return int(self.clusterer.predict(pf[self.cluster_cols].to_frame().T.astype(float))[0])

    def _interest_sim(self, interests, cids) -> np.ndarray:
        if not interests:
            return np.zeros(len(cids))
        v = self.tfidf.transform([" ".join(s.replace(" ", "_") for s in interests)])
        idx = [self.row_of[c] for c in cids]
        return cosine_similarity(v, self.course_vecs[idx]).ravel()

    # ------------------------------------------------------------ main API
    def recommend(self, profile: StudentProfile, k: int = 10, min_pass_prob: float = 0.5,
                  weights: dict | None = None, explain: bool = True) -> pd.DataFrame:
        w = {**DEFAULT_WEIGHTS, **(weights or {})}
        hist, sem = profile.history, profile.next_semester
        completed = profile.completed()
        cand = self.graph.eligible(completed, term_of(sem))        # HARD constraints
        cols = ["course_id", "name", "credits", "level", "domain", "score", *COMPONENTS,
                "predicted_grade", "pass_prob", "explanation"]
        if not cand:
            return pd.DataFrame(columns=cols)

        st = self.stats(hist)
        X = self._features(st, cand, sem)
        pred, pp = self.model.predict_grade(X), self.model.pass_prob(X)

        interest = _norm(self._interest_sim(profile.interests, cand))

        gap, gap_info = {}, {}
        career = CAREERS.get(profile.career_goal) if profile.career_goal else None
        if career:
            gap = skill_gap(acquired_skills(hist, self.courses), career)
            gap_info = {c: gap_coverage(self.courses.loc[c, "skills"], gap) for c in cand}
        career_s = _norm(np.array([gap_info[c][0] for c in cand])) if career else np.zeros(len(cand))

        label = self.cluster_of(hist)
        peer_s, peer_info = np.zeros(len(cand)), {}
        for i, c in enumerate(cand):
            if (label, c) in self.peer.index:
                p = self.peer.loc[(label, c)]
                adoption = p.adoption / (self.peer_max.get(label) or 1)
                peer_s[i] = 0.5 * adoption + 0.5 * p.success_rate
                peer_info[c] = (p.adoption, p.success_rate)

        unlock = np.array([len([d for d in self.graph.descendants(c) if d not in completed]) for c in cand]) / self.max_unlock

        comps = {"interest": interest, "career": career_s, "success": np.clip(pred / 10, 0, 1),
                 "peer": peer_s, "unlock": unlock}
        active = {n: w[n] for n in ("success", "peer", "unlock")}
        if profile.interests:
            active["interest"] = w["interest"]
        if career:
            active["career"] = w["career"]
        tot = sum(active.values()) or 1.0
        score = sum(active[n] / tot * comps[n] for n in active)

        df = pd.DataFrame({"course_id": cand, "score": score, **comps, "predicted_grade": pred, "pass_prob": pp})
        df = df.merge(self.courses[["course_id", "name", "credits", "level", "domain"]], on="course_id")
        df = df[df.pass_prob >= min_pass_prob].sort_values(["score", "course_id"], ascending=[False, True]).head(k)

        expl = []
        if explain:
            for r in df.itertuples():
                pi = peer_info.get(r.course_id)
                expl.append(build_explanation({
                    "satisfied": self.graph.satisfied_by(r.course_id, completed),
                    "matched_interests": [s for s in profile.interests if s in self.courses.loc[r.course_id, "skills"]],
                    "career": profile.career_goal if career else None,
                    "closes_gap": gap_info[r.course_id][1] if career else [],
                    "pred_grade": r.predicted_grade, "pass_prob": r.pass_prob,
                    "peer_took_pct": pi[0] if pi else None, "peer_success_pct": pi[1] if pi else None,
                    "cluster": label,
                    "unlocks": [self.graph.name[u] for u in self.graph.direct_unlocks(r.course_id) if u not in completed][:3],
                }))
        df["explanation"] = expl if explain else [[] for _ in range(len(df))]
        return df[cols].reset_index(drop=True)

    def why_not(self, course_id: str, profile: StudentProfile) -> list[str]:
        completed, term = profile.completed(), profile.term
        if course_id in completed:
            return ["You have already completed this course."]
        reasons = ["Missing prerequisite: " + " or ".join(cl) for cl in self.graph.missing(course_id, completed)]
        if not self.graph.offered_in(course_id, term):
            reasons.append(f"Only offered in {self.graph.offered[course_id]}; your next semester is {term}.")
        if not reasons:
            sem = profile.next_semester
            pp = float(self.model.pass_prob(self._features(self.stats(profile.history), [course_id], sem))[0])
            reasons.append("Eligible. " + ("Pass probability is low for your current profile." if pp < 0.5
                                           else "It is simply ranked below better-fitting options."))
        return reasons

    # ------------------------------------------------------------ baselines (for ablation)
    def recommend_baseline(self, profile: StudentProfile, mode: str, k: int = 10) -> list[str]:
        completed = profile.completed()
        if mode == "similarity_only":          # ignores prerequisites and offering (naive recommender)
            cand = [c for c in self.courses.index if c not in completed]
        else:
            cand = self.graph.eligible(completed, profile.term)
        if not cand:
            return []
        if mode == "popularity+eligibility":
            s = self.popularity.loc[cand].to_numpy()
        else:
            s = self._interest_sim(profile.interests, cand)
        order = sorted(range(len(cand)), key=lambda i: (-s[i], cand[i]))
        return [cand[i] for i in order[:k]]

    def readiness(self, history: pd.DataFrame, career_name: str) -> float:
        return readiness(acquired_skills(history, self.courses), CAREERS[career_name])
