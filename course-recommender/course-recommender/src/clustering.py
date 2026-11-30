"""Student clustering ("students like you") with K-Means; k chosen by silhouette score."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .features import GOOD_MARK


class StudentClusterer:
    def __init__(self, k_range=range(3, 8), random_state: int = 42):
        self.k_range, self.random_state = list(k_range), random_state

    def fit(self, X: pd.DataFrame) -> "StudentClusterer":
        self.columns = list(X.columns)
        self.scaler = StandardScaler().fit(X.to_numpy(float))
        Z = self.scaler.transform(X.to_numpy(float))
        self.silhouettes = {}
        for k in self.k_range:
            if k >= len(X):
                continue
            labels = KMeans(k, n_init=10, random_state=self.random_state).fit_predict(Z)
            self.silhouettes[k] = float(silhouette_score(Z, labels))
        self.best_k = max(self.silhouettes, key=self.silhouettes.get)
        self.kmeans = KMeans(self.best_k, n_init=10, random_state=self.random_state).fit(Z)
        self.pca = PCA(2, random_state=self.random_state).fit(Z)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.kmeans.predict(self.scaler.transform(X[self.columns].to_numpy(float)))

    def embed(self, X: pd.DataFrame) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(X[self.columns].to_numpy(float)))


def peer_course_stats(enrollments: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Per (cluster, course): adoption (share of cluster that took it) and a shrunk
    success rate (grade >= 7).  Used for the collaborative 'peer popularity' signal."""
    e = enrollments.assign(cluster=enrollments.student_id.map(labels)).dropna(subset=["cluster"])
    e["cluster"] = e.cluster.astype(int)
    prior = float((e.grade >= GOOD_MARK).mean())
    m = 5.0  # shrinkage strength
    g = e.groupby(["cluster", "course_id"]).agg(n_took=("student_id", "nunique"),
                                                 n_good=("grade", lambda x: int((x >= GOOD_MARK).sum())),
                                                 n_rows=("grade", "size")).reset_index()
    g["success_rate"] = (g.n_good + m * prior) / (g.n_rows + m)
    sizes = labels.value_counts()
    g["cluster_size"] = g.cluster.map(sizes)
    g["adoption"] = g.n_took / g.cluster_size
    return g[["cluster", "course_id", "n_took", "success_rate", "adoption", "cluster_size"]]
