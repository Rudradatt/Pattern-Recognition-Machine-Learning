"""k-Nearest Neighbours."""
import numpy as np
from collections import Counter


def distance(a, b, metric="euclidean", p=3):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    if metric == "euclidean":
        return float(np.sqrt((d ** 2).sum()))
    if metric == "manhattan":
        return float(d.sum())
    if metric == "minkowski":
        return float((d ** p).sum() ** (1 / p))
    raise ValueError(metric)


class KNN:
    """Majority vote of the k nearest points.

    Equal distances are ordered by training-set position (stable sort); a vote tie
    goes to the class whose nearest member is closest.
    """

    def __init__(self, k=3, metric="euclidean"):
        self.k, self.metric = k, metric

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y)
        return self

    def neighbours(self, x):
        d = np.array([distance(x, xi, self.metric) for xi in self.X_])
        order = np.argsort(d, kind="stable")[: self.k]
        return [(int(i), float(d[i]), self.y_[i]) for i in order]

    def predict_one(self, x):
        nb = self.neighbours(x)
        votes = Counter(lbl for _, _, lbl in nb)
        top = max(votes.values())
        tied = [c for c, v in votes.items() if v == top]
        if len(tied) == 1:
            return tied[0]
        return min(tied, key=lambda c: min(d for _, d, l in nb if l == c))

    def predict(self, X):
        return np.array([self.predict_one(x) for x in np.asarray(X, float)])
