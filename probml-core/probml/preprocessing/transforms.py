"""Preprocessing (class lecture): imputation, scaling, bag of words.

Golden rule: fit() on TRAINING data only, then transform() train/val/test.
"""
import numpy as np
from collections import Counter


class SimpleImputer:
    """strategy: 'mean' | 'median' | 'most_frequent' | 'constant'."""

    def __init__(self, strategy="mean", fill_value=0):
        self.strategy, self.fill_value = strategy, fill_value

    @staticmethod
    def _missing(col):
        return np.array([v is None or (isinstance(v, float) and np.isnan(v))
                         for v in col])

    def fit(self, X):
        X = np.asarray(X, dtype=object)
        if X.ndim == 1:
            X = X[:, None]
        self.fill_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            ok = [v for v, m in zip(col, self._missing(col)) if not m]
            if self.strategy == "mean":
                self.fill_.append(float(np.mean(np.array(ok, float))))
            elif self.strategy == "median":
                self.fill_.append(float(np.median(np.array(ok, float))))
            elif self.strategy == "most_frequent":
                self.fill_.append(Counter(ok).most_common(1)[0][0])
            elif self.strategy == "constant":
                self.fill_.append(self.fill_value)
            else:
                raise ValueError(self.strategy)
        return self

    def transform(self, X):
        X = np.array(X, dtype=object)
        one_d = X.ndim == 1
        if one_d:
            X = X[:, None]
        for j in range(X.shape[1]):
            X[self._missing(X[:, j]), j] = self.fill_[j]
        return X[:, 0] if one_d else X

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class StandardScaler:
    """z = (x - mu) / sigma  (population std, 1/N)."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_, self.std_ = X.mean(0), X.std(0)
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class MinMaxScaler:
    """x' = (x - min) / (max - min)."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.min_, self.max_ = X.min(0), X.max(0)
        self.rng_ = np.where(self.max_ - self.min_ == 0, 1.0, self.max_ - self.min_)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.min_) / self.rng_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class L2Normalizer:
    """Each ROW divided by its L2 norm (stateless)."""

    def fit(self, X):
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(n == 0, 1.0, n)

    def fit_transform(self, X):
        return self.transform(X)


class BagOfWords:
    """Vocabulary + count vectors (word order ignored)."""

    def fit(self, docs):
        self.vocab_ = sorted({w for d in docs for w in d.lower().split()})
        self.index_ = {w: i for i, w in enumerate(self.vocab_)}
        return self

    def transform(self, docs):
        M = np.zeros((len(docs), len(self.vocab_)))
        for i, d in enumerate(docs):
            for w in d.lower().split():
                if w in self.index_:
                    M[i, self.index_[w]] += 1
        return M

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)


def skewness(x):
    """Third standardised moment."""
    x = np.asarray(x, float)
    return float(((x - x.mean()) ** 3).mean() / x.std() ** 3)
