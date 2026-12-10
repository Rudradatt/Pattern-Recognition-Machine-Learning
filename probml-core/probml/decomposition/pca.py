"""PCA via eigen-decomposition of the covariance matrix C = (1/N) Xc^T Xc."""
import numpy as np


class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(0)
        Xc = X - self.mean_
        self.cov_ = Xc.T @ Xc / X.shape[0]
        vals, vecs = np.linalg.eigh(self.cov_)  # cov_ is symmetric, so eigh is exact
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        for j in range(vecs.shape[1]):  # enforce deterministic sign via largest-magnitude entry
            if vecs[np.argmax(np.abs(vecs[:, j])), j] < 0:
                vecs[:, j] = -vecs[:, j]
        self.eigenvalues_, self.components_ = vals, vecs.T  # store PCs as rows
        self.explained_variance_ratio_ = vals / vals.sum()
        return self

    def n_components_for(self, threshold=0.95):
        """Smallest m whose cumulative explained variance >= threshold."""
        cum = np.cumsum(self.explained_variance_ratio_)
        return int(np.searchsorted(cum, threshold - 1e-12) + 1)

    def transform(self, X):
        m = self.n_components or len(self.eigenvalues_)
        return (np.asarray(X, float) - self.mean_) @ self.components_[:m].T

    def inverse_transform(self, Z):
        m = Z.shape[1]
        return Z @ self.components_[:m] + self.mean_

    def fit_transform(self, X):
        return self.fit(X).transform(X)
