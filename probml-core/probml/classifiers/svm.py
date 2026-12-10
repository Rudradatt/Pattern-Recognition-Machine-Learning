"""Linear soft-margin SVM.

min  1/2 ||w||^2 + C * sum_i xi_i   s.t.  y_i (w.x_i + b) >= 1 - xi_i
Hinge form: xi_i = max(0, 1 - y_i (w.x_i + b)).  Solved by sub-gradient descent.
Labels must be +1 / -1.
"""
import numpy as np


class LinearSVM:
    def __init__(self, C=10.0, lr=0.01, epochs=20000):
        self.C, self.lr, self.epochs = C, lr, epochs

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        N, d = X.shape
        w, b = np.zeros(d), 0.0
        for t in range(1, self.epochs + 1):
            m = y * (X @ w + b)
            viol = m < 1                                   # points with slack
            gw = w - self.C * (y[viol, None] * X[viol]).sum(0)
            gb = -self.C * y[viol].sum()
            step = self.lr / np.sqrt(t)
            w = w - step * gw
            b = b - step * gb
        self.w_, self.b_ = w, b
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.w_ + self.b_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)

    @property
    def margin_(self):
        """Margin = 2 / ||w||."""
        return 2.0 / np.linalg.norm(self.w_)

    def slack(self, X, y):
        return np.maximum(0, 1 - np.asarray(y) * self.decision_function(X))

    def support_vectors(self, X, y, tol=0.05):
        """Points on or inside the margin: y(w.x+b) <= 1 + tol."""
        m = np.asarray(y) * self.decision_function(X)
        return np.where(m <= 1 + tol)[0]
