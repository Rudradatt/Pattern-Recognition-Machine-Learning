"""Logistic (binary) and softmax (multiclass) regression trained by gradient descent."""
import numpy as np


def sigmoid(z):
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out


def softmax(Z):
    Z = np.asarray(Z, float)
    Z = Z - Z.max(axis=-1, keepdims=True)  # shift by max for numerical stability
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)


def binary_cross_entropy(y, yhat, eps=1e-12):
    """J = -(1/N) sum [y ln yhat + (1-y) ln(1-yhat)]."""
    yhat = np.clip(yhat, eps, 1 - eps)
    return float(-(y * np.log(yhat) + (1 - y) * np.log(1 - yhat)).mean())


class LogisticRegression:
    """yhat = sigmoid(Xw + b);  grad_w = X^T(yhat - y)/N,  grad_b = mean(yhat - y).

    l2 > 0 adds (l2/2N)||w||^2  (this is MAP with a Gaussian prior).
    """

    def __init__(self, lr=0.1, epochs=2000, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        N, d = X.shape
        self.w_, self.b_ = np.zeros(d), 0.0
        self.loss_history_ = []
        for _ in range(self.epochs):
            yhat = sigmoid(X @ self.w_ + self.b_)
            err = yhat - y
            self.w_ = self.w_ - self.lr * (X.T @ err / N + self.l2 * self.w_ / N)
            self.b_ = self.b_ - self.lr * err.mean()
            self.loss_history_.append(binary_cross_entropy(y, yhat))
        return self

    def predict_proba(self, X):
        return sigmoid(np.asarray(X, float) @ self.w_ + self.b_)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class SoftmaxRegression:
    """Multiclass: p = softmax(XW + b); loss = -mean ln p[true class]."""

    def __init__(self, lr=0.1, epochs=2000):
        self.lr, self.epochs = lr, epochs

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, int)
        N, d = X.shape
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        Y = (y[:, None] == self.classes_[None, :]).astype(float)  # one-hot encode targets
        self.W_, self.b_ = np.zeros((d, K)), np.zeros(K)
        self.loss_history_ = []
        for _ in range(self.epochs):
            P = softmax(X @ self.W_ + self.b_)
            G = (P - Y) / N
            self.W_ = self.W_ - self.lr * X.T @ G
            self.b_ = self.b_ - self.lr * G.sum(0)
            self.loss_history_.append(float(-np.log(P[Y == 1] + 1e-12).mean()))
        return self

    def predict_proba(self, X):
        return softmax(np.asarray(X, float) @ self.W_ + self.b_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
