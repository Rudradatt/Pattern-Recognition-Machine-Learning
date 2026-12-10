"""Maximum A Posteriori estimation (class lecture: MAP, conjugate prior, Ridge).

theta_MAP = argmax [ l(theta) + ln P(theta) ]
"""
import numpy as np


def beta_posterior(S, N, alpha, beta):
    """Posterior Beta(S+alpha, N-S+beta) for Bernoulli data with a Beta prior."""
    return S + alpha, N - S + beta


def beta_bernoulli_map(S, N, alpha, beta):
    """theta_MAP = (S + alpha - 1) / (N + alpha + beta - 2)  (posterior mode)."""
    return (S + alpha - 1) / (N + alpha + beta - 2)


def beta_posterior_mean(S, N, alpha, beta):
    return (S + alpha) / (N + alpha + beta)


def prior_mode(alpha, beta):
    return (alpha - 1) / (alpha + beta - 2)


def data_weight_beta(N, alpha, beta):
    """w in theta_MAP = w*theta_MLE + (1-w)*theta_prior."""
    return N / (N + alpha + beta - 2)


def gaussian_mean_map(x, sigma2, h0, sigma0_2):
    """MAP of a Gaussian mean with prior N(h0, sigma0^2).

    Returns (theta_map, w) with theta_map = w*xbar + (1-w)*h0.
    """
    x = np.asarray(x, dtype=float)
    N, xbar = x.size, x.mean()
    w = N * sigma0_2 / (N * sigma0_2 + sigma2)
    return float(w * xbar + (1 - w) * h0), float(w)


def ridge_fit(X, y, lam, fit_intercept=True):
    """Ridge = MAP with a Gaussian prior on the weights, lambda = sigma^2 / tau^2.

    theta = (X^T X + lambda I)^-1 X^T y.  The intercept is NOT penalised.
    Returns theta with theta[0] = intercept if fit_intercept.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if fit_intercept:
        X = np.hstack([np.ones((X.shape[0], 1)), X])
    P = lam * np.eye(X.shape[1])
    if fit_intercept:
        P[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + P, X.T @ y)
