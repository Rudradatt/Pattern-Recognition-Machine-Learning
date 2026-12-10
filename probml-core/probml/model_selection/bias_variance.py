"""Empirical bias-variance decomposition by simulation.

MSE(x) = Bias^2 + Variance + sigma^2, estimated by training the same model on
many independently drawn training sets D.
"""
import numpy as np
from probml.estimation.map import ridge_fit


def poly_features(x, degree):
    return np.vstack([np.asarray(x, float) ** p for p in range(1, degree + 1)]).T


def bias_variance(f, degree, lam=0.0, sigma=0.3, n_train=30, n_sets=300,
                  x_test=None, seed=0):
    rng = np.random.default_rng(seed)
    x_test = np.linspace(0, 1, 50) if x_test is None else x_test
    preds = np.empty((n_sets, len(x_test)))
    for s in range(n_sets):
        x = rng.uniform(0, 1, n_train)
        y = f(x) + rng.normal(0, sigma, n_train)
        theta = ridge_fit(poly_features(x, degree), y, lam)
        preds[s] = theta[0] + poly_features(x_test, degree) @ theta[1:]
    fbar = preds.mean(0)                                  # ensemble average
    bias2 = float(((f(x_test) - fbar) ** 2).mean())
    var = float(preds.var(0).mean())
    return {"bias2": bias2, "variance": var, "noise": sigma ** 2,
            "total": bias2 + var + sigma ** 2}
