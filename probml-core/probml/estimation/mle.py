"""Maximum Likelihood Estimation (class lecture: MLE).

theta_MLE = argmax sum_i ln f(x_i; theta)
"""
import numpy as np


def bernoulli_mle(data):
    """theta = S / N  (sample proportion of successes)."""
    return float(np.asarray(data, dtype=float).mean())


def gaussian_mle(data):
    """mu = sample mean, sigma^2 = (1/N) sum (x - mu)^2  (divides by N, not N-1)."""
    data = np.asarray(data, dtype=float)
    mu = data.mean()
    return float(mu), float(((data - mu) ** 2).mean())


def exponential_mle(data):
    """lambda = N / sum(x) = 1 / mean(x)."""
    return float(1.0 / np.asarray(data, dtype=float).mean())


def bernoulli_log_likelihood(theta, data):
    data = np.asarray(data, dtype=float)
    S, N = data.sum(), data.size
    return float(S * np.log(theta) + (N - S) * np.log(1 - theta))


def gaussian_log_likelihood(mu, var, data):
    data = np.asarray(data, dtype=float)
    N = data.size
    return float(-0.5 * N * np.log(2 * np.pi * var)
                 - ((data - mu) ** 2).sum() / (2 * var))


def mle_numeric(log_likelihood, lo, hi, tol=1e-10):
    """Generic 1-D MLE by golden-section search (no closed form needed).

    Used to verify the closed-form answers independently.
    """
    phi = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = log_likelihood(c), log_likelihood(d)
    while abs(b - a) > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = log_likelihood(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = log_likelihood(d)
    return (a + b) / 2
