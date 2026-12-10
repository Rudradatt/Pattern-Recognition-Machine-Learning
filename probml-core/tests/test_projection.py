import numpy as np
import pytest

from probml.probability.mle import mle_generic
from probml.probability.distributions import Bernoulli, Gaussian


def bernoulli_log_likelihood(params, data):
    p = params[0]
    if not 0 < p < 1:
        return -np.inf
    successes = np.sum(data)
    failures = len(data) - successes
    return successes * np.log(p) + failures * np.log(1 - p)


def gaussian_log_likelihood(params, data):
    mu, sigma2 = params
    if sigma2 <= 0:
        return -np.inf
    n = len(data)
    return -0.5 * n * np.log(2 * np.pi * sigma2) - np.sum((data - mu) ** 2) / (2 * sigma2)


def test_bernoulli_scipy_mle():
    data = np.array([1] * 11 + [0] * 27)
    result = mle_generic(bernoulli_log_likelihood, data, 0.5, method="scipy",
                         bounds=[(1e-9, 1 - 1e-9)])
    assert result == pytest.approx(Bernoulli.fit_mle(data).p, abs=1e-5)


def test_bernoulli_gradient_ascent_mle():
    data = np.array([1] * 11 + [0] * 27)
    result = mle_generic(bernoulli_log_likelihood, data, 0.5,
                         method="gradient_ascent", bounds=[(1e-9, 1 - 1e-9)])
    assert result == pytest.approx(11 / 38, abs=1e-4)


def test_gaussian_scipy_mle():
    data = np.random.default_rng(42).normal(10, 3, 1000)
    result = mle_generic(gaussian_log_likelihood, data, [8, 5], method="scipy",
                         bounds=[(None, None), (1e-9, None)])
    expected = Gaussian.fit_mle(data)
    assert result[0] == pytest.approx(expected.mu, abs=1e-4)
    assert result[1] == pytest.approx(expected.sigma2, abs=1e-4)


def test_invalid_method():
    with pytest.raises(ValueError):
        mle_generic(bernoulli_log_likelihood, np.array([0, 1]), 0.5, method="unknown")
