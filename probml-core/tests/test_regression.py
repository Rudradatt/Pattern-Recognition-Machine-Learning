import numpy as np
import pytest
from scipy import stats

from probml.probability.distributions import Bernoulli, Binomial, Uniform, Gaussian


def test_bernoulli_pmf():
    model = Bernoulli(0.3)
    assert model.pmf(0) == pytest.approx(0.7)
    assert model.pmf(1) == pytest.approx(0.3)
    assert model.pmf(2) == 0.0


def test_bernoulli_moments():
    model = Bernoulli(0.3)
    assert model.mean() == pytest.approx(0.3)
    assert model.variance() == pytest.approx(0.21)


def test_bernoulli_mle():
    model = Bernoulli.fit_mle(np.array([1] * 11 + [0] * 27))
    assert model.p == pytest.approx(11 / 38)


def test_binomial_pmf_against_scipy():
    model = Binomial(20, 0.05)
    for k in range(21):
        assert model.pmf(k) == pytest.approx(stats.binom.pmf(k, 20, 0.05))


def test_binomial_light_bulb_example():
    assert Binomial(20, 0.05).pmf(3) == pytest.approx(0.05958, abs=0.0001)


def test_binomial_cdf():
    model = Binomial(20, 0.05)
    assert model.cdf(2) == pytest.approx(stats.binom.cdf(2, 20, 0.05))


def test_binomial_moments():
    model = Binomial(10, 0.4)
    assert model.mean() == pytest.approx(4.0)
    assert model.variance() == pytest.approx(2.4)


def test_uniform_pdf_cdf():
    model = Uniform(0, 10)
    assert model.pdf(5) == pytest.approx(0.1)
    assert model.cdf(5) == pytest.approx(0.5)
    assert model.cdf(-1) == 0.0
    assert model.cdf(11) == 1.0


def test_uniform_moments():
    model = Uniform(0, 10)
    assert model.mean() == pytest.approx(5.0)
    assert model.variance() == pytest.approx(100 / 12)


def test_gaussian_pdf_cdf():
    model = Gaussian(5, 4)
    assert model.pdf(5) == pytest.approx(stats.norm.pdf(5, loc=5, scale=2))
    assert model.cdf(5) == pytest.approx(0.5)


def test_gaussian_moments():
    model = Gaussian(5, 4)
    assert model.mean() == pytest.approx(5)
    assert model.variance() == pytest.approx(4)


def test_gaussian_mle():
    rng = np.random.default_rng(42)
    data = rng.normal(10, 3, 100000)
    model = Gaussian.fit_mle(data)
    assert model.mean() == pytest.approx(10, abs=0.05)
    assert model.variance() == pytest.approx(9, abs=0.15)


def test_invalid_bernoulli_probability():
    with pytest.raises(ValueError):
        Bernoulli(1.5)


def test_invalid_binomial_parameters():
    with pytest.raises(ValueError):
        Binomial(-1, 0.5)


def test_invalid_uniform_interval():
    with pytest.raises(ValueError):
        Uniform(5, 2)


def test_invalid_gaussian_variance():
    with pytest.raises(ValueError):
        Gaussian(0, 0)
