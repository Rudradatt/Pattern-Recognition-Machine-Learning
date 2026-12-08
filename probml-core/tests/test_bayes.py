import numpy as np
import pytest

from probml.stats.moments import (
    sample_mean, sample_variance, covariance, correlation_coefficient,
    covariance_matrix, correlation_matrix
)


def test_sample_mean():
    assert sample_mean([1, 2, 3, 4, 5]) == pytest.approx(3.0)


def test_population_variance():
    assert sample_variance([1, 2, 3, 4, 5]) == pytest.approx(2.0)


def test_sample_variance():
    assert sample_variance([1, 2, 3, 4, 5], bias_correction=True) == pytest.approx(2.5)


def test_hours_marks_covariance():
    assert covariance([1, 2, 3, 4, 5], [4, 2, 8, 6, 10]) == pytest.approx(3.2)


def test_hours_marks_correlation():
    assert correlation_coefficient([1, 2, 3, 4, 5], [4, 2, 8, 6, 10]) == pytest.approx(0.8)


def test_correlation_exam_example():
    assert correlation_coefficient([1, 2, 3], [1, 3, 2]) == pytest.approx(0.5)


def test_covariance_matrix_against_numpy():
    X = np.array([[1, 4, 2], [2, 2, 3], [3, 8, 5], [4, 6, 4], [5, 10, 6]])
    assert np.allclose(covariance_matrix(X), np.cov(X.T, bias=True))


def test_correlation_matrix_against_numpy():
    X = np.array([[1, 4, 2], [2, 2, 3], [3, 8, 5], [4, 6, 4], [5, 10, 6]])
    assert np.allclose(correlation_matrix(X), np.corrcoef(X.T))


def test_covariance_matrix_symmetric():
    X = np.random.default_rng(42).normal(size=(100, 4))
    result = covariance_matrix(X)
    assert np.allclose(result, result.T)


def test_correlation_matrix_diagonal():
    X = np.random.default_rng(42).normal(size=(100, 4))
    assert np.allclose(np.diag(correlation_matrix(X)), 1.0)


def test_empty_data_raises_error():
    with pytest.raises(ValueError):
        sample_mean([])


def test_constant_feature_correlation_raises_error():
    X = np.array([[1, 2], [1, 3], [1, 4]])
    with pytest.raises(ValueError):
        correlation_matrix(X)
