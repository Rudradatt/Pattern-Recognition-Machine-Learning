import numpy as np
import pytest

from probml.linalg.regression import LinearRegression


@pytest.fixture
def regression_data():
    X = np.array([[1], [2], [3], [4], [5]], dtype=float)
    y = np.array([3, 5, 7, 9, 11], dtype=float)
    return X, y


def test_normal_equation(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_normal_equations(X, y)
    assert model.weights_[0] == pytest.approx(2.0)
    assert model.bias_ == pytest.approx(1.0)


def test_projection_regression(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_projection(X, y)
    assert model.weights_[0] == pytest.approx(2.0)
    assert model.bias_ == pytest.approx(1.0)


def test_gradient_descent(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_gradient_descent(X, y, lr=0.01, epochs=5000)
    assert model.weights_[0] == pytest.approx(2.0, abs=0.02)
    assert model.bias_ == pytest.approx(1.0, abs=0.05)


def test_prediction(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_normal_equations(X, y)
    assert np.allclose(model.predict(X), y)


def test_mse(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_normal_equations(X, y)
    assert model.mse(X, y) < 1e-10


def test_residuals(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_normal_equations(X, y)
    assert np.allclose(model.residuals(X, y), 0, atol=1e-10)
