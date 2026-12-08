import numpy as np

try:
    from probml.linalg.projection import gram_schmidt
except ModuleNotFoundError:
    from probml.linalg.projection import gram_schmidt


class LinearRegression:

    def __init__(self):
        self.weights_ = None
        self.bias_ = None
        self.loss_history_ = []

    def fit_normal_equations(
        self,
        X: np.ndarray,
        y: np.ndarray,
        fit_intercept=True
    ):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if y.ndim != 1:
            y = y.ravel()

        if fit_intercept:
            X_design = np.column_stack(
                [np.ones(X.shape[0]), X]
            )
        else:
            X_design = X

        XtX = X_design.T @ X_design
        Xty = X_design.T @ y

        beta = np.linalg.solve(XtX, Xty)

        if fit_intercept:
            self.bias_ = beta[0]
            self.weights_ = beta[1:]
        else:
            self.bias_ = 0.0
            self.weights_ = beta

        return self

    def fit_projection(
        self,
        X: np.ndarray,
        y: np.ndarray
    ):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if y.ndim != 1:
            y = y.ravel()

        X_design = np.column_stack(
            [np.ones(X.shape[0]), X]
        )

        orthogonal_basis = gram_schmidt(
            [X_design[:, i] for i in range(X_design.shape[1])]
        )

        Q = np.column_stack(orthogonal_basis)

        coefficients = np.array([
            np.dot(y, q) / np.dot(q, q)
            for q in orthogonal_basis
        ])

        R = np.zeros(
            (X_design.shape[1], X_design.shape[1])
        )

        for i in range(X_design.shape[1]):
            for j in range(i, X_design.shape[1]):
                R[i, j] = np.dot(
                    orthogonal_basis[i],
                    X_design[:, j]
                ) / np.dot(
                    orthogonal_basis[i],
                    orthogonal_basis[i]
                )

        beta = np.zeros(X_design.shape[1])

        for i in range(len(beta) - 1, -1, -1):
            value = coefficients[i]

            for j in range(i + 1, len(beta)):
                value -= R[i, j] * beta[j]

            beta[i] = value / R[i, i]

        self.bias_ = beta[0]
        self.weights_ = beta[1:]

        return self

    def fit_gradient_descent(
        self,
        X,
        y,
        lr=0.01,
        epochs=1000,
        fit_intercept=True
    ):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if y.ndim != 1:
            y = y.ravel()

        n_samples, n_features = X.shape

        w = np.zeros(n_features)

        if fit_intercept:
            b = 0.0
        else:
            b = 0.0

        self.loss_history_ = []

        for _ in range(epochs):

            y_pred = X @ w + b

            error = y - y_pred

            grad_w = -(2 / n_samples) * X.T @ error

            if fit_intercept:
                grad_b = -(2 / n_samples) * np.sum(error)
            else:
                grad_b = 0.0

            w -= lr * grad_w

            if fit_intercept:
                b -= lr * grad_b

            loss = np.mean(error ** 2)

            self.loss_history_.append(loss)

        self.weights_ = w
        self.bias_ = b

        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)

        return X @ self.weights_ + self.bias_

    def mse(self, X, y) -> float:
        y = np.asarray(y, dtype=float)

        predictions = self.predict(X)

        return float(
            np.mean((y - predictions) ** 2)
        )

    def residuals(self, X, y) -> np.ndarray:
        y = np.asarray(y, dtype=float)

        return y - self.predict(X)


if __name__ == "__main__":

    print("Running regression.py tests...\n")

    X = np.array([
        [1.0],
        [2.0],
        [3.0],
        [4.0],
        [5.0]
    ])

    y = np.array([
        3.0,
        5.0,
        7.0,
        9.0,
        11.0
    ])

    model_normal = LinearRegression()
    model_normal.fit_normal_equations(
        X,
        y,
        fit_intercept=True
    )

    model_projection = LinearRegression()
    model_projection.fit_projection(
        X,
        y
    )

    model_gd = LinearRegression()
    model_gd.fit_gradient_descent(
        X,
        y,
        lr=0.01,
        epochs=10000,
        fit_intercept=True
    )

    print("Normal Equations:")
    print("  weights:", model_normal.weights_)
    print("  bias:", model_normal.bias_)

    print("\nProjection:")
    print("  weights:", model_projection.weights_)
    print("  bias:", model_projection.bias_)

    print("\nGradient Descent:")
    print("  weights:", model_gd.weights_)
    print("  bias:", model_gd.bias_)

    assert np.allclose(
        model_normal.weights_,
        model_projection.weights_,
        atol=1e-4
    )

    assert np.isclose(
        model_normal.bias_,
        model_projection.bias_,
        atol=1e-4
    )

    assert np.allclose(
        model_normal.weights_,
        model_gd.weights_,
        atol=1e-3
    )

    assert np.isclose(
        model_normal.bias_,
        model_gd.bias_,
        atol=1e-3
    )

    print("\nTest 1: All three methods agree")


    residuals = model_normal.residuals(X, y)

    for i in range(X.shape[1]):
        dot_product = np.dot(
            residuals,
            X[:, i]
        )

        assert abs(dot_product) < 1e-9

    print("Test 2: Residuals are orthogonal to feature columns")


    model_no_bias = LinearRegression()

    model_no_bias.fit_normal_equations(
        X,
        y,
        fit_intercept=False
    )

    expected_weight = np.sum(X[:, 0] * y) / np.sum(X[:, 0] ** 2)

    assert np.isclose(
        model_no_bias.weights_[0],
        expected_weight,
        atol=1e-9
    )

    print("Test 3: No-bias solution matches analytical formula")


    model_no_bias_gd = LinearRegression()

    model_no_bias_gd.fit_gradient_descent(
        X,
        y,
        lr=0.01,
        epochs=10000,
        fit_intercept=False
    )

    assert np.isclose(
        model_no_bias_gd.weights_[0],
        expected_weight,
        atol=1e-3
    )

    print("Test 4: No-bias gradient descent converges")


    assert model_normal.mse(X, y) < 1e-9

    print("Test 5: MSE is approximately zero")


    assert len(model_gd.loss_history_) == 10000

    assert (
        model_gd.loss_history_[-1]
        < model_gd.loss_history_[0]
    )

    print("Test 6: Gradient descent loss converges")

    print("ALL REGRESSION TESTS PASSED")
