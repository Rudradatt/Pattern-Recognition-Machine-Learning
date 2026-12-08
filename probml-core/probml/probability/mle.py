
import numpy as np
from scipy.optimize import minimize


def _numerical_gradient(log_likelihood_fn, params, data, bounds=None):
    params = np.asarray(params, dtype=float)
    gradient = np.zeros_like(params)
    epsilon = 1e-6

    for i in range(len(params)):
        params_plus = params.copy()
        params_minus = params.copy()

        params_plus[i] += epsilon
        params_minus[i] -= epsilon

        if bounds is not None:
            lower, upper = bounds[i]

            if upper is not None:
                params_plus[i] = min(params_plus[i], upper)

            if lower is not None:
                params_minus[i] = max(params_minus[i], lower)

        difference = params_plus[i] - params_minus[i]

        if difference == 0:
            gradient[i] = 0.0
        else:
            f_plus = log_likelihood_fn(params_plus, data)
            f_minus = log_likelihood_fn(params_minus, data)

            gradient[i] = (f_plus - f_minus) / difference

    return gradient


def mle_generic(
    log_likelihood_fn,
    data,
    initial_guess,
    method="gradient_ascent",
    bounds=None,
    max_iter=10000,
    tolerance=1e-8
):
    """
    Generic Maximum Likelihood Estimation.

    Parameters
    ----------
    log_likelihood_fn : callable
        Function accepting (parameters, data) and returning log-likelihood.

    data : array-like
        Observed dataset.

    initial_guess : float or array-like
        Initial parameter estimate.

    method : str
        'gradient_ascent' or 'scipy'.

    bounds : sequence, optional
        Parameter bounds, e.g. [(0, 1)] for Bernoulli probability.

    max_iter : int
        Maximum iterations.

    tolerance : float
        Convergence tolerance.

    Returns
    -------
    float or numpy.ndarray
        Estimated parameters that maximize log-likelihood.
    """

    original_guess = np.asarray(initial_guess, dtype=float)
    scalar_input = original_guess.ndim == 0

    params = np.atleast_1d(original_guess).astype(float)

    if params.size == 0:
        raise ValueError("Initial guess cannot be empty.")

    if bounds is not None:
        if len(bounds) != len(params):
            raise ValueError("Number of bounds must match parameters.")

        for i, (lower, upper) in enumerate(bounds):
            if lower is not None and params[i] < lower:
                raise ValueError("Initial guess is below its lower bound.")
            if upper is not None and params[i] > upper:
                raise ValueError("Initial guess is above its upper bound.")

    def objective(p):
        value = log_likelihood_fn(p, data)

        if not np.isfinite(value):
            return 1e100

        return -float(value)

    if method == "scipy":
        result = minimize(
            objective,
            params,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": max_iter, "ftol": tolerance}
        )

        if not result.success and not np.isfinite(result.fun):
            raise RuntimeError("Numerical optimization failed.")

        estimated_params = result.x

    elif method == "gradient_ascent":
        estimated_params = params.copy()
        current_value = float(log_likelihood_fn(estimated_params, data))

        if not np.isfinite(current_value):
            raise ValueError("Initial guess gives an invalid log-likelihood.")

        for _ in range(max_iter):
            gradient = _numerical_gradient(
                log_likelihood_fn,
                estimated_params,
                data,
                bounds
            )

            if np.linalg.norm(gradient) < tolerance:
                break

            learning_rate = 1.0
            accepted = False

            while learning_rate > 1e-12:
                candidate = estimated_params + learning_rate * gradient

                if bounds is not None:
                    for i, (lower, upper) in enumerate(bounds):
                        if lower is not None:
                            candidate[i] = max(candidate[i], lower)
                        if upper is not None:
                            candidate[i] = min(candidate[i], upper)

                candidate_value = float(
                    log_likelihood_fn(candidate, data)
                )

                if (
                    np.isfinite(candidate_value)
                    and candidate_value > current_value
                ):
                    accepted = True
                    break

                learning_rate *= 0.5

            if not accepted:
                break

            improvement = candidate_value - current_value

            estimated_params = candidate
            current_value = candidate_value

            if improvement < tolerance:
                break

    else:
        raise ValueError(
            "method must be 'gradient_ascent' or 'scipy'."
        )

    if scalar_input:
        return float(estimated_params[0])

    return estimated_params


if __name__ == "__main__":
    from distributions import Bernoulli, Gaussian

    print("GENERIC MLE TESTING")

    # TEST 1: BERNOULLI MLE

    print("1. BERNOULLI MLE")

    bernoulli_data = np.array([1] * 11 + [0] * 27)

    def bernoulli_log_likelihood(params, data):
        p = params[0]

        if not 0 < p < 1:
            return -np.inf

        successes = np.sum(data)
        failures = len(data) - successes

        return (
            successes * np.log(p)
            + failures * np.log(1 - p)
        )

    bernoulli_closed = Bernoulli.fit_mle(bernoulli_data)

    bernoulli_numeric = mle_generic(
        bernoulli_log_likelihood,
        bernoulli_data,
        initial_guess=0.5,
        method="scipy",
        bounds=[(1e-9, 1 - 1e-9)]
    )

    bernoulli_gradient = mle_generic(
        bernoulli_log_likelihood,
        bernoulli_data,
        initial_guess=0.5,
        method="gradient_ascent",
        bounds=[(1e-9, 1 - 1e-9)]
    )

    print("Closed-form MLE:", bernoulli_closed.p)
    print("Scipy numerical MLE:", bernoulli_numeric)
    print("Gradient ascent MLE:", bernoulli_gradient)

    # TEST 2: GAUSSIAN MLE

    print("\n2. GAUSSIAN MLE")

    rng = np.random.default_rng(42)

    gaussian_data = rng.normal(
        loc=10,
        scale=3,
        size=1000
    )

    def gaussian_log_likelihood(params, data):
        mu, sigma2 = params

        if sigma2 <= 0:
            return -np.inf

        n = len(data)

        return -0.5 * n * np.log(2 * np.pi * sigma2) - (
            np.sum((data - mu) ** 2) / (2 * sigma2)
        )

    gaussian_closed = Gaussian.fit_mle(gaussian_data)

    gaussian_numeric = mle_generic(
        gaussian_log_likelihood,
        gaussian_data,
        initial_guess=[8, 5],
        method="scipy",
        bounds=[(None, None), (1e-9, None)]
    )

    gaussian_gradient = mle_generic(
        gaussian_log_likelihood,
        gaussian_data,
        initial_guess=[8, 5],
        method="gradient_ascent",
        bounds=[(None, None), (1e-9, None)]
    )

    print("Closed-form mean:", gaussian_closed.mu)
    print("Numerical mean:", gaussian_numeric[0])

    print("Closed-form variance:", gaussian_closed.sigma2)
    print("Numerical variance:", gaussian_numeric[1])

    print("\nGradient ascent mean:", gaussian_gradient[0])
    print("Gradient ascent variance:", gaussian_gradient[1])


    print("\n3. COMPARISON")

    print(
        "Bernoulli estimates match:",
        np.isclose(bernoulli_closed.p, bernoulli_numeric, atol=1e-5)
    )

    print(
        "Gaussian estimates match:",
        np.allclose(
            [gaussian_closed.mu, gaussian_closed.sigma2],
            gaussian_numeric,
            atol=1e-4
        )
    )

    print("EXECUTION COMPLETED")
