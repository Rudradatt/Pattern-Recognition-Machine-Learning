
import math
import numpy as np


class Bernoulli:
    def __init__(self, p: float):
        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1.")

        self.p = p

    def pmf(self, x: int) -> float:
        if x not in (0, 1):
            return 0.0

        return (self.p ** x) * ((1 - self.p) ** (1 - x))

    def mean(self) -> float:
        return self.p

    def variance(self) -> float:
        return self.p * (1 - self.p)

    @classmethod
    def fit_mle(cls, data: np.ndarray) -> "Bernoulli":
        data = np.asarray(data)

        if data.size == 0:
            raise ValueError("Data cannot be empty.")

        if not np.all(np.isin(data, [0, 1])):
            raise ValueError("Bernoulli data must contain only 0 and 1.")

        p_hat = np.mean(data)

        return cls(float(p_hat))


class Binomial:
    def __init__(self, n: int, p: float):
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 0:
            raise ValueError("n must be a non-negative integer.")

        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1.")

        self.n = n
        self.p = p

    def pmf(self, k: int) -> float:
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
            return 0.0

        if k < 0 or k > self.n:
            return 0.0

        return (
            math.comb(self.n, k)
            * (self.p ** k)
            * ((1 - self.p) ** (self.n - k))
        )

    def cdf(self, k: int) -> float:
        if k < 0:
            return 0.0

        if k >= self.n:
            return 1.0

        return sum(self.pmf(i) for i in range(k + 1))

    def mean(self) -> float:
        return self.n * self.p

    def variance(self) -> float:
        return self.n * self.p * (1 - self.p)


class Uniform:
    def __init__(self, a: float, b: float):
        if a >= b:
            raise ValueError("a must be smaller than b.")

        self.a = a
        self.b = b

    def pdf(self, x: float) -> float:
        if self.a <= x <= self.b:
            return 1 / (self.b - self.a)

        return 0.0

    def cdf(self, x: float) -> float:
        if x < self.a:
            return 0.0

        if x > self.b:
            return 1.0

        return (x - self.a) / (self.b - self.a)

    def mean(self) -> float:
        return (self.a + self.b) / 2

    def variance(self) -> float:
        return ((self.b - self.a) ** 2) / 12


class Gaussian:
    def __init__(self, mu: float, sigma2: float):
        if sigma2 <= 0:
            raise ValueError("sigma2 must be greater than 0.")

        self.mu = mu
        self.sigma2 = sigma2

    def pdf(self, x: float) -> float:
        return (
            1 / math.sqrt(2 * math.pi * self.sigma2)
        ) * math.exp(
            -0.5 * ((x - self.mu) ** 2) / self.sigma2
        )

    def cdf(self, x: float) -> float:
        sigma = math.sqrt(self.sigma2)

        z = (x - self.mu) / (sigma * math.sqrt(2))

        return 0.5 * (1 + math.erf(z))

    def mean(self) -> float:
        return self.mu

    def variance(self) -> float:
        return self.sigma2

    @classmethod
    def fit_mle(cls, data: np.ndarray) -> "Gaussian":
        data = np.asarray(data, dtype=float)

        if data.size == 0:
            raise ValueError("Data cannot be empty.")

        mu_hat = np.mean(data)

        sigma2_hat = np.mean((data - mu_hat) ** 2)

        if sigma2_hat <= 0:
            raise ValueError("Gaussian MLE requires non-zero data variance.")

        return cls(float(mu_hat), float(sigma2_hat))



if __name__ == "__main__":
    from scipy import stats

    rng = np.random.default_rng(42)

    print("\n========== PROBML DISTRIBUTIONS ==========\n")

    # 1. Bernoulli Distribution
    print("1. BERNOULLI DISTRIBUTION")

    bernoulli = Bernoulli(0.3)

    print("P(X=0):", bernoulli.pmf(0))
    print("P(X=1):", bernoulli.pmf(1))
    print("Mean:", bernoulli.mean())
    print("Variance:", bernoulli.variance())

    data = np.array([1] * 11 + [0] * 27)
    fitted = Bernoulli.fit_mle(data)

    print("MLE estimate of p:", fitted.p)
    print("Expected p:", 11 / 38)
    print("Scipy P(X=1):", stats.bernoulli.pmf(1, 0.3))

    # 2. Binomial Distribution
    print("\n2. BINOMIAL DISTRIBUTION")

    binomial = Binomial(20, 0.05)

    print("P(X=3):", binomial.pmf(3))
    print("Scipy P(X=3):", stats.binom.pmf(3, 20, 0.05))
    print("P(X<=2):", binomial.cdf(2))
    print("Scipy P(X<=2):", stats.binom.cdf(2, 20, 0.05))
    print("Mean:", binomial.mean())
    print("Variance:", binomial.variance())

    # 3. Uniform Distribution
    print("\n3. UNIFORM DISTRIBUTION")

    uniform = Uniform(0, 10)

    print("PDF at x=5:", uniform.pdf(5))
    print("CDF at x=5:", uniform.cdf(5))
    print("Mean:", uniform.mean())
    print("Variance:", uniform.variance())

    print("Scipy PDF at x=5:", stats.uniform.pdf(5, loc=0, scale=10))
    print("Scipy CDF at x=5:", stats.uniform.cdf(5, loc=0, scale=10))

    # 4. Gaussian Distribution
    print("\n4. GAUSSIAN DISTRIBUTION")

    gaussian = Gaussian(5, 4)

    print("PDF at x=5:", gaussian.pdf(5))
    print("CDF at x=5:", gaussian.cdf(5))
    print("Mean:", gaussian.mean())
    print("Variance:", gaussian.variance())

    print("Scipy PDF at x=5:", stats.norm.pdf(5, loc=5, scale=2))
    print("Scipy CDF at x=5:", stats.norm.cdf(5, loc=5, scale=2))

    # 5. Gaussian MLE
    print("\n5. GAUSSIAN MLE")

    sample = rng.normal(10, 3, 100000)
    fitted_gaussian = Gaussian.fit_mle(sample)

    print("Estimated mean:", fitted_gaussian.mean())
    print("Estimated variance:", fitted_gaussian.variance())
    print("Actual mean:", 10)
    print("Actual variance:", 9)

    # 6. Law of Large Numbers
    print("\n6. LAW OF LARGE NUMBERS")

    samples = rng.binomial(10, 0.4, 100000)
    binomial = Binomial(10, 0.4)

    print("Theoretical mean:", binomial.mean())
    print("Empirical mean:", np.mean(samples))
    print("Theoretical variance:", binomial.variance())
    print("Empirical variance:", np.var(samples))

    # 7. Validation against SciPy
    print("\n7. SCIPY VALIDATION")

    print(
        "Bernoulli:",
        np.isclose(bernoulli.pmf(1), stats.bernoulli.pmf(1, 0.3))
    )

    print(
        "Binomial:",
        np.isclose(binomial.pmf(3), stats.binom.pmf(3, 10, 0.4))
    )

    print(
        "Uniform:",
        np.isclose(uniform.pdf(5), stats.uniform.pdf(5, loc=0, scale=10))
    )

    print(
        "Gaussian:",
        np.isclose(gaussian.pdf(5), stats.norm.pdf(5, loc=5, scale=2))
    )

    print("EXECUTION COMPLETED")
