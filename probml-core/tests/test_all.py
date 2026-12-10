import numpy as np
import pytest
from scipy import stats
from sklearn.decomposition import PCA as SkPCA
from sklearn.linear_model import LogisticRegression as SkLR, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler as SkMM, StandardScaler as SkSS

from probml.classifiers.knn import KNN
from probml.classifiers.logistic import (
    LogisticRegression,
    SoftmaxRegression,
    sigmoid,
    softmax,
)
from probml.classifiers.naive_bayes import GaussianNaiveBayes, MultinomialNaiveBayes
from probml.classifiers.svm import LinearSVM
from probml.decomposition.pca import PCA
from probml.estimation.map import (
    beta_bernoulli_map,
    data_weight_beta,
    gaussian_mean_map,
    prior_mode,
    ridge_fit,
)
from probml.estimation.mle import (
    bernoulli_log_likelihood,
    bernoulli_mle,
    exponential_mle,
    gaussian_log_likelihood,
    gaussian_mle,
    mle_numeric,
)
from probml.info.entropy import cross_entropy, entropy, kl_divergence
from probml.linalg.projection import (
    gram_schmidt,
    orthogonal_component,
    project,
    verify_orthogonal_basis,
)
from probml.linalg.regression import LinearRegression
from probml.linalg.vector_space import (
    cosine_similarity,
    euclidean_distance,
    inner_product,
    is_linearly_independent,
    is_orthogonal,
    is_orthonormal,
    norm,
)
from probml.metrics import (
    accuracy,
    confusion_counts,
    f1_score,
    mae,
    mse,
    precision,
    recall,
    rmse,
)
from probml.model_selection.bias_variance import bias_variance
from probml.model_selection.cv import (
    cross_val_score,
    kfold_indices,
    stratified_kfold_indices,
    time_series_split,
)
from probml.preprocessing.transforms import (
    BagOfWords,
    L2Normalizer,
    MinMaxScaler,
    SimpleImputer,
    StandardScaler,
)
from probml.probability.distributions import Bernoulli, Binomial, Gaussian, Uniform
from probml.probability.mle import mle_generic
from probml.probability.sigma_algebra import complement, is_sigma_algebra
from probml.stats.clt import excess_kurtosis, standardized_sums
from probml.stats.moments import (
    correlation_coefficient,
    correlation_matrix,
    covariance,
    covariance_matrix,
    sample_mean,
    sample_variance,
)


@pytest.fixture
def regression_data():
    X = np.array([[1], [2], [3], [4], [5]], dtype=float)
    y = np.array([3, 5, 7, 9, 11], dtype=float)
    return X, y


def text_data():
    X = [
        ["free", "money", "now"],
        ["free", "offer", "now"],
        ["meeting", "schedule", "today"],
        ["meeting", "project", "today"],
    ]
    y = ["spam", "spam", "not_spam", "not_spam"]
    return X, y


def _bernoulli_param_log_likelihood(params, data):
    p = params[0]
    if not 0 < p < 1:
        return -np.inf
    successes = np.sum(data)
    failures = len(data) - successes
    return successes * np.log(p) + failures * np.log(1 - p)


def _gaussian_param_log_likelihood(params, data):
    mu, sigma2 = params
    if sigma2 <= 0:
        return -np.inf
    n = len(data)
    return -0.5 * n * np.log(2 * np.pi * sigma2) - np.sum((data - mu) ** 2) / (2 * sigma2)


# --- Probability & Sigma-Algebras ---
# Set complement drops elements in A from the sample space omega.
def test_complement():
    omega = {1, 2, 3, 4}
    assert complement(omega, {1, 2}) == {3, 4}


# Empty set, sample space, and complement/union closures satisfy sigma-algebra axioms.
def test_valid_sigma_algebra():
    omega = {1, 2, 3, 4, 5, 6}
    family = [set(), omega, {1, 2}, {3, 4, 5, 6}]
    valid, message = is_sigma_algebra(omega, family)
    assert valid
    assert message == ""


# Omitting omega from the family fails with a sample-space diagnostic.
def test_missing_sample_space():
    omega = {1, 2, 3}
    family = [set(), {1}, {2, 3}]
    valid, message = is_sigma_algebra(omega, family)
    assert not valid
    assert "sample space" in message.lower()


# Missing an event's complement fails closure under complementation.
def test_missing_complement():
    omega = {1, 2, 3, 4}
    family = [set(), omega, {1, 2}]
    valid, message = is_sigma_algebra(omega, family)
    assert not valid
    assert "complement" in message.lower()


# Including events without their pairwise union fails union closure.
def test_missing_union():
    omega = {1, 2, 3, 4, 5, 6}
    family = [
        set(), omega, {1, 2}, {3, 4, 5, 6},
        {1, 3}, {2, 4, 5, 6}
    ]
    valid, message = is_sigma_algebra(omega, family)
    assert not valid
    assert "union" in message.lower()


# --- Probability Distributions ---
# Bernoulli PMF evaluates 1-p at 0, p at 1, and 0 outside {0, 1}.
def test_bernoulli_pmf():
    model = Bernoulli(0.3)
    assert model.pmf(0) == pytest.approx(0.7)
    assert model.pmf(1) == pytest.approx(0.3)
    assert model.pmf(2) == 0.0


# Bernoulli mean and variance match p and p(1 - p).
def test_bernoulli_moments():
    model = Bernoulli(0.3)
    assert model.mean() == pytest.approx(0.3)
    assert model.variance() == pytest.approx(0.21)


# Bernoulli.fit_mle recovers the sample proportion of successes.
def test_bernoulli_mle():
    model = Bernoulli.fit_mle(np.array([1] * 11 + [0] * 27))
    assert model.p == pytest.approx(11 / 38)


# Binomial PMF matches scipy.stats.binom across the full support 0..n.
def test_binomial_pmf_against_scipy():
    model = Binomial(20, 0.05)
    for k in range(21):
        assert model.pmf(k) == pytest.approx(stats.binom.pmf(k, 20, 0.05))


# Binomial(20, 0.05) PMF at k=3 matches the worked light-bulb example.
def test_binomial_light_bulb_example():
    assert Binomial(20, 0.05).pmf(3) == pytest.approx(0.05958, abs=0.0001)


# Binomial CDF accumulates probabilities to match scipy.stats.binom.cdf.
def test_binomial_cdf():
    model = Binomial(20, 0.05)
    assert model.cdf(2) == pytest.approx(stats.binom.cdf(2, 20, 0.05))


# Binomial mean and variance match np and np(1 - p).
def test_binomial_moments():
    model = Binomial(10, 0.4)
    assert model.mean() == pytest.approx(4.0)
    assert model.variance() == pytest.approx(2.4)


# Uniform PDF and CDF behave accurately inside and outside [a, b].
def test_uniform_pdf_cdf():
    model = Uniform(0, 10)
    assert model.pdf(5) == pytest.approx(0.1)
    assert model.cdf(5) == pytest.approx(0.5)
    assert model.cdf(-1) == 0.0
    assert model.cdf(11) == 1.0


# Uniform mean and variance match (a + b)/2 and (b - a)^2 / 12.
def test_uniform_moments():
    model = Uniform(0, 10)
    assert model.mean() == pytest.approx(5.0)
    assert model.variance() == pytest.approx(100 / 12)


# Gaussian PDF and CDF match scipy.stats.norm at the mean.
def test_gaussian_pdf_cdf():
    model = Gaussian(5, 4)
    assert model.pdf(5) == pytest.approx(stats.norm.pdf(5, loc=5, scale=2))
    assert model.cdf(5) == pytest.approx(0.5)


# Gaussian mean and variance return the configured mu and sigma2.
def test_gaussian_moments():
    model = Gaussian(5, 4)
    assert model.mean() == pytest.approx(5)
    assert model.variance() == pytest.approx(4)


# Gaussian.fit_mle recovers population mean and variance from a large sample.
def test_gaussian_distribution_mle():
    rng = np.random.default_rng(42)
    data = rng.normal(10, 3, 100000)
    model = Gaussian.fit_mle(data)
    assert model.mean() == pytest.approx(10, abs=0.05)
    assert model.variance() == pytest.approx(9, abs=0.15)


# Bernoulli rejects probabilities outside [0, 1].
def test_invalid_bernoulli_probability():
    with pytest.raises(ValueError):
        Bernoulli(1.5)


# Binomial rejects a negative trial count n.
def test_invalid_binomial_parameters():
    with pytest.raises(ValueError):
        Binomial(-1, 0.5)


# Uniform rejects intervals where a >= b.
def test_invalid_uniform_interval():
    with pytest.raises(ValueError):
        Uniform(5, 2)


# Gaussian rejects non-positive variance sigma2 <= 0.
def test_invalid_gaussian_variance():
    with pytest.raises(ValueError):
        Gaussian(0, 0)


# --- Statistical Moments & CLT ---
# Sample mean computes the arithmetic average of the input sequence.
def test_sample_mean():
    assert sample_mean([1, 2, 3, 4, 5]) == pytest.approx(3.0)


# Default sample_variance divides by N for population variance.
def test_population_variance():
    assert sample_variance([1, 2, 3, 4, 5]) == pytest.approx(2.0)


# Enabling bias_correction divides by N - 1 for unbiased sample variance.
def test_sample_variance():
    assert sample_variance([1, 2, 3, 4, 5], bias_correction=True) == pytest.approx(2.5)


# Covariance matches the hand-calculated hours-vs-marks dataset.
def test_hours_marks_covariance():
    assert covariance([1, 2, 3, 4, 5], [4, 2, 8, 6, 10]) == pytest.approx(3.2)


# Pearson correlation matches 0.8 on the hours-vs-marks dataset.
def test_hours_marks_correlation():
    assert correlation_coefficient([1, 2, 3, 4, 5], [4, 2, 8, 6, 10]) == pytest.approx(0.8)


# Pearson correlation matches the 0.5 exam example.
def test_correlation_exam_example():
    assert correlation_coefficient([1, 2, 3], [1, 3, 2]) == pytest.approx(0.5)


# Population covariance_matrix agrees with numpy.cov(..., bias=True).
def test_covariance_matrix_against_numpy():
    X = np.array([[1, 4, 2], [2, 2, 3], [3, 8, 5], [4, 6, 4], [5, 10, 6]])
    assert np.allclose(covariance_matrix(X), np.cov(X.T, bias=True))


# Feature correlation_matrix agrees with numpy.corrcoef.
def test_correlation_matrix_against_numpy():
    X = np.array([[1, 4, 2], [2, 2, 3], [3, 8, 5], [4, 6, 4], [5, 10, 6]])
    assert np.allclose(correlation_matrix(X), np.corrcoef(X.T))


# Covariance matrix is symmetric across its diagonal.
def test_covariance_matrix_symmetric():
    X = np.random.default_rng(42).normal(size=(100, 4))
    result = covariance_matrix(X)
    assert np.allclose(result, result.T)


# Correlation matrix has unit entries along the main diagonal.
def test_correlation_matrix_diagonal():
    X = np.random.default_rng(42).normal(size=(100, 4))
    assert np.allclose(np.diag(correlation_matrix(X)), 1.0)


# Empty inputs trigger a ValueError in moment helpers.
def test_empty_data_raises_error():
    with pytest.raises(ValueError):
        sample_mean([])


# Zero-variance features raise ValueError when computing correlation_matrix.
def test_constant_feature_correlation_raises_error():
    X = np.array([[1, 2], [1, 3], [1, 4]])
    with pytest.raises(ValueError):
        correlation_matrix(X)


# Standardized sums of uniform draws approach N(0, 1) with near-zero kurtosis as N grows.
def test_clt_uniform_becomes_gaussian():
    unif = lambda rng, size: rng.uniform(0, 1, size)
    mu, sigma = 0.5, (1 / 12) ** 0.5
    z1 = standardized_sums(unif, mu, sigma, N=1)
    z50 = standardized_sums(unif, mu, sigma, N=50)
    assert abs(excess_kurtosis(z1)) > 1.0
    assert abs(excess_kurtosis(z50)) < 0.1
    assert abs(z50.mean()) < 0.03 and abs(z50.std() - 1) < 0.03


# --- Estimation: MLE & MAP ---
# bernoulli_mle returns the fraction of 1s on the midsem toss dataset.
def test_bernoulli_mle_midsem():
    assert bernoulli_mle([1] * 11 + [0] * 27) == pytest.approx(11 / 38)


# gaussian_mle returns exact sample mean and 1/N population variance.
def test_gaussian_mle():
    mu, var = gaussian_mle([4, 7, 5, 8, 6])
    assert (mu, var) == (6.0, 2.0)
    mu, var = gaussian_mle([3, 6, 9, 7, 8])
    assert mu == pytest.approx(6.6) and var == pytest.approx(4.24)


# Golden-section numeric MLE agrees with closed-form Bernoulli and Gaussian MLEs.
def test_closed_form_matches_numeric():
    data = np.array([1, 0, 1, 1, 0, 1, 1, 1])
    num = mle_numeric(lambda t: bernoulli_log_likelihood(t, data), 1e-6, 1 - 1e-6)
    assert num == pytest.approx(bernoulli_mle(data), abs=1e-6)
    g = np.array([4., 7, 5, 8, 6])
    num_mu = mle_numeric(lambda m: gaussian_log_likelihood(m, 2.0, g), -50, 50)
    assert num_mu == pytest.approx(6.0, abs=1e-6)


# exponential_mle returns the reciprocal of the sample mean.
def test_exponential_mle():
    assert exponential_mle([2, 4, 6]) == pytest.approx(0.25)


# Beta-Bernoulli MAP posterior mode matches worked prior hyperparameters.
def test_beta_map_values():
    assert beta_bernoulli_map(3, 3, 2, 2) == pytest.approx(0.8)
    assert beta_bernoulli_map(3, 3, 5, 5) == pytest.approx(7 / 11)
    assert beta_bernoulli_map(7, 10, 3, 3) == pytest.approx(9 / 14)


# Beta-Bernoulli MAP equals the data-weighted average of MLE and prior mode.
def test_map_is_weighted_average():
    S, N, a, b = 7, 10, 3, 3
    w = data_weight_beta(N, a, b)
    assert beta_bernoulli_map(S, N, a, b) == pytest.approx(w * S / N + (1 - w) * prior_mode(a, b))


# Large sample sizes overwhelm the Beta prior so MAP converges to MLE.
def test_map_converges_to_mle():
    assert abs(beta_bernoulli_map(10**6, 10**6, 5, 5) - 1) < 1e-4


# A Beta(2, 2) prior yields Laplace add-one smoothing (0 + 1) / (4 + 2).
def test_laplace_is_map_beta22():
    assert beta_bernoulli_map(0, 4, 2, 2) == pytest.approx(1 / 6)


# Gaussian conjugate MAP blends sample mean and prior mean by precision weights.
def test_gaussian_map():
    th, w = gaussian_mean_map([60] * 4, sigma2=16, h0=50, sigma0_2=4)
    assert (th, w) == (pytest.approx(55.0), pytest.approx(0.5))


# Ridge regression matches closed-form solutions and reduces to OLS when lam=0.
def test_ridge_1d_and_matrix():
    x, y = np.array([1, 2, 3.]), np.array([3, 5, 8.])
    th = ridge_fit(x, y, 14, fit_intercept=False)
    assert th[0] == pytest.approx(37 / 28)
    X = np.array([[1, 1], [1, 2.]])
    assert np.allclose(ridge_fit(X, [3, 5], 0, fit_intercept=False), [1, 2])
    x = np.array([1, 2, 3, 4, 5.])
    y = np.array([4, 4, 6, 10, 11.])
    assert np.allclose(ridge_fit(x, y, 0), [1, 2])


# Increasing the ridge penalty shrinks slope magnitude toward zero.
def test_ridge_shrinks():
    x, y = np.array([1, 2, 3.]), np.array([3, 5, 8.])
    assert abs(ridge_fit(x, y, 100)[1]) < abs(ridge_fit(x, y, 0)[1])


# SciPy L-BFGS-B optimization in mle_generic matches closed-form Bernoulli MLE.
def test_bernoulli_scipy_mle():
    data = np.array([1] * 11 + [0] * 27)
    result = mle_generic(_bernoulli_param_log_likelihood, data, 0.5, method="scipy",
                         bounds=[(1e-9, 1 - 1e-9)])
    assert result == pytest.approx(Bernoulli.fit_mle(data).p, abs=1e-5)


# Bounded gradient ascent in mle_generic converges to the Bernoulli MLE.
def test_bernoulli_gradient_ascent_mle():
    data = np.array([1] * 11 + [0] * 27)
    result = mle_generic(_bernoulli_param_log_likelihood, data, 0.5,
                         method="gradient_ascent", bounds=[(1e-9, 1 - 1e-9)])
    assert result == pytest.approx(11 / 38, abs=1e-4)


# Multi-parameter SciPy optimization recovers Gaussian mean and variance MLEs.
def test_gaussian_scipy_mle():
    data = np.random.default_rng(42).normal(10, 3, 1000)
    result = mle_generic(_gaussian_param_log_likelihood, data, [8, 5], method="scipy",
                         bounds=[(None, None), (1e-9, None)])
    expected = Gaussian.fit_mle(data)
    assert result[0] == pytest.approx(expected.mu, abs=1e-4)
    assert result[1] == pytest.approx(expected.sigma2, abs=1e-4)


# Unknown optimization method names raise ValueError in mle_generic.
def test_invalid_method():
    with pytest.raises(ValueError):
        mle_generic(_bernoulli_param_log_likelihood, np.array([0, 1]), 0.5, method="unknown")


# --- Information Theory ---
# Entropy, cross-entropy, and KL divergence satisfy non-negativity and Gibbs' inequality.
def test_entropy_kl():
    assert entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert entropy([0.7, 0.3]) == pytest.approx(0.8813, abs=1e-4)
    assert cross_entropy([.5, .5], [.9, .1]) == pytest.approx(1.737, abs=1e-3)
    assert kl_divergence([.5, .5], [.9, .1]) == pytest.approx(0.737, abs=1e-3)
    assert kl_divergence([.3, .7], [.3, .7]) == pytest.approx(0, abs=1e-9)
    assert kl_divergence([.2, .8], [.6, .4]) >= 0


# --- Linear Algebra & Projections ---
# L2 norm computes Euclidean vector length on a 3-4-5 triangle.
def test_norm():
    assert norm([3, 4]) == pytest.approx(5.0)


# Inner product computes the dot product between two vectors.
def test_inner_product():
    assert inner_product([1, 2], [3, 4]) == pytest.approx(11.0)


# Cosine similarity returns 0 for orthogonal vectors and 1 for identical directions.
def test_cosine_similarity():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)


# Euclidean distance measures L2 separation between two points.
def test_euclidean_distance():
    assert euclidean_distance([1, 2], [4, 6]) == pytest.approx(5.0)


# Orthogonal check recognizes perpendicular unit vectors.
def test_orthogonal_vectors():
    assert is_orthogonal([1, 0], [0, 1])


# Orthonormal check requires both orthogonality and unit length.
def test_orthonormal_vectors():
    assert is_orthonormal([1, 0], [0, 1])


# Matrix-rank check accepts full-rank standard basis vectors.
def test_linearly_independent_vectors():
    assert is_linearly_independent([[1, 0], [0, 1]])


# Matrix-rank check rejects collinear vectors.
def test_linearly_dependent_vectors():
    assert not is_linearly_independent([[1, 2], [2, 4]])


# Orthogonal projection onto [1, 1] maps [4, 2] to [3, 3].
def test_projection():
    assert np.allclose(project([4, 2], [1, 1]), [3, 3])


# Residual component after projection is perpendicular to the target direction.
def test_orthogonal_component():
    result = orthogonal_component([4, 2], [1, 1])
    assert np.dot(result, [1, 1]) == pytest.approx(0.0)


# Projection and orthogonal residual sum back to the original vector.
def test_projection_components_sum_to_original():
    v = np.array([4, 2])
    u = np.array([1, 1])
    result = project(v, u) + orthogonal_component(v, u)
    assert np.allclose(result, v)


# Gram-Schmidt produces mutually orthogonal vectors from an independent set.
def test_gram_schmidt():
    vectors = [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    basis = gram_schmidt(vectors)
    assert verify_orthogonal_basis(basis)


# Gram-Schmidt preserves the column space rank of the input vectors.
def test_gram_schmidt_preserves_span():
    vectors = [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    basis = gram_schmidt(vectors)
    original_rank = np.linalg.matrix_rank(np.array(vectors).T)
    result_rank = np.linalg.matrix_rank(np.column_stack(basis))
    assert original_rank == result_rank


# Projecting onto the zero vector raises ValueError.
def test_zero_projection_vector():
    with pytest.raises(ValueError):
        project([1, 2], [0, 0])


# Linearly dependent input vectors cause Gram-Schmidt to raise ValueError.
def test_dependent_vectors_raise_error():
    with pytest.raises(ValueError):
        gram_schmidt([[1, 2], [2, 4]])


# --- Linear Regression ---
# Normal equations solve exact slope and intercept on collinear data.
def test_normal_equation(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_normal_equations(X, y)
    assert model.weights_[0] == pytest.approx(2.0)
    assert model.bias_ == pytest.approx(1.0)


# Gram-Schmidt projection solver matches the exact linear fit.
def test_projection_regression(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_projection(X, y)
    assert model.weights_[0] == pytest.approx(2.0)
    assert model.bias_ == pytest.approx(1.0)


# Gradient descent converges close to the exact slope and intercept.
def test_gradient_descent(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_gradient_descent(X, y, lr=0.01, epochs=5000)
    assert model.weights_[0] == pytest.approx(2.0, abs=0.02)
    assert model.bias_ == pytest.approx(1.0, abs=0.05)


# Predictions reproduce noiseless target values after normal-equation fitting.
def test_prediction(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_normal_equations(X, y)
    assert np.allclose(model.predict(X), y)


# Mean squared error vanishes on an exact noiseless linear fit.
def test_mse(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_normal_equations(X, y)
    assert model.mse(X, y) < 1e-10


# Residuals are zero across all samples on an exact noiseless fit.
def test_residuals(regression_data):
    X, y = regression_data
    model = LinearRegression()
    model.fit_normal_equations(X, y)
    assert np.allclose(model.residuals(X, y), 0, atol=1e-10)


# --- Preprocessing ---
# StandardScaler, MinMaxScaler, and L2Normalizer produce expected scaled outputs.
def test_scalers():
    x = np.array([[10], [20], [30], [40], [50.]])
    z = StandardScaler().fit_transform(x)
    assert z[0, 0] == pytest.approx(-1.4142, abs=1e-3) and abs(z.mean()) < 1e-12
    assert np.allclose(MinMaxScaler().fit_transform(x).ravel(), [0, .25, .5, .75, 1])
    assert np.allclose(L2Normalizer().fit_transform([[3, 4.]]), [[0.6, 0.8]])


# Fitting StandardScaler on train data reuses train statistics when transforming test data.
def test_scaler_uses_train_stats_only():
    tr, te = np.array([[0.], [10.]]), np.array([[20.]])
    sc = StandardScaler().fit(tr)
    assert sc.transform(te)[0, 0] == pytest.approx((20 - 5) / 5)


# SimpleImputer supports mean, median, most_frequent, and constant strategies with None/NaN.
def test_imputer():
    col = [20, 22, 21, None, 90]
    assert SimpleImputer("mean").fit(col).fill_[0] == pytest.approx(38.25)
    assert SimpleImputer("median").fit(col).fill_[0] == pytest.approx(21.5)
    assert SimpleImputer("most_frequent").fit(["a", "b", "a", None]).fill_[0] == "a"
    out = SimpleImputer("constant", 0).fit_transform([1.0, float("nan"), 3.0])
    assert list(out) == [1.0, 0, 3.0]


# BagOfWords sorts the vocabulary alphabetically and counts token occurrences.
def test_bow():
    bow = BagOfWords().fit(["win money now", "win free money", "free money"])
    assert bow.vocab_ == ["free", "money", "now", "win"]
    assert list(bow.transform(["win free money"])[0]) == [1, 1, 0, 1]


# --- Classifiers: Logistic, Softmax, kNN, SVM, Naive Bayes ---
# Sigmoid handles extreme logits without overflow, and softmax outputs sum to 1.
def test_sigmoid_softmax():
    assert sigmoid(0.0) == 0.5
    assert np.allclose(sigmoid(np.array([-1000., 1000.])), [0, 1])
    p = softmax(np.array([2., 1., 0.]))
    assert np.allclose(p, [0.665, 0.245, 0.090], atol=1e-3) and p.sum() == pytest.approx(1)


# A single logistic-regression gradient step matches the hand-derived update and initial loss.
def test_one_gd_step_matches_hand_calc():
    X, y = np.array([[1.], [2.]]), np.array([1., 0.])
    m = LogisticRegression(lr=0.1, epochs=1).fit(X, y)
    assert m.w_[0] == pytest.approx(-0.025) and m.b_ == pytest.approx(0)
    assert m.loss_history_[0] == pytest.approx(np.log(2))


# LogisticRegression reduces cross-entropy loss and separates Gaussian clusters accurately.
def test_logistic_learns_and_loss_decreases():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (60, 2)), rng.normal(2, 1, (60, 2))])
    y = np.array([0] * 60 + [1] * 60)
    m = LogisticRegression(lr=0.2, epochs=500).fit(X, y)
    assert m.loss_history_[-1] < m.loss_history_[0]
    assert accuracy(y, m.predict(X)) > 0.95


# SoftmaxRegression classifies three clusters accurately with normalized row probabilities.
def test_softmax_regression():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c, 0.7, (40, 2)) for c in ([0, 0], [4, 0], [0, 4])])
    y = np.repeat([0, 1, 2], 40)
    m = SoftmaxRegression(lr=0.3, epochs=800).fit(X, y)
    assert accuracy(y, m.predict(X)) > 0.95
    assert np.allclose(m.predict_proba(X).sum(1), 1)


# Varying k from 1 to 3 flips the predicted label and matches the nearest-neighbour distances.
def test_knn_end_sem_plot_question():
    A = [(1, 2), (2, 3), (4, 2), (3, 1)]
    B = [(5, 5), (6, 6), (5, 7), (7, 5)]
    X = A + B
    y = ["A"] * 4 + ["B"] * 4
    assert KNN(1).fit(X, y).predict_one((4, 4)) == "B"
    assert KNN(3).fit(X, y).predict_one((4, 4)) == "A"
    d = [round(n[1], 3) for n in KNN(3).fit(X, y).neighbours((4, 4))]
    assert d == [1.414, 2.0, 2.236]


# KNN returns the three closest neighbour distances on the soil dataset.
def test_knn_soil():
    X = [(2, 3), (3, 4), (5, 6), (6, 7)]
    y = ["S", "S", "U", "U"]
    nb = KNN(3).fit(X, y).neighbours((4, 5))
    assert [round(d, 3) for _, d, _ in nb] == [1.414, 1.414, 2.828]


# LinearSVM learns the worked separable margin with expected weights, bias, and margin width.
def test_svm_worked_example():
    X = np.array([(2, 2), (3, 3), (0, 0), (-1, 0.)])
    y = np.array([1, 1, -1, -1])
    m = LinearSVM(C=100, lr=0.05, epochs=40000).fit(X, y)
    assert np.all(m.predict(X) == y)
    assert np.allclose(m.w_, [0.5, 0.5], atol=0.08) and m.b_ == pytest.approx(-1, abs=0.15)
    assert m.margin_ == pytest.approx(2 / np.linalg.norm(m.w_))
    assert m.margin_ == pytest.approx(2.83, abs=0.35)


# Smaller C values allow more slack and produce a wider margin on overlapping clusters.
def test_svm_soft_margin_small_C_wider_margin():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(-1.2, 1, (40, 2)), rng.normal(1.2, 1, (40, 2))])
    y = np.array([-1] * 40 + [1] * 40)
    wide = LinearSVM(C=0.01, epochs=5000).fit(X, y).margin_
    narrow = LinearSVM(C=100, epochs=5000).fit(X, y).margin_
    assert wide > narrow


# MultinomialNaiveBayes populates the vocabulary and empirical class priors on fit.
def test_multinomial_fit():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="laplace").fit(X, y)
    assert "free" in model.vocab
    assert "meeting" in model.vocab
    assert model.class_priors["spam"] == 0.5
    assert model.class_priors["not_spam"] == 0.5


# Laplace smoothing applies alpha=1 add-one smoothing over the training vocabulary.
def test_laplace_smoothing():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="laplace").fit(X, y)
    assert np.exp(model._log_likelihood("free", "spam")) == pytest.approx(3 / 14)


# Lidstone smoothing scales word likelihoods using the configured alpha=0.5.
def test_lidstone_smoothing():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="lidstone", alpha=0.5).fit(X, y)
    assert np.exp(model._log_likelihood("free", "spam")) == pytest.approx(2.5 / 10)


# Out-of-vocabulary tokens do not alter MultinomialNaiveBayes log-probabilities.
def test_unseen_word_is_ignored():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="laplace").fit(X, y)
    assert model.predict_log_proba(["free"]) == model.predict_log_proba(["free", "unknownword"])


# Spam-associated tokens classify the document as spam.
def test_text_prediction():
    X, y = text_data()
    model = MultinomialNaiveBayes(smoothing="laplace").fit(X, y)
    assert model.predict(["free", "money"]) == "spam"


# Unsupported smoothing mode names raise ValueError.
def test_invalid_smoothing():
    with pytest.raises(ValueError):
        MultinomialNaiveBayes(smoothing="unknown")


# GaussianNaiveBayes predictions match scikit-learn's GaussianNB on separated clusters.
def test_gaussian_nb_matches_sklearn():
    X = np.array([
        [1.0, 2.0], [1.2, 1.8], [0.8, 2.2],
        [2.0, 3.0], [2.2, 2.8], [1.8, 3.2],
        [5.0, 6.0], [5.2, 5.8], [4.8, 6.2],
        [6.0, 7.0], [6.2, 6.8], [5.8, 7.2],
    ])
    y = np.array(["A", "A", "A", "B", "B", "B", "C", "C", "C", "D", "D", "D"])
    ours = GaussianNaiveBayes().fit(X, y)
    sklearn_model = GaussianNB().fit(X, y)
    our_predictions = np.array([ours.predict(row) for row in X])
    sklearn_predictions = sklearn_model.predict(X)
    assert np.array_equal(our_predictions, sklearn_predictions)


# GaussianNaiveBayes assigns a test point near cluster B to class B.
def test_gaussian_nb_prediction():
    X = np.array([[1.0, 2.0], [1.2, 1.8], [0.8, 2.2],
                  [2.0, 3.0], [2.2, 2.8], [1.8, 3.2]])
    y = np.array(["A", "A", "A", "B", "B", "B"])
    model = GaussianNaiveBayes().fit(X, y)
    assert model.predict(np.array([2.1, 3.1])) == "B"


# --- Decomposition (PCA) ---
# PCA reproduces the worked exam covariance, eigenvalues, components, and 1D projections.
def test_pca_exam_example():
    X = np.array([(2, 2), (4, 6), (6, 4), (8, 8.)])
    p = PCA().fit(X)
    assert np.allclose(p.cov_, [[5, 4], [4, 5]])
    assert np.allclose(p.eigenvalues_, [9, 1])
    assert np.allclose(p.explained_variance_ratio_, [0.9, 0.1])
    assert np.allclose(np.abs(p.components_[0]), [2 ** -0.5, 2 ** -0.5])
    z = PCA(1).fit_transform(X).ravel()
    assert np.allclose(z, [-4.243, 0, 0, 4.243], atol=1e-3)
    assert p.n_components_for(0.9) == 1 and p.n_components_for(0.95) == 2


# PCA eigenvalues and explained variance ratio match the 3-point class dataset.
def test_pca_class_dataset():
    p = PCA().fit(np.array([(1, 1), (3, 1), (3, 4.)]))
    assert np.allclose(p.eigenvalues_, [2.3123, 0.5766], atol=1e-3)
    assert p.explained_variance_ratio_[0] == pytest.approx(0.80, abs=1e-2)


# Mean squared reconstruction error from k=1 PCA equals the discarded second eigenvalue.
def test_pca_reconstruction_error_equals_dropped_eigenvalue():
    X = np.array([(1, 1), (3, 1), (3, 4.)])
    p = PCA(1).fit(X)
    Xr = p.inverse_transform(p.transform(X))
    assert ((X - Xr) ** 2).sum(1).mean() == pytest.approx(p.eigenvalues_[1])


# Eigen-decomposition of the symmetric 2x2 teacher matrix yields [1, 17].
def test_pca_teacher_matrix():
    vals, vecs = np.linalg.eigh(np.array([[9, 8], [8, 9.]]))
    assert np.allclose(vals, [1, 17])


# --- Metrics, Model Selection & Bias-Variance ---
# Confusion counts, classification metrics, and regression error metrics match exact formulas.
def test_metrics():
    yt = [1] * 60 + [0] * 40
    yp = [1] * 45 + [0] * 15 + [1] * 5 + [0] * 35
    assert confusion_counts(yt, yp) == (45, 5, 15, 35)
    assert accuracy(yt, yp) == pytest.approx(0.8)
    assert precision(yt, yp) == pytest.approx(0.9)
    assert recall(yt, yp) == pytest.approx(0.75)
    assert f1_score(yt, yp) == pytest.approx(0.8182, abs=1e-4)
    assert rmse([1, 2, 3], [1, 2, 5]) >= mae([1, 2, 3], [1, 2, 5])
    assert mse([4, 4, 6, 10, 11], [3, 5, 7, 9, 11]) == pytest.approx(0.8)


# k-fold splitting covers every index once across validation folds without train-val overlap.
def test_kfold_partitions_everything_once():
    seen = np.concatenate([v for _, v in kfold_indices(23, 5)])
    assert sorted(seen) == list(range(23))
    for tr, va in kfold_indices(23, 5):
        assert not set(tr) & set(va)


# Stratified k-fold preserves the 20% minority-class count in each validation fold.
def test_stratified_keeps_ratio():
    y = np.array([0] * 80 + [1] * 20)
    for tr, va in stratified_kfold_indices(y, 5):
        assert y[va].sum() == 4


# Time-series splits keep all training indices strictly earlier than validation indices.
def test_time_series_split_never_leaks_future():
    for tr, va in time_series_split(100, 4, gap=2):
        assert tr.max() < va.min()


# cross_val_score evaluates a fresh model per fold and returns high accuracy on separable clusters.
def test_cross_val_score_runs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (50, 2)), rng.normal(2, 1, (50, 2))])
    y = np.array([0] * 50 + [1] * 50)
    s = cross_val_score(lambda: LogisticRegression(0.2, 300), X, y, accuracy,
                        kfold_indices(100, 5))
    assert len(s) == 5 and np.mean(s) > 0.9


# Higher polynomial degree lowers bias but raises variance, while ridge regularization cuts variance.
def test_bias_variance_tradeoff():
    f = lambda x: np.sin(2 * np.pi * x)
    low = bias_variance(f, degree=1)
    mid = bias_variance(f, degree=4)
    high = bias_variance(f, degree=12, n_train=20)
    assert low["bias2"] > mid["bias2"]
    assert high["variance"] > mid["variance"]
    ridge = bias_variance(f, degree=12, lam=1e-3, n_train=20)
    assert ridge["variance"] < high["variance"]
    assert mid["total"] == pytest.approx(mid["bias2"] + mid["variance"] + 0.09)


# --- Cross-Checks Against scikit-learn ---
# PCA explained variance ratios and component directions match scikit-learn (eigenvalues differ by N/(N-1)).
def test_pca_vs_sklearn():
    X = np.random.default_rng(0).normal(size=(100, 5)) @ np.random.default_rng(1).normal(size=(5, 5))
    a, b = PCA().fit(X), SkPCA().fit(X)
    assert np.allclose(a.explained_variance_ratio_, b.explained_variance_ratio_)
    assert np.allclose(np.abs(a.components_), np.abs(b.components_), atol=1e-6)


# ridge_fit intercept and coefficients agree with scikit-learn's Ridge estimator.
def test_ridge_vs_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = X @ [1, -2, 0.5] + 3 + rng.normal(0, .1, 50)
    mine = ridge_fit(X, y, 2.0)
    sk_r = Ridge(alpha=2.0).fit(X, y)
    assert np.allclose(mine[0], sk_r.intercept_) and np.allclose(mine[1:], sk_r.coef_)


# StandardScaler and MinMaxScaler match scikit-learn's preprocessing transformers.
def test_scalers_vs_sklearn():
    X = np.random.default_rng(0).normal(5, 3, (40, 3))
    assert np.allclose(StandardScaler().fit_transform(X), SkSS().fit_transform(X))
    assert np.allclose(MinMaxScaler().fit_transform(X), SkMM().fit_transform(X))


# Unregularized LogisticRegression converges close to scikit-learn's L-BFGS solution.
def test_logistic_close_to_sklearn_unregularised():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(-1, 1, (80, 2)), rng.normal(1, 1, (80, 2))])
    y = np.array([0] * 80 + [1] * 80)
    mine = LogisticRegression(lr=0.5, epochs=20000).fit(X, y)
    ref = SkLR(penalty=None, tol=1e-10, max_iter=10000).fit(X, y)
    assert np.allclose(mine.w_, ref.coef_[0], atol=2e-2)
    assert abs(mine.b_ - ref.intercept_[0]) < 2e-2
