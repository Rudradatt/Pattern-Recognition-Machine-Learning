import numpy as np
import pytest
from probml.estimation.mle import *
from probml.estimation.map import *
from probml.info.entropy import *
from probml.preprocessing.transforms import *
from probml.classifiers.logistic import *
from probml.classifiers.knn import KNN
from probml.classifiers.svm import LinearSVM
from probml.decomposition.pca import PCA
from probml.metrics import *
from probml.model_selection.cv import *
from probml.model_selection.bias_variance import bias_variance
from probml.stats.clt import standardized_sums, excess_kurtosis


# ---------- MLE ----------
def test_bernoulli_mle_midsem():
    assert bernoulli_mle([1] * 11 + [0] * 27) == pytest.approx(11 / 38)


def test_gaussian_mle():
    mu, var = gaussian_mle([4, 7, 5, 8, 6])
    assert (mu, var) == (6.0, 2.0)
    mu, var = gaussian_mle([3, 6, 9, 7, 8])
    assert mu == pytest.approx(6.6) and var == pytest.approx(4.24)


def test_closed_form_matches_numeric():
    data = np.array([1, 0, 1, 1, 0, 1, 1, 1])
    num = mle_numeric(lambda t: bernoulli_log_likelihood(t, data), 1e-6, 1 - 1e-6)
    assert num == pytest.approx(bernoulli_mle(data), abs=1e-6)
    g = np.array([4., 7, 5, 8, 6])
    num_mu = mle_numeric(lambda m: gaussian_log_likelihood(m, 2.0, g), -50, 50)
    assert num_mu == pytest.approx(6.0, abs=1e-6)


def test_exponential_mle():
    assert exponential_mle([2, 4, 6]) == pytest.approx(0.25)


# ---------- MAP ----------
def test_beta_map_values():
    assert beta_bernoulli_map(3, 3, 2, 2) == pytest.approx(0.8)
    assert beta_bernoulli_map(3, 3, 5, 5) == pytest.approx(7 / 11)
    assert beta_bernoulli_map(7, 10, 3, 3) == pytest.approx(9 / 14)


def test_map_is_weighted_average():
    S, N, a, b = 7, 10, 3, 3
    w = data_weight_beta(N, a, b)
    assert beta_bernoulli_map(S, N, a, b) == pytest.approx(w * S / N + (1 - w) * prior_mode(a, b))


def test_map_converges_to_mle():
    assert abs(beta_bernoulli_map(10**6, 10**6, 5, 5) - 1) < 1e-4


def test_laplace_is_map_beta22():
    assert beta_bernoulli_map(0, 4, 2, 2) == pytest.approx(1 / 6)  # (0+1)/(4+2)


def test_gaussian_map():
    th, w = gaussian_mean_map([60] * 4, sigma2=16, h0=50, sigma0_2=4)
    assert (th, w) == (pytest.approx(55.0), pytest.approx(0.5))


def test_ridge_1d_and_matrix():
    x, y = np.array([1, 2, 3.]), np.array([3, 5, 8.])
    th = ridge_fit(x, y, 14, fit_intercept=False)
    assert th[0] == pytest.approx(37 / 28)
    X = np.array([[1, 1], [1, 2.]])
    assert np.allclose(ridge_fit(X, [3, 5], 0, fit_intercept=False), [1, 2])
    # lam -> 0 gives ordinary least squares with intercept
    x = np.array([1, 2, 3, 4, 5.])
    y = np.array([4, 4, 6, 10, 11.])
    assert np.allclose(ridge_fit(x, y, 0), [1, 2])


def test_ridge_shrinks():
    x, y = np.array([1, 2, 3.]), np.array([3, 5, 8.])
    assert abs(ridge_fit(x, y, 100)[1]) < abs(ridge_fit(x, y, 0)[1])


# ---------- Information theory ----------
def test_entropy_kl():
    assert entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert entropy([0.7, 0.3]) == pytest.approx(0.8813, abs=1e-4)
    assert cross_entropy([.5, .5], [.9, .1]) == pytest.approx(1.737, abs=1e-3)
    assert kl_divergence([.5, .5], [.9, .1]) == pytest.approx(0.737, abs=1e-3)
    assert kl_divergence([.3, .7], [.3, .7]) == pytest.approx(0, abs=1e-9)
    assert kl_divergence([.2, .8], [.6, .4]) >= 0


# ---------- Preprocessing ----------
def test_scalers():
    x = np.array([[10], [20], [30], [40], [50.]])
    z = StandardScaler().fit_transform(x)
    assert z[0, 0] == pytest.approx(-1.4142, abs=1e-3) and abs(z.mean()) < 1e-12
    assert np.allclose(MinMaxScaler().fit_transform(x).ravel(), [0, .25, .5, .75, 1])
    assert np.allclose(L2Normalizer().fit_transform([[3, 4.]]), [[0.6, 0.8]])


def test_scaler_uses_train_stats_only():
    tr, te = np.array([[0.], [10.]]), np.array([[20.]])
    sc = StandardScaler().fit(tr)
    assert sc.transform(te)[0, 0] == pytest.approx((20 - 5) / 5)


def test_imputer():
    col = [20, 22, 21, None, 90]
    assert SimpleImputer("mean").fit(col).fill_[0] == pytest.approx(38.25)
    assert SimpleImputer("median").fit(col).fill_[0] == pytest.approx(21.5)
    assert SimpleImputer("most_frequent").fit(["a", "b", "a", None]).fill_[0] == "a"
    out = SimpleImputer("constant", 0).fit_transform([1.0, float("nan"), 3.0])
    assert list(out) == [1.0, 0, 3.0]


def test_bow():
    bow = BagOfWords().fit(["win money now", "win free money", "free money"])
    assert bow.vocab_ == ["free", "money", "now", "win"]
    assert list(bow.transform(["win free money"])[0]) == [1, 1, 0, 1]


# ---------- Logistic / softmax ----------
def test_sigmoid_softmax():
    assert sigmoid(0.0) == 0.5
    assert np.allclose(sigmoid(np.array([-1000., 1000.])), [0, 1])
    p = softmax(np.array([2., 1., 0.]))
    assert np.allclose(p, [0.665, 0.245, 0.090], atol=1e-3) and p.sum() == pytest.approx(1)


def test_one_gd_step_matches_hand_calc():
    X, y = np.array([[1.], [2.]]), np.array([1., 0.])
    m = LogisticRegression(lr=0.1, epochs=1).fit(X, y)
    assert m.w_[0] == pytest.approx(-0.025) and m.b_ == pytest.approx(0)
    assert m.loss_history_[0] == pytest.approx(np.log(2))


def test_logistic_learns_and_loss_decreases():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (60, 2)), rng.normal(2, 1, (60, 2))])
    y = np.array([0] * 60 + [1] * 60)
    m = LogisticRegression(lr=0.2, epochs=500).fit(X, y)
    assert m.loss_history_[-1] < m.loss_history_[0]
    assert accuracy(y, m.predict(X)) > 0.95


def test_softmax_regression():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c, 0.7, (40, 2)) for c in ([0, 0], [4, 0], [0, 4])])
    y = np.repeat([0, 1, 2], 40)
    m = SoftmaxRegression(lr=0.3, epochs=800).fit(X, y)
    assert accuracy(y, m.predict(X)) > 0.95
    assert np.allclose(m.predict_proba(X).sum(1), 1)


# ---------- kNN ----------
def test_knn_end_sem_plot_question():
    A = [(1, 2), (2, 3), (4, 2), (3, 1)]
    B = [(5, 5), (6, 6), (5, 7), (7, 5)]
    X = A + B
    y = ["A"] * 4 + ["B"] * 4
    assert KNN(1).fit(X, y).predict_one((4, 4)) == "B"
    assert KNN(3).fit(X, y).predict_one((4, 4)) == "A"
    d = [round(n[1], 3) for n in KNN(3).fit(X, y).neighbours((4, 4))]
    assert d == [1.414, 2.0, 2.236]


def test_knn_soil():
    X = [(2, 3), (3, 4), (5, 6), (6, 7)]
    y = ["S", "S", "U", "U"]
    nb = KNN(3).fit(X, y).neighbours((4, 5))
    assert [round(d, 3) for _, d, _ in nb] == [1.414, 1.414, 2.828]


# ---------- Metrics ----------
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


# ---------- PCA ----------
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


def test_pca_class_dataset():
    p = PCA().fit(np.array([(1, 1), (3, 1), (3, 4.)]))
    assert np.allclose(p.eigenvalues_, [2.3123, 0.5766], atol=1e-3)
    assert p.explained_variance_ratio_[0] == pytest.approx(0.80, abs=1e-2)


def test_pca_reconstruction_error_equals_dropped_eigenvalue():
    X = np.array([(1, 1), (3, 1), (3, 4.)])
    p = PCA(1).fit(X)
    Xr = p.inverse_transform(p.transform(X))
    assert ((X - Xr) ** 2).sum(1).mean() == pytest.approx(p.eigenvalues_[1])


def test_pca_teacher_matrix():
    vals, vecs = np.linalg.eigh(np.array([[9, 8], [8, 9.]]))
    assert np.allclose(vals, [1, 17])


# ---------- SVM ----------
def test_svm_worked_example():
    X = np.array([(2, 2), (3, 3), (0, 0), (-1, 0.)])
    y = np.array([1, 1, -1, -1])
    m = LinearSVM(C=100, lr=0.05, epochs=40000).fit(X, y)
    assert np.all(m.predict(X) == y)
    assert np.allclose(m.w_, [0.5, 0.5], atol=0.08) and m.b_ == pytest.approx(-1, abs=0.15)
    assert m.margin_ == pytest.approx(2 / np.linalg.norm(m.w_))
    assert m.margin_ == pytest.approx(2.83, abs=0.35)


def test_svm_soft_margin_small_C_wider_margin():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(-1.2, 1, (40, 2)), rng.normal(1.2, 1, (40, 2))])
    y = np.array([-1] * 40 + [1] * 40)
    wide = LinearSVM(C=0.01, epochs=5000).fit(X, y).margin_
    narrow = LinearSVM(C=100, epochs=5000).fit(X, y).margin_
    assert wide > narrow


# ---------- Model selection ----------
def test_kfold_partitions_everything_once():
    seen = np.concatenate([v for _, v in kfold_indices(23, 5)])
    assert sorted(seen) == list(range(23))
    for tr, va in kfold_indices(23, 5):
        assert not set(tr) & set(va)


def test_stratified_keeps_ratio():
    y = np.array([0] * 80 + [1] * 20)
    for tr, va in stratified_kfold_indices(y, 5):
        assert y[va].sum() == 4


def test_time_series_split_never_leaks_future():
    for tr, va in time_series_split(100, 4, gap=2):
        assert tr.max() < va.min()


def test_cross_val_score_runs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (50, 2)), rng.normal(2, 1, (50, 2))])
    y = np.array([0] * 50 + [1] * 50)
    s = cross_val_score(lambda: LogisticRegression(0.2, 300), X, y, accuracy,
                        kfold_indices(100, 5))
    assert len(s) == 5 and np.mean(s) > 0.9


def test_bias_variance_tradeoff():
    f = lambda x: np.sin(2 * np.pi * x)
    low = bias_variance(f, degree=1)
    mid = bias_variance(f, degree=4)
    high = bias_variance(f, degree=12, n_train=20)
    assert low["bias2"] > mid["bias2"]          # simple model: high bias
    assert high["variance"] > mid["variance"]   # complex model: high variance
    ridge = bias_variance(f, degree=12, lam=1e-3, n_train=20)
    assert ridge["variance"] < high["variance"]  # regularisation cuts variance
    assert mid["total"] == pytest.approx(mid["bias2"] + mid["variance"] + 0.09)


# ---------- CLT ----------
def test_clt_uniform_becomes_gaussian():
    unif = lambda rng, size: rng.uniform(0, 1, size)
    mu, sigma = 0.5, (1 / 12) ** 0.5
    z1 = standardized_sums(unif, mu, sigma, N=1)
    z50 = standardized_sums(unif, mu, sigma, N=50)
    assert abs(excess_kurtosis(z1)) > 1.0       # uniform is far from Gaussian
    assert abs(excess_kurtosis(z50)) < 0.1      # sums of 50 are close
    assert abs(z50.mean()) < 0.03 and abs(z50.std() - 1) < 0.03
