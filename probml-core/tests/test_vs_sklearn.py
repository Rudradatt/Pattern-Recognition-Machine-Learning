"""Independent cross-check of the from-scratch code against scikit-learn."""
import numpy as np
import pytest
sk = pytest.importorskip("sklearn")
from sklearn.decomposition import PCA as SkPCA
from sklearn.linear_model import Ridge, LogisticRegression as SkLR
from sklearn.preprocessing import StandardScaler as SkSS, MinMaxScaler as SkMM
from probml.decomposition.pca import PCA
from probml.estimation.map import ridge_fit
from probml.preprocessing.transforms import StandardScaler, MinMaxScaler
from probml.classifiers.logistic import LogisticRegression


def test_pca_vs_sklearn():
    X = np.random.default_rng(0).normal(size=(100, 5)) @ np.random.default_rng(1).normal(size=(5, 5))
    a, b = PCA().fit(X), SkPCA().fit(X)
    # sklearn uses N-1, so eigenvalues differ by N/(N-1); ratios must agree
    assert np.allclose(a.explained_variance_ratio_, b.explained_variance_ratio_)
    assert np.allclose(np.abs(a.components_), np.abs(b.components_), atol=1e-6)


def test_ridge_vs_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = X @ [1, -2, 0.5] + 3 + rng.normal(0, .1, 50)
    mine = ridge_fit(X, y, 2.0)
    sk_r = Ridge(alpha=2.0).fit(X, y)
    assert np.allclose(mine[0], sk_r.intercept_) and np.allclose(mine[1:], sk_r.coef_)


def test_scalers_vs_sklearn():
    X = np.random.default_rng(0).normal(5, 3, (40, 3))
    assert np.allclose(StandardScaler().fit_transform(X), SkSS().fit_transform(X))
    assert np.allclose(MinMaxScaler().fit_transform(X), SkMM().fit_transform(X))


def test_logistic_close_to_sklearn_unregularised():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(-1, 1, (80, 2)), rng.normal(1, 1, (80, 2))])
    y = np.array([0] * 80 + [1] * 80)
    mine = LogisticRegression(lr=0.5, epochs=20000).fit(X, y)
    ref = SkLR(penalty=None, tol=1e-10, max_iter=10000).fit(X, y)
    assert np.allclose(mine.w_, ref.coef_[0], atol=2e-2)
    assert abs(mine.b_ - ref.intercept_[0]) < 2e-2
