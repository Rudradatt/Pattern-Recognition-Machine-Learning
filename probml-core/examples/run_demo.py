"""Reproduces the numbers solved by hand in class / the study PDF.
Run from the project root:  python examples/run_demo.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from probml.estimation.mle import bernoulli_mle, gaussian_mle
from probml.estimation.map import beta_bernoulli_map, data_weight_beta, ridge_fit
from probml.info.entropy import entropy, kl_divergence
from probml.decomposition.pca import PCA
from probml.classifiers.logistic import LogisticRegression, softmax
from probml.classifiers.knn import KNN
from probml.model_selection.bias_variance import bias_variance
from probml.metrics import confusion_counts, accuracy, precision, recall, f1_score

print("== MLE ==")
print("11 heads / 38 tosses ->", round(bernoulli_mle([1] * 11 + [0] * 27), 3))
print("Gaussian MLE of [3,6,9,7,8] ->", gaussian_mle([3, 6, 9, 7, 8]))

print("\n== MAP: HHH, how the prior changes the answer ==")
for a, b in [(1, 1), (2, 2), (5, 5)]:
    print(f"Beta({a},{b}): theta_MAP =", round(beta_bernoulli_map(3, 3, a, b), 3))
print("All heads, Beta(5,5): data weight and MAP as N grows")
for N in (10, 100, 1000):
    print(f"  N={N:4d}  w={data_weight_beta(N, 5, 5):.3f}  MAP={beta_bernoulli_map(N, N, 5, 5):.3f}")

print("\n== Ridge shrinkage (data (1,3),(2,5),(3,8), no intercept) ==")
for lam in (0, 2, 14, 100):
    print(f"  lambda={lam:3d} -> theta =", round(ridge_fit([1, 2, 3], [3, 5, 8], lam, False)[0], 3))

print("\n== Information theory ==")
print("H(0.7,0.3) =", round(entropy([.7, .3]), 3), "bits")
print("KL(P||Q) =", round(kl_divergence([.5, .5], [.9, .1]), 3), "bits")

print("\n== PCA on (2,2),(4,6),(6,4),(8,8) ==")
p = PCA().fit(np.array([(2, 2), (4, 6), (6, 4), (8, 8.)]))
print("eigenvalues:", p.eigenvalues_, " explained:", p.explained_variance_ratio_)

print("\n== One logistic-regression GD step ==")
m = LogisticRegression(lr=0.1, epochs=1).fit([[1.], [2.]], [1, 0])
print("w =", m.w_, " b =", m.b_)
print("softmax([2,1,0]) =", softmax(np.array([2., 1., 0.])).round(3))

print("\n== kNN: how k changes the answer for (4,4) ==")
X = [(1, 2), (2, 3), (4, 2), (3, 1), (5, 5), (6, 6), (5, 7), (7, 5)]
y = list("AAAABBBB")
for k in (1, 3):
    print(f"  k={k}:", KNN(k).fit(X, y).predict_one((4, 4)))

print("\n== Classification metrics ==")
yt = [1] * 60 + [0] * 40
yp = [1] * 45 + [0] * 15 + [1] * 5 + [0] * 35
print(confusion_counts(yt, yp), accuracy(yt, yp), precision(yt, yp),
      recall(yt, yp), round(f1_score(yt, yp), 3))

print("\n== Bias-variance by simulation (true f = sin 2*pi*x) ==")
f = lambda x: np.sin(2 * np.pi * x)
for deg, lam in [(1, 0), (4, 0), (12, 0), (12, 1e-3)]:
    r = bias_variance(f, deg, lam, n_train=20)
    print(f"  degree={deg:2d} lambda={lam:<6} bias2={r['bias2']:.3f} var={r['variance']:.3f} total={r['total']:.3f}")
