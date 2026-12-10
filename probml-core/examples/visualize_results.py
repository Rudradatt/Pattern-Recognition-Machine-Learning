"""Generate high-resolution visualizations showcasing from-scratch ML models vs scikit-learn.

Run from the repository root:
    python probml-core/examples/visualize_results.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "probml-core"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA as SkPCA
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.linear_model import Ridge as SkRidge
from sklearn.naive_bayes import GaussianNB as SkGaussianNB

from probml.classifiers.logistic import LogisticRegression
from probml.classifiers.naive_bayes import GaussianNaiveBayes
from probml.decomposition.pca import PCA
from probml.estimation.map import ridge_fit
from probml.linalg.regression import LinearRegression
from probml.metrics import accuracy, mse, r2_score

ASSETS_DIR = ROOT / "assets"

PALETTE = {
    "ours": "#2563EB",
    "sklearn": "#F97316",
    "accent": "#10B981",
    "neutral": "#475569",
    "classes": ["#2563EB", "#F97316", "#10B981"],
}


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
    })


def save_fig(fig, filename):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_sklearn_parity(rng):
    # 1. Linear regression R^2
    X_lin = rng.uniform(0, 10, size=(80, 3))
    y_lin = 2.5 * X_lin[:, 0] - 1.4 * X_lin[:, 1] + 0.8 * X_lin[:, 2] + 4.0 + rng.normal(0, 0.9, 80)
    lin_ours = LinearRegression().fit_normal_equations(X_lin, y_lin)
    lin_sk = SkLinearRegression().fit(X_lin, y_lin)
    r2_lin_ours = r2_score(y_lin, lin_ours.predict(X_lin))
    r2_lin_sk = r2_score(y_lin, lin_sk.predict(X_lin))

    # 2. Ridge regression R^2
    theta_ridge = ridge_fit(X_lin, y_lin, lam=5.0)
    y_ridge_ours = theta_ridge[0] + X_lin @ theta_ridge[1:]
    ridge_sk = SkRidge(alpha=5.0).fit(X_lin, y_lin)
    r2_ridge_ours = r2_score(y_lin, y_ridge_ours)
    r2_ridge_sk = r2_score(y_lin, ridge_sk.predict(X_lin))

    # 3. Binary Logistic Regression accuracy
    X_log = np.vstack([rng.normal([-1.3, -1.0], 1.1, (100, 2)), rng.normal([1.3, 1.0], 1.1, (100, 2))])
    y_log = np.array([0] * 100 + [1] * 100)
    log_ours = LogisticRegression(lr=0.3, epochs=5000).fit(X_log, y_log)
    log_sk = SkLogisticRegression(penalty=None, max_iter=5000).fit(X_log, y_log)
    acc_log_ours = accuracy(y_log, log_ours.predict(X_log))
    acc_log_sk = accuracy(y_log, log_sk.predict(X_log))

    # 4. Gaussian Naive Bayes accuracy on Iris
    iris = load_iris()
    X_iris, y_iris = iris.data, iris.target
    gnb_ours = GaussianNaiveBayes().fit(X_iris, y_iris)
    gnb_sk = SkGaussianNB().fit(X_iris, y_iris)
    preds_gnb_ours = np.array([gnb_ours.predict(row) for row in X_iris])
    acc_gnb_ours = accuracy(y_iris, preds_gnb_ours)
    acc_gnb_sk = accuracy(y_iris, gnb_sk.predict(X_iris))

    # 5. PCA top-2 cumulative explained variance on Iris
    pca_ours = PCA(n_components=2).fit(X_iris)
    pca_sk = SkPCA(n_components=2).fit(X_iris)
    ev_ours = float(pca_ours.explained_variance_ratio_[:2].sum())
    ev_sk = float(pca_sk.explained_variance_ratio_[:2].sum())

    labels = [
        "Linear Reg.\n(R²)",
        "Ridge Reg.\n(R²)",
        "Logistic Reg.\n(Accuracy)",
        "Gaussian NB\n(Accuracy)",
        "PCA 2D\n(Expl. Var.)",
    ]
    ours_vals = [r2_lin_ours, r2_ridge_ours, acc_log_ours, acc_gnb_ours, ev_ours]
    sk_vals = [r2_lin_sk, r2_ridge_sk, acc_log_sk, acc_gnb_sk, ev_sk]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars_ours = ax.bar(x - width / 2, ours_vals, width, label="From-Scratch (probml)", color=PALETTE["ours"], edgecolor="white")
    bars_sk = ax.bar(x + width / 2, sk_vals, width, label="scikit-learn", color=PALETTE["sklearn"], edgecolor="white")

    for bars in (bars_ours, bars_sk):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )

    ax.set_ylim(0.80, 1.06)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("From-Scratch Implementations vs. scikit-learn Parity Check", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "sklearn_parity.png")


def plot_regression_comparison(rng):
    X = np.linspace(0, 10, 45).reshape(-1, 1)
    y = 2.2 * X[:, 0] + 3.5 + rng.normal(0, 1.8, size=len(X))

    ours = LinearRegression().fit_normal_equations(X, y)
    sk = SkLinearRegression().fit(X, y)
    theta_ridge = ridge_fit(X, y, lam=80.0)

    x_line = np.linspace(0, 10, 200).reshape(-1, 1)
    y_ours = ours.predict(x_line)
    y_sk = sk.predict(x_line)
    y_ridge = theta_ridge[0] + x_line[:, 0] * theta_ridge[1]

    r2 = r2_score(y, ours.predict(X))
    err = mse(y, ours.predict(X))

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.scatter(X[:, 0], y, color="#0F172A", alpha=0.75, s=42, zorder=3, label="Training samples")
    ax.plot(x_line[:, 0], y_ours, color=PALETTE["ours"], linewidth=3.2, label=f"From-Scratch OLS (y = {ours.weights_[0]:.2f}x + {ours.bias_:.2f})")
    ax.plot(x_line[:, 0], y_sk, color=PALETTE["sklearn"], linestyle="--", linewidth=2.2, label=f"scikit-learn OLS (y = {sk.coef_[0]:.2f}x + {sk.intercept_:.2f})")
    ax.plot(x_line[:, 0], y_ridge, color=PALETTE["accent"], linestyle="-.", linewidth=2.2, label=f"From-Scratch Ridge (λ = 80, slope = {theta_ridge[1]:.2f})")

    ax.text(
        0.03,
        0.93,
        f"OLS R² = {r2:.4f} | MSE = {err:.3f}",
        transform=ax.transAxes,
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1"),
    )

    ax.set_xlabel("Feature x")
    ax.set_ylabel("Target y")
    ax.set_title("Linear Regression & Ridge Regularization Fit", pad=12)
    ax.legend(loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "linear_regression_fit.png")


def plot_decision_boundaries(rng):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # Left panel: Binary Logistic Regression probability surface
    X_bin = np.vstack([
        rng.normal([-1.4, -1.1], 1.0, (80, 2)),
        rng.normal([1.4, 1.1], 1.0, (80, 2)),
    ])
    y_bin = np.array([0] * 80 + [1] * 80)
    log_model = LogisticRegression(lr=0.25, epochs=3000).fit(X_bin, y_bin)
    acc_bin = accuracy(y_bin, log_model.predict(X_bin))

    xx, yy = np.meshgrid(
        np.linspace(X_bin[:, 0].min() - 0.8, X_bin[:, 0].max() + 0.8, 220),
        np.linspace(X_bin[:, 1].min() - 0.8, X_bin[:, 1].max() + 0.8, 220),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = log_model.predict_proba(grid).reshape(xx.shape)

    ax = axes[0]
    contour = ax.contourf(xx, yy, probs, levels=25, cmap="RdBu_r", alpha=0.38, vmin=0, vmax=1)
    ax.contour(xx, yy, probs, levels=[0.5], colors=["#0F172A"], linewidths=2.0, linestyles="--")
    for cls, name, color in [(0, "Class 0", PALETTE["classes"][0]), (1, "Class 1", PALETTE["classes"][1])]:
        mask = y_bin == cls
        ax.scatter(X_bin[mask, 0], X_bin[mask, 1], color=color, edgecolor="white", s=45, label=name)

    ax.set_title(f"Logistic Regression Boundary (Acc = {acc_bin:.1%})", pad=10)
    ax.set_xlabel("Feature x₁")
    ax.set_ylabel("Feature x₂")
    ax.legend(loc="upper left")
    fig.colorbar(contour, ax=ax, label="P(y = 1 | x)")

    # Right panel: 3-Class Gaussian Naive Bayes decision regions
    centers = [(-2.2, -1.5), (2.2, -1.2), (0.0, 2.3)]
    X_nb = np.vstack([rng.normal(c, [0.95, 0.85], (65, 2)) for c in centers])
    y_nb = np.repeat([0, 1, 2], 65)
    gnb = GaussianNaiveBayes().fit(X_nb, y_nb)
    acc_nb = accuracy(y_nb, np.array([gnb.predict(row) for row in X_nb]))

    xx2, yy2 = np.meshgrid(
        np.linspace(X_nb[:, 0].min() - 0.8, X_nb[:, 0].max() + 0.8, 280),
        np.linspace(X_nb[:, 1].min() - 0.8, X_nb[:, 1].max() + 0.8, 280),
    )
    grid2 = np.c_[xx2.ravel(), yy2.ravel()]
    preds_grid = np.array([gnb.predict(pt) for pt in grid2]).reshape(xx2.shape)

    ax2 = axes[1]
    cmap_nb = ListedColormap(["#DBEAFE", "#FFEDD5", "#D1FAE5"])
    ax2.contourf(xx2, yy2, preds_grid, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap_nb, alpha=0.85)
    ax2.contour(xx2, yy2, preds_grid, levels=[0.5, 1.5], colors=["#334155"], linewidths=1.2)
    for cls, color in enumerate(PALETTE["classes"]):
        mask = y_nb == cls
        ax2.scatter(X_nb[mask, 0], X_nb[mask, 1], color=color, edgecolor="white", s=45, label=f"Class {cls}")

    ax2.set_title(f"Gaussian Naive Bayes Regions (Acc = {acc_nb:.1%})", pad=10)
    ax2.set_xlabel("Feature x₁")
    ax2.set_ylabel("Feature x₂")
    ax2.legend(loc="upper right")

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.suptitle("From-Scratch Classifier Decision Boundaries", fontsize=14, fontweight="bold", y=1.02)
    save_fig(fig, "decision_boundaries.png")


def plot_pca_iris():
    iris = load_iris()
    X, y = iris.data, iris.target
    names = [name.capitalize() for name in iris.target_names]

    pca_ours = PCA(n_components=2).fit(X)
    Z_ours = pca_ours.transform(X)
    pca_sk = SkPCA().fit(X)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Left: 2D projection
    ax = axes[0]
    for cls, name, color in zip(range(3), names, PALETTE["classes"]):
        mask = y == cls
        ax.scatter(Z_ours[mask, 0], Z_ours[mask, 1], color=color, edgecolor="white", s=52, alpha=0.9, label=name)

    ev = pca_ours.explained_variance_ratio_
    ax.set_xlabel(f"PC 1 ({ev[0]:.1%} variance)")
    ax.set_ylabel(f"PC 2 ({ev[1]:.1%} variance)")
    ax.set_title("Iris 4D → 2D Projection (From-Scratch PCA)", pad=10)
    ax.legend(loc="upper right")

    # Right: Cumulative explained variance parity
    ax2 = axes[1]
    pcs = np.arange(1, X.shape[1] + 1)
    cum_ours = np.cumsum(pca_ours.explained_variance_ratio_) * 100
    cum_sk = np.cumsum(pca_sk.explained_variance_ratio_) * 100

    ax2.bar(pcs, pca_ours.explained_variance_ratio_ * 100, color="#93C5FD", width=0.45, label="Individual variance (probml)")
    ax2.plot(pcs, cum_ours, marker="o", markersize=8, linewidth=2.5, color=PALETTE["ours"], label="Cumulative (probml)")
    ax2.plot(pcs, cum_sk, marker="x", markersize=9, linestyle="--", linewidth=2.0, color=PALETTE["sklearn"], label="Cumulative (scikit-learn)")

    for pc, val in zip(pcs, cum_ours):
        ax2.annotate(f"{val:.1f}%", (pc, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold")

    ax2.set_xticks(pcs)
    ax2.set_ylim(0, 112)
    ax2.set_xlabel("Principal Component")
    ax2.set_ylabel("Explained Variance (%)")
    ax2.set_title("Explained Variance: probml vs. scikit-learn", pad=10)
    ax2.legend(loc="center right")

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    save_fig(fig, "pca_projection.png")


def main():
    apply_style()
    rng = np.random.default_rng(42)
    plot_sklearn_parity(rng)
    plot_regression_comparison(rng)
    plot_decision_boundaries(rng)
    plot_pca_iris()


if __name__ == "__main__":
    main()
