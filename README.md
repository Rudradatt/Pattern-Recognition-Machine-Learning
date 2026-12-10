# Pattern Recognition & Machine Learning (`probml-core`)

A from-scratch implementation of core Pattern Recognition and Machine Learning foundations in Python and NumPy—built to understand the math, numerical stability, and edge cases behind standard ML libraries.

Every implementation is validated by a 105-test `pytest` suite that checks analytical solutions and benchmarks results directly against `scikit-learn`, `SciPy`, and `NumPy`.

## Core Algorithms Implemented

- **Probability & Information Theory:** Sigma-algebra checks, `Bernoulli`, `Binomial`, `Uniform`, and `Gaussian` distributions (PMF/PDF, CDF, moments, MLE), sequential `BayesianUpdater`, entropy, cross-entropy, and KL divergence.
- **Statistics & Estimation:** Sample moments, covariance/correlation matrices, Central Limit Theorem simulations, closed-form and numerical MLE (golden-section search, gradient ascent, L-BFGS-B), Beta/Gaussian MAP estimation, and Ridge regression.
- **Linear Algebra & Regression:** Vector norms, inner products, cosine similarity, Gram-Schmidt orthogonalization, and `LinearRegression` solved via normal equations, QR projection, and gradient descent.
- **Classifiers & Dimensionality Reduction:** `LogisticRegression` (with L2 regularization), `SoftmaxRegression`, soft-margin `LinearSVM` (sub-gradient descent), `KNN`, `MultinomialNaiveBayes` (Laplace/Lidstone smoothing), `GaussianNaiveBayes`, and `PCA` via covariance eigen-decomposition.
- **Preprocessing, Model Selection & Metrics:** `SimpleImputer`, `StandardScaler`, `MinMaxScaler`, `L2Normalizer`, `BagOfWords`, k-fold / stratified k-fold / forward-chaining time-series splits, empirical bias-variance decomposition, and classification/regression metrics.

## Repository Layout

```text
.
├── pyproject.toml
├── probml-core/
│   ├── probml/          # Core library modules
│   ├── examples/
│   │   └── run_demo.py  # Worked numerical walkthroughs
│   └── tests/
│       └── test_all.py  # 105-test pytest suite (including sklearn benchmarks)
```

## Quick Start

### 1. Install dependencies

From the repository root (Python 3.10+):

```bash
pip install -e ".[dev]"
```

### 2. Run the demo

Reproduces worked numerical examples across MLE, MAP, Ridge shrinkage, information theory, PCA, logistic regression, kNN, metrics, and bias-variance tradeoffs:

```bash
python probml-core/examples/run_demo.py
```

### 3. Run the test suite

**Windows (PowerShell):**

```powershell
$env:PYTHONPATH = "probml-core"; python -m pytest probml-core/tests -v
```

**macOS / Linux:**

```bash
PYTHONPATH=probml-core python -m pytest probml-core/tests -v
```
