
import numpy as np
import matplotlib.pyplot as plt


def sample_mean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)

    if x.size == 0:
        raise ValueError("Input data cannot be empty.")

    return float(np.mean(x))


def sample_variance(x: np.ndarray, bias_correction=False) -> float:
    x = np.asarray(x, dtype=float)

    if x.size == 0:
        raise ValueError("Input data cannot be empty.")

    if bias_correction and x.size < 2:
        raise ValueError("At least two observations are required.")

    mean = np.mean(x)
    squared_deviations = np.sum((x - mean) ** 2)

    denominator = x.size - 1 if bias_correction else x.size

    return float(squared_deviations / denominator)


def covariance(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.size == 0 or y.size == 0:
        raise ValueError("Input data cannot be empty.")

    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")

    if x.ndim != 1:
        raise ValueError("x and y must be one-dimensional arrays.")

    mean_x = np.mean(x)
    mean_y = np.mean(y)

    cov = np.mean(x * y) - mean_x * mean_y

    return float(cov)


def correlation_coefficient(x: np.ndarray, y: np.ndarray) -> float:
    cov = covariance(x, y)

    std_x = np.sqrt(sample_variance(x))
    std_y = np.sqrt(sample_variance(y))

    if std_x == 0 or std_y == 0:
        raise ValueError("Correlation is undefined for constant data.")

    return float(cov / (std_x * std_y))


def covariance_matrix(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X cannot be empty.")

    centered_X = X - np.mean(X, axis=0)

    return (centered_X.T @ centered_X) / X.shape[0]


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)

    cov_matrix = covariance_matrix(X)

    variances = np.diag(cov_matrix)

    if np.any(variances <= 0):
        raise ValueError(
            "Correlation matrix is undefined for constant features."
        )

    std_devs = np.sqrt(variances)

    corr_matrix = cov_matrix / np.outer(std_devs, std_devs)

    corr_matrix = np.clip(corr_matrix, -1.0, 1.0)

    np.fill_diagonal(corr_matrix, 1.0)

    return corr_matrix


def plot_correlation_heatmap(
    corr_matrix: np.ndarray,
    feature_names: list[str]
):
    corr_matrix = np.asarray(corr_matrix, dtype=float)

    if corr_matrix.ndim != 2 or corr_matrix.shape[0] != corr_matrix.shape[1]:
        raise ValueError("Correlation matrix must be square.")

    if len(feature_names) != corr_matrix.shape[0]:
        raise ValueError("Number of feature names must match matrix size.")

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        corr_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(feature_names)))
    ax.set_yticks(range(len(feature_names)))

    ax.set_xticklabels(feature_names)
    ax.set_yticklabels(feature_names)

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor"
    )

    for i in range(corr_matrix.shape[0]):
        for j in range(corr_matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{corr_matrix[i, j]:.2f}",
                ha="center",
                va="center",
                color="black"
            )

    ax.set_title("Correlation Heatmap")

    fig.colorbar(image, ax=ax, label="Correlation")

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":

    print("\n========== STATISTICAL MOMENTS ==========\n")

    # Test 1: Mean and Variance
    print("1. MEAN AND VARIANCE")

    x = np.array([1, 2, 3, 4, 5])

    print("Data:", x)
    print("Mean:", sample_mean(x))
    print("Population variance:", sample_variance(x))
    print("Sample variance (N-1):", sample_variance(x, bias_correction=True))

    # Test 2: Hours vs Marks
    print("\n2. HOURS VS MARKS")

    hours = np.array([1, 2, 3, 4, 5])
    marks = np.array([4, 2, 8, 6, 10])

    print("Hours:", hours)
    print("Marks:", marks)

    print("Mean hours:", sample_mean(hours))
    print("Mean marks:", sample_mean(marks))

    print("Covariance:", covariance(hours, marks))
    print("Correlation:", correlation_coefficient(hours, marks))

    # Test 3: Covariance and Correlation Matrix
    print("\n3. COVARIANCE AND CORRELATION MATRIX")

    X = np.array([
        [1, 4, 2],
        [2, 2, 3],
        [3, 8, 5],
        [4, 6, 4],
        [5, 10, 6]
    ])

    print("Dataset:\n", X)

    cov_matrix = covariance_matrix(X)
    corr_matrix = correlation_matrix(X)

    print("\nCovariance Matrix:\n", cov_matrix)
    print("\nCorrelation Matrix:\n", corr_matrix)

    # Test 4: NumPy Comparison
    print("\n4. NUMPY VALIDATION")

    numpy_cov = np.cov(X.T, bias=True)
    numpy_corr = np.corrcoef(X.T)

    print("Our covariance matrix:\n", cov_matrix)
    print("\nNumPy covariance matrix:\n", numpy_cov)

    print("\nCovariance matrices match:",
          np.allclose(cov_matrix, numpy_cov))

    print("Correlation matrices match:",
          np.allclose(corr_matrix, numpy_corr))

    # Test 5: Correlation Matrix Diagonal
    print("\n5. CORRELATION MATRIX DIAGONAL")

    print("Diagonal:", np.diag(corr_matrix))
    print("All diagonal values are 1:",
          np.allclose(np.diag(corr_matrix), 1.0))

    # Test 6: Correlation of 0.5
    print("\n6. CORRELATION SANITY CHECK")

    A = np.array([1, 2, 3])
    B = np.array([1, 3, 2])

    print("A:", A)
    print("B:", B)
    print("Correlation:", correlation_coefficient(A, B))

    # Test 7: Heatmap
    print("\n7. CORRELATION HEATMAP")

    feature_names = ["Hours", "Marks", "Practice"]

    plot_correlation_heatmap(corr_matrix, feature_names)

    # Test 8: Large random sample
    print("\n8. LARGE RANDOM SAMPLE VALIDATION")

    rng = np.random.default_rng(42)

    samples = rng.normal(loc=50, scale=10, size=100000)

    print("Theoretical mean:", 50)
    print("Empirical mean:", sample_mean(samples))

    print("Theoretical variance:", 100)
    print("Empirical variance:", sample_variance(samples))

    print("EXECUTION COMPLETED")
