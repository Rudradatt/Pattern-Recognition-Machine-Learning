import numpy as np


def norm(x: np.ndarray) -> float:
    """Euclidean (L2) norm: sqrt(sum(x_i^2))"""
    return np.sqrt(np.sum(x ** 2))


def inner_product(x1: np.ndarray, x2: np.ndarray) -> float:
    """Dot product: x1^T x2"""
    return np.dot(x1, x2)


def cosine_similarity(x1: np.ndarray, x2: np.ndarray) -> float:
    """<x1,x2> / (||x1|| * ||x2||)"""
    n1 = norm(x1)
    n2 = norm(x2)

    if n1 == 0 or n2 == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector.")

    return inner_product(x1, x2) / (n1 * n2)


def euclidean_distance(x1: np.ndarray, x2: np.ndarray) -> float:
    """||x2 - x1||"""
    return norm(x2 - x1)


def is_orthogonal(
    x1: np.ndarray,
    x2: np.ndarray,
    tol=1e-9
) -> bool:
    """Check if <x1,x2> ≈ 0"""
    return np.isclose(inner_product(x1, x2), 0, atol=tol)


def is_orthonormal(
    x1: np.ndarray,
    x2: np.ndarray,
    tol=1e-9
) -> bool:
    """orthogonal AND both norms ≈ 1"""
    return (
        is_orthogonal(x1, x2, tol)
        and np.isclose(norm(x1), 1, atol=tol)
        and np.isclose(norm(x2), 1, atol=tol)
    )


def is_linearly_independent(vectors: list[np.ndarray]) -> bool:
    """Use matrix rank: independent iff rank(matrix of vectors) == number of vectors"""

    if len(vectors) == 0:
        return True

    matrix = np.column_stack(vectors)

    rank = np.linalg.matrix_rank(matrix)

    return rank == len(vectors)



x1 = np.array([1, 0])
x2 = np.array([0, 1])

print("x1 =", x1)
print("x2 =", x2)

print("\nNorm of x1:", norm(x1))

print("Inner product:", inner_product(x1, x2))

print("Cosine similarity:", cosine_similarity(x1, x2))

print("Euclidean distance:", euclidean_distance(x1, x2))

print("Are x1 and x2 orthogonal?",
      is_orthogonal(x1, x2))

print("Are x1 and x2 orthonormal?",
      is_orthonormal(x1, x2))

print("Are x1 and x2 linearly independent?",
      is_linearly_independent([x1, x2]))