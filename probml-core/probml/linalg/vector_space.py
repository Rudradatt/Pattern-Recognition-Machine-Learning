
import numpy as np


def norm(x):

    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.sum(x ** 2)))


def inner_product(x1, x2):

    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)

    if x1.shape != x2.shape:
        raise ValueError("Vectors must have the same dimensions.")

    return float(np.dot(x1, x2))


def cosine_similarity(x1, x2):

    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)

    n1 = norm(x1)
    n2 = norm(x2)

    if n1 == 0 or n2 == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")

    return inner_product(x1, x2) / (n1 * n2)


def euclidean_distance(x1, x2):

    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)

    if x1.shape != x2.shape:
        raise ValueError("Vectors must have the same dimensions.")

    return norm(x2 - x1)


def is_orthogonal(x1, x2, tol=1e-9):

    return abs(inner_product(x1, x2)) < tol


def is_orthonormal(x1, x2, tol=1e-9):
  
    return (
        is_orthogonal(x1, x2, tol)
        and np.isclose(norm(x1), 1, atol=tol)
        and np.isclose(norm(x2), 1, atol=tol)
    )


def is_linearly_independent(vectors, tol=1e-9):
    """
    Check whether a collection of vectors is linearly independent.
    """
    vectors = np.asarray(vectors, dtype=float)

    if vectors.ndim != 2:
        raise ValueError("Input must be a 2D collection of vectors.")

    # Each row represents one vector.
    rank = np.linalg.matrix_rank(vectors, tol=tol)

    return rank == len(vectors)


if __name__ == "__main__":

    print("VECTOR SPACE TESTING")

    v1 = [3, 4]
    v2 = [1, 0]
    v3 = [0, 1]

    print("1. Norm of [3, 4]:", norm(v1))
    print("2. Inner product of [1, 2] and [3, 4]:",
          inner_product([1, 2], [3, 4]))

    print("3. Cosine similarity of [1, 0] and [0, 1]:",
          cosine_similarity(v2, v3))

    print("4. Euclidean distance between [1, 2] and [4, 6]:",
          euclidean_distance([1, 2], [4, 6]))

    print("5. Are [1, 0] and [0, 1] orthogonal?:",
          is_orthogonal(v2, v3))

    print("6. Are [1, 0] and [0, 1] orthonormal?:",
          is_orthonormal(v2, v3))

    print("7. Are [[1, 0], [0, 1]] linearly independent?:",
          is_linearly_independent([[1, 0], [0, 1]]))

