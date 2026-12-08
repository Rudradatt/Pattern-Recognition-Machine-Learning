import numpy as np

from probml.linalg.vector_space import (
    inner_product,
    norm,
    is_orthogonal
)


def project(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    v = np.asarray(v)
    u = np.asarray(u)

    u_norm_squared = norm(u) ** 2

    if np.isclose(u_norm_squared, 0.0):
        raise ValueError("Cannot project onto the zero vector.")

    return (inner_product(v, u) / u_norm_squared) * u


def orthogonal_component(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    v = np.asarray(v)

    return v - project(v, u)


def gram_schmidt(vectors: list[np.ndarray]) -> list[np.ndarray]:
    orthogonal_vectors = []

    for vector in vectors:
        v = np.asarray(vector, dtype=float)
        u = v.copy()

        for previous in orthogonal_vectors:
            u = u - project(v, previous)

        if np.isclose(norm(u), 0.0):
            raise ValueError(
                "Input vectors are linearly dependent; "
                "cannot create an orthogonal basis."
            )

        orthogonal_vectors.append(u)

    return orthogonal_vectors


def verify_orthogonal_basis(
    basis: list[np.ndarray],
    tol=1e-9
) -> bool:

    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            if not is_orthogonal(basis[i], basis[j], tol):
                return False

    return True


if __name__ == "__main__":

    print("Running projection.py tests...\n")

    v = np.array([4.0, 2.0])
    u = np.array([1.0, 1.0])

    result = project(v, u)
    expected = np.array([3.0, 3.0])

    assert np.allclose(result, expected)

    print("Test 1: project() PASSED")
    print("  Result:", result)

    v_o = orthogonal_component(v, u)

    dot_product = inner_product(v_o, u)

    assert abs(dot_product) < 1e-9

    print("Test 2: orthogonal_component() PASSED")
    print("  Orthogonal component:", v_o)
    print("  Dot product with u:", dot_product)

    rng = np.random.default_rng(42)

    vectors = [
        rng.random(3),
        rng.random(3),
        rng.random(3)
    ]

    basis = gram_schmidt(vectors)

    assert verify_orthogonal_basis(basis)

    print("Test 3: gram_schmidt() PASSED")
    print("  Orthogonal basis:")

    for vector in basis:
        print("   ", vector)

    A = np.column_stack(vectors)

    Q, R = np.linalg.qr(A)

    gs_Q = np.column_stack([
        vector / np.linalg.norm(vector)
        for vector in basis
    ])

    for i in range(Q.shape[1]):

        similarity = abs(
            np.dot(gs_Q[:, i], Q[:, i])
        )

        assert np.isclose(similarity, 1.0, atol=1e-9)

    print("Test 4: QR comparison PASSED")

    print("ALL PROJECTION TESTS PASSED")