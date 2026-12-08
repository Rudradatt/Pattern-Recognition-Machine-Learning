import pytest

from probml.linalg.vector_space import (
    norm, inner_product, cosine_similarity, euclidean_distance,
    is_orthogonal, is_orthonormal, is_linearly_independent
)


def test_norm():
    assert norm([3, 4]) == pytest.approx(5.0)


def test_inner_product():
    assert inner_product([1, 2], [3, 4]) == pytest.approx(11.0)


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)


def test_euclidean_distance():
    assert euclidean_distance([1, 2], [4, 6]) == pytest.approx(5.0)


def test_orthogonal_vectors():
    assert is_orthogonal([1, 0], [0, 1])


def test_orthonormal_vectors():
    assert is_orthonormal([1, 0], [0, 1])


def test_linearly_independent_vectors():
    assert is_linearly_independent([[1, 0], [0, 1]])


def test_linearly_dependent_vectors():
    assert not is_linearly_independent([[1, 2], [2, 4]])
