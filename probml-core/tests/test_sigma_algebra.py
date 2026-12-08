import numpy as np
import pytest

from probml.linalg.projection import (
    project, orthogonal_component, gram_schmidt, verify_orthogonal_basis
)


def test_projection():
    assert np.allclose(project([4, 2], [1, 1]), [3, 3])


def test_orthogonal_component():
    result = orthogonal_component([4, 2], [1, 1])
    assert np.dot(result, [1, 1]) == pytest.approx(0.0)


def test_projection_components_sum_to_original():
    v = np.array([4, 2])
    u = np.array([1, 1])
    result = project(v, u) + orthogonal_component(v, u)
    assert np.allclose(result, v)


def test_gram_schmidt():
    vectors = [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    basis = gram_schmidt(vectors)
    assert verify_orthogonal_basis(basis)


def test_gram_schmidt_preserves_span():
    vectors = [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    basis = gram_schmidt(vectors)
    original_rank = np.linalg.matrix_rank(np.array(vectors).T)
    result_rank = np.linalg.matrix_rank(np.column_stack(basis))
    assert original_rank == result_rank


def test_zero_projection_vector():
    with pytest.raises(ValueError):
        project([1, 2], [0, 0])


def test_dependent_vectors_raise_error():
    with pytest.raises(ValueError):
        gram_schmidt([[1, 2], [2, 4]])
