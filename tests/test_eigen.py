import numpy as np
import pytest

from image_subspace_engine.eigen import (
    remove_components,
    top_eigenpairs,
)


def test_remove_components():
    vector = np.array([3.0, 4.0])

    basis = [np.array([1.0, 0.0])]

    result = remove_components(vector, basis)

    np.testing.assert_allclose(result, [0, 4])


def test_known_eigenvalues():
    matrix = (
        np.array(
            [
                [20, 12],
                [12, 20],
            ]
        )
        / 3
    )

    values, _ = top_eigenpairs(matrix, 2)

    np.testing.assert_allclose(
        values,
        [32 / 3, 8 / 3],
    )


def test_known_eigenvectors():
    matrix = (
        np.array(
            [
                [20, 12],
                [12, 20],
            ]
        )
        / 3
    )

    _, vectors = top_eigenpairs(matrix, 2)

    expected = np.array(
        [
            [1, 1],
            [1, -1],
        ]
    ) / np.sqrt(2)

    np.testing.assert_allclose(
        np.abs(np.sum(vectors * expected, axis=1)),
        [1, 1],
    )


def test_eigenvector_equation():
    matrix = np.array(
        [
            [5, 2],
            [2, 5],
        ]
    )

    values, vectors = top_eigenpairs(matrix, 2)

    for value, vector in zip(values, vectors):
        np.testing.assert_allclose(
            matrix @ vector,
            value * vector,
            atol=1e-8,
        )


def test_eigenvectors_are_orthonormal():
    matrix = np.array(
        [
            [5, 2],
            [2, 5],
        ]
    )

    _, vectors = top_eigenpairs(matrix, 2)

    np.testing.assert_allclose(
        vectors @ vectors.T,
        np.eye(2),
        atol=1e-8,
    )


def test_against_numpy():
    rng = np.random.default_rng(17)

    data = rng.normal(size=(20, 8))
    data -= data.mean(axis=0)

    matrix = data.T @ data / 19

    values, vectors = top_eigenpairs(matrix, 4)

    expected = np.linalg.eigvalsh(matrix)[::-1][:4]

    np.testing.assert_allclose(
        values,
        expected,
        rtol=1e-7,
    )

    np.testing.assert_allclose(
        matrix @ vectors.T,
        vectors.T * values,
        atol=1e-7,
    )


def test_insufficient_positive_eigenvalues():
    matrix = np.diag([3.0, 0.0])

    with pytest.raises(ValueError):
        top_eigenpairs(matrix, 2)


def test_invalid_matrix():
    matrix = np.zeros((2, 3))

    with pytest.raises(ValueError):
        top_eigenpairs(matrix, 1)
