import numpy as np
import pytest

from image_subspace_engine.statistics import (
    center_vectors,
    covariance,
    covariance_matrix,
    mean_vector,
)


def test_mean_vector():
    vectors = np.array(
        [
            [10, 20, 30, 40],
            [20, 40, 60, 80],
            [30, 60, 90, 120],
        ]
    )

    expected = np.array([20, 40, 60, 80])

    result = mean_vector(vectors)

    np.testing.assert_allclose(result, expected)


def test_mean_single_image():
    vectors = np.array([[10, 20, 30]])

    result = mean_vector(vectors)

    np.testing.assert_allclose(result, [10, 20, 30])


def test_mean_preserves_decimals():
    vectors = np.array(
        [
            [10, 20],
            [11, 21],
        ]
    )

    result = mean_vector(vectors)

    np.testing.assert_allclose(result, [10.5, 20.5])


def test_mean_empty_dataset():
    with pytest.raises(ValueError):
        mean_vector(np.empty((0, 4)))


def test_mean_invalid_dimensions():
    with pytest.raises(ValueError):
        mean_vector(np.array([1, 2, 3]))


def test_mean_against_numpy():
    rng = np.random.default_rng(42)

    vectors = rng.integers(0, 256, size=(400, 4096))

    expected = np.mean(vectors, axis=0)

    result = mean_vector(vectors)

    np.testing.assert_allclose(result, expected)


def test_center_vectors():
    vectors = np.array(
        [
            [2, 4],
            [4, 6],
            [6, 8],
        ]
    )

    mean = np.array([4, 6])

    expected = np.array(
        [
            [-2, -2],
            [0, 0],
            [2, 2],
        ]
    )

    result = center_vectors(vectors, mean)

    np.testing.assert_allclose(result, expected)


def test_centered_mean_is_zero():
    vectors = np.array(
        [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90],
        ]
    )

    mean = mean_vector(vectors)
    centered = center_vectors(vectors, mean)

    result = mean_vector(centered)

    np.testing.assert_allclose(result, [0, 0, 0])


def test_centering_is_reversible():
    vectors = np.array(
        [
            [10, 20],
            [30, 40],
            [50, 60],
        ]
    )

    mean = mean_vector(vectors)
    centered = center_vectors(vectors, mean)

    reconstructed = centered + mean

    np.testing.assert_allclose(reconstructed, vectors)


def test_centering_preserves_dimensions():
    vectors = np.zeros((400, 4096))
    mean = np.zeros(4096)

    result = center_vectors(vectors, mean)

    assert result.shape == (400, 4096)


def test_centering_invalid_mean():
    vectors = np.array(
        [
            [10, 20],
            [30, 40],
        ]
    )

    mean = np.array([10, 20, 30])

    with pytest.raises(ValueError):
        center_vectors(vectors, mean)


def test_positive_covariance():
    first = np.array([2, 4, 6])
    second = np.array([2, 4, 6])

    assert covariance(first, second) == pytest.approx(4)


def test_negative_covariance():
    first = np.array([2, 4, 6])
    second = np.array([6, 4, 2])

    assert covariance(first, second) == pytest.approx(-4)


def test_zero_covariance():
    first = np.array([-2, -1, 1, 2])
    second = np.array([1, -1, -1, 1])

    assert covariance(first, second) == pytest.approx(0)


def test_covariance_matrix():
    centered = np.array(
        [
            [3, 1],
            [1, 3],
            [-1, -3],
            [-3, -1],
        ]
    )

    expected = np.array(
        [
            [20 / 3, 4],
            [4, 20 / 3],
        ]
    )

    result = covariance_matrix(centered)

    np.testing.assert_allclose(result, expected)


def test_covariance_matrix_symmetry():
    rng = np.random.default_rng(42)

    vectors = rng.random((20, 10))
    centered = center_vectors(vectors, mean_vector(vectors))

    result = covariance_matrix(centered)

    np.testing.assert_allclose(result, result.T)


def test_covariance_matrix_against_numpy():
    rng = np.random.default_rng(42)

    vectors = rng.random((100, 64))
    centered = center_vectors(vectors, mean_vector(vectors))

    expected = np.cov(vectors, rowvar=False)
    result = covariance_matrix(centered)

    np.testing.assert_allclose(result, expected)
