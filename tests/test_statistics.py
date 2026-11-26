import numpy as np
import pytest

from image_subspace_engine.statistics import mean_vector


def test_mean_vector():
    vectors = np.array([
        [10, 20, 30, 40],
        [20, 40, 60, 80],
        [30, 60, 90, 120],
    ])

    expected = np.array([20, 40, 60, 80])

    result = mean_vector(vectors)

    np.testing.assert_allclose(result, expected)


def test_mean_single_image():
    vectors = np.array([[10, 20, 30]])

    result = mean_vector(vectors)

    np.testing.assert_allclose(result, [10, 20, 30])


def test_mean_preserves_decimals():
    vectors = np.array([
        [10, 20],
        [11, 21],
    ])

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

    vectors = rng.integers(
        0, 256, size=(400, 4096)
    )

    expected = np.mean(vectors, axis=0)

    result = mean_vector(vectors)

    np.testing.assert_allclose(result, expected)