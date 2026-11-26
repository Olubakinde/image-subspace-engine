import numpy as np
import pytest

from image_subspace_engine.pca import (
    fit_components,
    mean_squared_error,
    project,
    reconstruct,
)

MEAN = np.array([5.0, 5.0])

COMPONENTS = np.array(
    [
        [1, 1],
        [1, -1],
    ]
) / np.sqrt(2)

ORIGINAL = np.array([8.0, 6.0])


def test_project():
    result = project(
        ORIGINAL,
        MEAN,
        COMPONENTS,
    )

    expected = np.array(
        [
            2 * np.sqrt(2),
            np.sqrt(2),
        ]
    )

    np.testing.assert_allclose(result, expected)


def test_exact_reconstruction():
    coefficients = project(
        ORIGINAL,
        MEAN,
        COMPONENTS,
    )

    result = reconstruct(
        coefficients,
        MEAN,
        COMPONENTS,
    )

    np.testing.assert_allclose(result, ORIGINAL)


def test_partial_reconstruction():
    coefficients = project(
        ORIGINAL,
        MEAN,
        COMPONENTS[:1],
    )

    result = reconstruct(
        coefficients,
        MEAN,
        COMPONENTS[:1],
    )

    np.testing.assert_allclose(result, [7, 7])


def test_zero_components():
    result = reconstruct(
        np.empty(0),
        MEAN,
        COMPONENTS[:0],
    )

    np.testing.assert_allclose(result, MEAN)


def test_fit_components():
    centered = np.array(
        [
            [3, 1],
            [1, 3],
            [-1, -3],
            [-3, -1],
        ]
    )

    values, components = fit_components(centered, 2)

    np.testing.assert_allclose(
        values,
        [32 / 3, 8 / 3],
    )

    np.testing.assert_allclose(
        components @ components.T,
        np.eye(2),
        atol=1e-8,
    )

    covariance = centered.T @ centered / 3

    np.testing.assert_allclose(
        covariance @ components.T,
        components.T * values,
        atol=1e-8,
    )


def test_mean_squared_error():
    result = mean_squared_error(
        ORIGINAL,
        np.array([7, 7]),
    )

    assert result == pytest.approx(1)
