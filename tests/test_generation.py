import numpy as np
import pytest

from image_subspace_engine.generation import (
    interpolate,
    modify_component,
    random_coefficients,
)


def test_random_coefficient_scaling():
    eigenvalues = np.array([4.0, 9.0, 16.0])

    rng = np.random.default_rng(42)

    expected = rng.normal(size=(5, 3)) * [2, 3, 4]

    result = random_coefficients(
        eigenvalues,
        count=5,
        seed=42,
    )

    np.testing.assert_allclose(result, expected)


def test_random_coefficients_reproducible():
    eigenvalues = np.array([4.0, 9.0])

    first = random_coefficients(eigenvalues, 10, seed=42)

    second = random_coefficients(eigenvalues, 10, seed=42)

    np.testing.assert_array_equal(first, second)


def test_zero_generation_scale():
    eigenvalues = np.array([4.0, 9.0])

    result = random_coefficients(
        eigenvalues,
        count=5,
        scale=0,
        seed=42,
    )

    np.testing.assert_allclose(
        result,
        np.zeros((5, 2)),
    )


def test_interpolation():
    first = np.array([2, 4, 6])
    second = np.array([8, 2, 4])

    np.testing.assert_allclose(
        interpolate(first, second, 0),
        first,
    )

    np.testing.assert_allclose(
        interpolate(first, second, 1),
        second,
    )

    np.testing.assert_allclose(
        interpolate(first, second, 0.5),
        [5, 3, 5],
    )


def test_modify_component():
    coefficients = np.array([1.0, 2.0, 3.0])
    eigenvalues = np.array([4.0, 9.0, 16.0])

    result = modify_component(
        coefficients,
        eigenvalues,
        component=1,
        strength=2,
    )

    np.testing.assert_allclose(result, [1, 8, 3])

    # The original coefficients must remain unchanged.
    np.testing.assert_allclose(
        coefficients,
        [1, 2, 3],
    )


def test_invalid_generation_inputs():
    with pytest.raises(ValueError):
        random_coefficients(
            np.array([-4.0]),
            count=1,
        )

    with pytest.raises(ValueError):
        interpolate(
            np.array([1, 2]),
            np.array([3, 4]),
            1.5,
        )

    with pytest.raises(ValueError):
        modify_component(
            np.array([1, 2]),
            np.array([4, 9]),
            component=5,
            strength=1,
        )
