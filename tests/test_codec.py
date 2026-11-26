import numpy as np
import pytest

from image_subspace_engine.codec import (
    compression_ratio,
    decode,
    encode,
    storage_savings,
    to_uint8,
)


def test_encode_decode():
    images = np.array(
        [
            [8, 6],
            [4, 2],
        ]
    )

    mean = np.array([5, 5])

    components = np.array(
        [
            [1, 1],
            [1, -1],
        ]
    ) / np.sqrt(2)

    coefficients = encode(images, mean, components)

    reconstructed = decode(coefficients, mean, components)

    np.testing.assert_allclose(
        reconstructed,
        images,
        atol=1e-5,
    )


def test_partial_reconstruction():
    images = np.array([[8, 6]])

    mean = np.array([5, 5])

    components = np.array([[1, 1]]) / np.sqrt(2)

    coefficients = encode(images, mean, components)

    reconstructed = decode(coefficients, mean, components)

    np.testing.assert_allclose(
        reconstructed,
        [[7, 7]],
        atol=1e-5,
    )


def test_coefficient_storage_type():
    images = np.array([[8, 6]])
    mean = np.array([5, 5])
    components = np.eye(2)

    result = encode(images, mean, components)

    assert result.dtype == np.float32
    assert result.nbytes == 8


def test_pixel_conversion():
    values = np.array([-10, 0, 100.6, 255, 300])

    expected = [0, 0, 101, 255, 255]

    np.testing.assert_array_equal(
        to_uint8(values),
        expected,
    )


def test_compression_ratio():
    assert compression_ratio(4096, 400) == pytest.approx(10.24)


def test_storage_savings():
    assert storage_savings(1000, 250) == pytest.approx(75)


def test_negative_storage_savings():
    assert storage_savings(1000, 2000) == pytest.approx(-100)
