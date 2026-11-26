import numpy as np
from PIL import Image

from image_subspace_engine.pixels import (
    load_grayscale,
    vectorize,
)


def test_load_grayscale(tmp_path):
    expected = np.array([[0, 100], [200, 255]], dtype=np.uint8)

    path = tmp_path / "test.png"

    Image.fromarray(expected).save(path)

    result = load_grayscale(path)

    np.testing.assert_array_equal(result, expected)

    assert result.shape == (2, 2)
    assert result.dtype == np.float64


def test_vectorize():
    pixels = np.array([[1, 2], [3, 4]])

    result = vectorize(pixels)

    expected = np.array([1, 2, 3, 4])

    np.testing.assert_array_equal(result, expected)


def test_vectorize_preserves_pixel_count():
    pixels = np.zeros((64, 64))

    result = vectorize(pixels)

    assert result.shape == (4096,)
    assert result.size == pixels.size
