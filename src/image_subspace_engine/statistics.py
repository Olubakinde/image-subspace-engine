import numpy as np


def mean_vector(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)

    if vectors.ndim != 2:
        raise ValueError("Expected a matrix of vectors")

    if vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError("Vectors cannot be empty")

    number_of_images, number_of_pixels = vectors.shape

    total = np.zeros(number_of_pixels, dtype=np.float64)

    for vector in vectors:
        total += vector

    return total / number_of_images
