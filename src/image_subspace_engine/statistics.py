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


def center_vectors(
    vectors: np.ndarray,
    mean: np.ndarray,
) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)

    if vectors.ndim != 2:
        raise ValueError("Expected a matrix of vectors")

    if vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError("Vectors cannot be empty")

    if mean.shape != (vectors.shape[1],):
        raise ValueError("Mean vector has incorrect dimensions")

    centered = np.zeros_like(vectors)

    for index, vector in enumerate(vectors):
        centered[index] = vector - mean

    return centered
