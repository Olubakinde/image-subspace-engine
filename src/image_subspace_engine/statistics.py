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


def covariance(
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)

    if first.ndim != 1 or second.ndim != 1:
        raise ValueError("Expected one-dimensional vectors")

    if first.shape != second.shape:
        raise ValueError("Vectors must have equal lengths")

    if first.size < 2:
        raise ValueError("At least two observations required")

    first_mean = mean_vector(first.reshape(-1, 1))[0]
    second_mean = mean_vector(second.reshape(-1, 1))[0]

    total = 0.0

    for a, b in zip(first, second):
        total += (a - first_mean) * (b - second_mean)

    return float(total / (first.size - 1))


def covariance_matrix(
    centered: np.ndarray,
) -> np.ndarray:
    """Calculate sample covariance from centered data."""

    centered = np.asarray(centered, dtype=np.float64)

    if centered.ndim != 2:
        raise ValueError("Expected a matrix of vectors")

    number_of_images, number_of_pixels = centered.shape

    if number_of_images < 2:
        raise ValueError("At least two images required")

    if number_of_pixels == 0:
        raise ValueError("Images cannot be empty")

    return (centered.T @ centered) / (number_of_images - 1)
