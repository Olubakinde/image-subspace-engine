import numpy as np

from .eigen import top_eigenpairs


def fit_components(
    centered: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Discover principal components from centered data."""

    centered = np.asarray(centered, dtype=np.float64)

    if centered.ndim != 2:
        raise ValueError("Expected a matrix of vectors")

    n, d = centered.shape

    if not 1 <= count <= min(n - 1, d):
        raise ValueError("Invalid number of components")

    gram = (centered @ centered.T) / (n - 1)

    values, small_vectors = top_eigenpairs(
        gram,
        count,
        tolerance=1e-9,
    )

    components = small_vectors @ centered

    components /= np.sqrt((n - 1) * values)[:, None]

    return values, components


def project(
    vector: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """Decompose an image into principal component coefficients."""

    vector = np.asarray(vector, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    components = np.asarray(components, dtype=np.float64)

    if vector.ndim != 1 or vector.shape != mean.shape:
        raise ValueError("Invalid image or mean dimensions")

    if components.ndim != 2:
        raise ValueError("Expected a matrix of components")

    if components.shape[1] != vector.size:
        raise ValueError("Incompatible component dimensions")

    difference = vector - mean

    return components @ difference


def reconstruct(
    coefficients: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """Rebuild an image from its component coefficients."""

    coefficients = np.asarray(coefficients, dtype=np.float64)

    mean = np.asarray(mean, dtype=np.float64)
    components = np.asarray(components, dtype=np.float64)

    if components.ndim != 2:
        raise ValueError("Expected a matrix of components")

    if mean.shape != (components.shape[1],):
        raise ValueError("Invalid mean dimensions")

    if coefficients.shape != (components.shape[0],):
        raise ValueError("Invalid number of coefficients")

    return mean + coefficients @ components


def mean_squared_error(
    original: np.ndarray,
    reconstructed: np.ndarray,
) -> float:
    original = np.asarray(original, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)

    if original.shape != reconstructed.shape:
        raise ValueError("Image dimensions must match")

    if original.size == 0:
        raise ValueError("Images cannot be empty")

    difference = original - reconstructed

    squared = difference**2

    return float(np.sum(squared) / original.size)
