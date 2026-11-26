import numpy as np


def encode(
    images: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """Convert images into compressed coefficients."""

    images = np.asarray(images, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    components = np.asarray(components, dtype=np.float32)

    centered = images - mean

    coefficients = centered @ components.T

    return coefficients


def decode(
    coefficients: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """Reconstruct images from compressed coefficients."""

    coefficients = np.asarray(coefficients, dtype=np.float32)

    mean = np.asarray(mean, dtype=np.float32)

    components = np.asarray(components, dtype=np.float32)

    reconstructed = mean + coefficients @ components

    return reconstructed


def to_uint8(
    images: np.ndarray,
) -> np.ndarray:
    """Convert mathematical values into valid pixels."""

    return np.clip(np.rint(images), 0, 255).astype(np.uint8)


def compression_ratio(
    original_bytes: int,
    compressed_bytes: int,
) -> float:
    if original_bytes <= 0 or compressed_bytes <= 0:
        raise ValueError("File sizes must be positive")

    return original_bytes / compressed_bytes


def storage_savings(
    original_bytes: int,
    compressed_bytes: int,
) -> float:
    if original_bytes <= 0 or compressed_bytes <= 0:
        raise ValueError("File sizes must be positive")

    return (1 - compressed_bytes / original_bytes) * 100
