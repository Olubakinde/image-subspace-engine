import numpy as np


def random_coefficients(
    eigenvalues: np.ndarray,
    count: int,
    *,
    scale: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)

    if eigenvalues.ndim != 1 or eigenvalues.size == 0:
        raise ValueError("Expected a vector of eigenvalues")

    if not np.isfinite(eigenvalues).all():
        raise ValueError("Eigenvalues must be finite")

    if np.any(eigenvalues < 0):
        raise ValueError("Eigenvalues cannot be negative")

    if count < 1:
        raise ValueError("Count must be positive")

    if not np.isfinite(scale) or scale < 0:
        raise ValueError("Scale must be finite and nonnegative")

    rng = np.random.default_rng(seed)

    random_values = rng.normal(size=(count, eigenvalues.size))

    standard_deviations = np.sqrt(eigenvalues)

    return random_values * standard_deviations * scale


def interpolate(
    first: np.ndarray,
    second: np.ndarray,
    t: float,
) -> np.ndarray:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)

    if first.ndim != 1 or first.shape != second.shape:
        raise ValueError("Coefficient dimensions must match")

    if not 0 <= t <= 1:
        raise ValueError("Interpolation must be between 0 and 1")

    return (1 - t) * first + t * second


def modify_component(
    coefficients: np.ndarray,
    eigenvalues: np.ndarray,
    component: int,
    strength: float,
) -> np.ndarray:
    coefficients = np.asarray(coefficients, dtype=np.float64)

    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)

    if coefficients.ndim != 1:
        raise ValueError("Expected a coefficient vector")

    if coefficients.shape != eigenvalues.shape:
        raise ValueError("Dimensions must match")

    if not 0 <= component < coefficients.size:
        raise ValueError("Invalid component index")

    if not np.isfinite(eigenvalues).all():
        raise ValueError("Eigenvalues must be finite")

    if np.any(eigenvalues < 0):
        raise ValueError("Eigenvalues cannot be negative")

    if not np.isfinite(strength):
        raise ValueError("Strength must be finite")

    modified = coefficients.copy()

    modified[component] += strength * np.sqrt(eigenvalues[component])

    return modified
