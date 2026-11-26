import numpy as np


def remove_components(
    vector: np.ndarray,
    basis: list[np.ndarray] | np.ndarray,
) -> np.ndarray:
    result = np.asarray(vector, dtype=np.float64).copy()

    if len(basis) == 0:
        return result

    directions = np.asarray(basis, dtype=np.float64)

    for _ in range(2):
        projections = directions @ result

        result -= projections @ directions

    return result


def top_eigenpairs(
    matrix: np.ndarray,
    count: int,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 20_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Find leading positive eigenpairs of a PSD matrix."""

    matrix = np.asarray(matrix, dtype=np.float64)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("Expected a nonempty square matrix")

    if not np.isfinite(matrix).all():
        raise ValueError("Matrix must contain finite values")

    if not np.allclose(matrix, matrix.T):
        raise ValueError("Matrix must be symmetric")

    if not 1 <= count <= matrix.shape[0]:
        raise ValueError("Invalid number of eigenvectors")

    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("Invalid solver settings")

    scale = np.linalg.norm(matrix, ord=np.inf)

    floor = 10 * np.finfo(np.float64).eps * scale

    rng = np.random.default_rng(42)

    eigenvalues = []
    eigenvectors = []

    for index in range(count):
        basis = np.asarray(
            eigenvectors,
            dtype=np.float64,
        ).reshape(-1, matrix.shape[0])
        # Start with a random vector.
        vector = rng.normal(size=matrix.shape[0])

        # Remove directions we already discovered.
        vector = remove_components(vector, basis)

        # Normalize the vector.
        vector /= np.linalg.norm(vector)

        for _ in range(max_iterations):
            # Multiply by the matrix.
            product = matrix @ vector

            # Remove previously discovered directions.
            product = remove_components(product, basis)

            length = np.linalg.norm(product)

            if length <= floor:
                raise ValueError("Not enough positive eigenvalues")

            # Calculate the current eigenvalue.
            eigenvalue = float(vector @ product)

            # Check whether Cv is approximately λv
            # within the remaining subspace.
            residual = np.linalg.norm(product - eigenvalue * vector)

            if eigenvalue > floor and residual <= tolerance * eigenvalue:
                break

            # Normalize and repeat.
            vector = product / length

        else:
            raise RuntimeError(f"Component {index + 1} did not converge")

        eigenvalues.append(eigenvalue)
        eigenvectors.append(vector)

    return (
        np.array(eigenvalues),
        np.stack(eigenvectors),
    )
