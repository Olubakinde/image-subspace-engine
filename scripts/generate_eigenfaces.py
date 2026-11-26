from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from image_subspace_engine.eigen import top_eigenpairs

OUTPUT_DIR = Path("outputs/eigenfaces")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUMBER_OF_COMPONENTS = 10

# Load our centered dataset.
centered = np.load(
    "outputs/centered/centered_vectors.npy",
    allow_pickle=False,
)

number_of_images, number_of_pixels = centered.shape

print("Centered dataset:", centered.shape)

# Build the smaller Gram matrix.
gram = (centered @ centered.T) / (number_of_images - 1)

print("Gram matrix:", gram.shape)

# Discover eigenvalues using our own solver.
print("\nCalculating eigenpairs...")

eigenvalues, small_vectors = top_eigenpairs(
    gram,
    NUMBER_OF_COMPONENTS,
)

print("\nEigenvalues:")
print(eigenvalues)

# Convert eigenvectors into pixel space.
eigenvectors = []

for value, vector in zip(eigenvalues, small_vectors):
    eigenface = centered.T @ vector

    eigenface /= np.sqrt((number_of_images - 1) * value)

    eigenvectors.append(eigenface)

eigenvectors = np.stack(eigenvectors)

print("\nEigenvector dimensions:")
print(eigenvectors.shape)

# Verify orthogonality.
np.testing.assert_allclose(
    eigenvectors @ eigenvectors.T,
    np.eye(NUMBER_OF_COMPONENTS),
    atol=1e-7,
)

# Verify against our original covariance matrix.
covariance = np.load(
    "outputs/covariance/covariance_matrix.npy",
    mmap_mode="r",
    allow_pickle=False,
)

left = covariance @ eigenvectors.T

right = eigenvectors.T * eigenvalues

relative_errors = np.linalg.norm(left - right, axis=0) / eigenvalues

print("\nEigenvector equation errors:")
print(relative_errors)

assert np.all(relative_errors < 1e-7)

# Calculate explained variance.
total_variance = np.trace(covariance)

explained_variance = eigenvalues / total_variance

print("\nExplained variance:")
print(explained_variance * 100)

print(
    "\nTotal explained variance:",
    explained_variance.sum() * 100,
    "%",
)

# Save our mathematical model components.
np.save(
    OUTPUT_DIR / "eigenvalues.npy",
    eigenvalues,
)

np.save(
    OUTPUT_DIR / "eigenvectors.npy",
    eigenvectors,
)

np.save(
    OUTPUT_DIR / "explained_variance.npy",
    explained_variance,
)

np.savetxt(
    OUTPUT_DIR / "eigenvalues.txt",
    eigenvalues,
)

# Save each eigenvector as an image.
fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for index, vector in enumerate(eigenvectors):
    pattern = vector.reshape(64, 64)

    limit = np.max(np.abs(pattern))

    # Map negative and positive values to grayscale.
    display = ((pattern / limit) + 1) * 127.5

    display = np.clip(np.rint(display), 0, 255).astype(np.uint8)

    image = Image.fromarray(display)

    image.resize(
        (512, 512),
        Image.Resampling.NEAREST,
    ).save(OUTPUT_DIR / f"eigenface_{index + 1:02d}.png")

    ax = axes.flat[index]

    ax.imshow(
        pattern,
        cmap="gray",
        vmin=-limit,
        vmax=limit,
    )

    ax.set_title(
        f"Eigenface {index + 1}\n{explained_variance[index] * 100:.2f}% variance"
    )

    ax.axis("off")

fig.suptitle("Eigenfaces generated using custom power iteration")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "eigenfaces.png",
    dpi=200,
)

plt.close()

# Visualize the eigenvalues.
plt.figure(figsize=(10, 5))

plt.bar(
    np.arange(1, NUMBER_OF_COMPONENTS + 1),
    explained_variance * 100,
)

plt.xlabel("Eigenvector")
plt.ylabel("Explained variance (%)")
plt.title("Variance captured by each eigenface")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "explained_variance.png",
    dpi=200,
)

plt.close()

print("\nEigenfaces generated successfully.")

# Experiment with the first eigenface.
mean = np.load(
    "outputs/mean_vector.npy",
    allow_pickle=False,
)

pattern = eigenvectors[0]

# Standard deviation along the first eigenvector.
standard_deviation = np.sqrt(eigenvalues[0])

strengths = [-2, -1, 0, 1, 2]

fig, axes = plt.subplots(1, len(strengths), figsize=(15, 4))

for index, strength in enumerate(strengths):
    coefficient = strength * standard_deviation

    # Generate a face using linear algebra.
    generated = mean + coefficient * pattern

    pixels = np.clip(
        np.rint(generated.reshape(64, 64)),
        0,
        255,
    ).astype(np.uint8)

    image = Image.fromarray(pixels)

    image.resize(
        (512, 512),
        Image.Resampling.NEAREST,
    ).save(OUTPUT_DIR / f"component_1_{strength:+d}.png")

    axes[index].imshow(
        pixels,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    axes[index].set_title(f"Strength: {strength:+d}")

    axes[index].axis("off")

fig.suptitle("Generating faces by moving along an eigenvector")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "first_component_experiment.png",
    dpi=200,
)

plt.close()

print("Eigenvector generation experiment saved.")
