from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from image_subspace_engine.statistics import (
    covariance,
    covariance_matrix,
    mean_vector,
)

OUTPUT_DIR = Path("outputs/covariance")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load our previously centered photographs
centered = np.load(
    "outputs/centered/centered_vectors.npy",
    allow_pickle=False,
)

number_of_images, number_of_pixels = centered.shape

print("Number of images:", number_of_images)
print("Number of pixels:", number_of_pixels)

# Verify that our dataset is centered
np.testing.assert_allclose(
    mean_vector(centered),
    np.zeros(number_of_pixels),
    atol=1e-10,
)

# Calculate our covariance matrix
print("\nCalculating covariance matrix...")

matrix = covariance_matrix(centered)

print("Covariance matrix shape:", matrix.shape)
print("Number of entries:", matrix.size)

print("\nFirst 5 x 5 covariance values:")
print(matrix[:5, :5])

# Verify one entry using our manual algorithm
expected = covariance(centered[:, 0], centered[:, 1])

np.testing.assert_allclose(matrix[0, 1], expected)

print("\nManual covariance:", expected)
print("Matrix covariance:", matrix[0, 1])

# Save the full mathematical result
np.save(OUTPUT_DIR / "covariance_matrix.npy", matrix)

# Extract individual pixel variances
variances = np.diag(matrix)

print("\nMinimum variance:", variances.min())
print("Maximum variance:", variances.max())

# Visualize variance across the face
plt.figure(figsize=(7, 6))

plt.imshow(
    variances.reshape(64, 64),
    cmap="inferno",
)

plt.colorbar(label="Pixel variance")
plt.title("Pixel variance across 400 faces")
plt.axis("off")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "variance_map.png",
    dpi=200,
)

plt.close()

# Visualize covariance with one selected pixel
row, column = 32, 32

pixel_index = row * 64 + column

relationships = matrix[pixel_index].reshape(64, 64)

limit = np.max(np.abs(relationships))

plt.figure(figsize=(7, 6))

plt.imshow(
    relationships,
    cmap="coolwarm",
    vmin=-limit,
    vmax=limit,
)

plt.scatter(
    column,
    row,
    marker="+",
    color="black",
    s=150,
)

plt.colorbar(label="Covariance")
plt.title(f"Covariance with pixel ({row}, {column})")
plt.axis("off")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "pixel_relationships.png",
    dpi=200,
)

plt.close()

# Visualize a sampled overview of the covariance matrix
plt.figure(figsize=(9, 8))

plt.imshow(
    matrix[::16, ::16],
    cmap="coolwarm",
)

plt.colorbar(label="Covariance")
plt.title("Covariance matrix (sampled overview)")
plt.xlabel("Pixel index / 16")
plt.ylabel("Pixel index / 16")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "covariance_heatmap.png",
    dpi=200,
)

plt.close()

print("\nCovariance analysis completed.")
print("Results saved to:", OUTPUT_DIR)
