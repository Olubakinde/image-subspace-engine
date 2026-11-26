import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from image_subspace_engine.pca import (
    fit_components,
    mean_squared_error,
    project,
    reconstruct,
)
from image_subspace_engine.pixels import (
    load_grayscale,
    vectorize,
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--image",
    default="data/faces/face_000.png",
)

parser.add_argument(
    "--components",
    type=int,
    default=100,
)

args = parser.parse_args()

OUTPUT_DIR = (
    Path("outputs/reconstruction") / f"{Path(args.image).stem}_{args.components}"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load our previous mathematical results.

centered = np.load(
    "outputs/centered/centered_vectors.npy",
    allow_pickle=False,
)

mean = np.load(
    "outputs/mean_vector.npy",
    allow_pickle=False,
)


# Discover principal components.

print("Discovering principal components...")

values, components = fit_components(
    centered,
    args.components,
)

print("Eigenvalues shape:", values.shape)
print("Eigenvectors shape:", components.shape)


# Verify the mathematical results.

np.testing.assert_allclose(
    components @ components.T,
    np.eye(args.components),
    atol=1e-7,
)

n = centered.shape[0]

left = (centered.T @ (centered @ components.T)) / (n - 1)

right = components.T * values

relative_errors = np.linalg.norm(left - right, axis=0) / values

print(
    "Maximum relative eigenvector error:",
    relative_errors.max(),
)

if relative_errors.max() > 1e-6:
    raise RuntimeError("Eigenvectors failed verification")


# Save the learned mathematical model.

np.savez(
    OUTPUT_DIR / "model.npz",
    mean=mean,
    eigenvalues=values,
    components=components,
    image_shape=np.array([64, 64]),
)


# Load the photograph we want to reconstruct.

pixels = load_grayscale(args.image)

if pixels.shape != (64, 64):
    raise ValueError("Expected a 64 x 64 image")

original = vectorize(pixels)


# Decompose the photograph.

coefficients = project(
    original,
    mean,
    components,
)

print("\nOriginal vector:", original.shape)
print("Coefficient vector:", coefficients.shape)

print("\nFirst 10 coefficients:")
print(coefficients[:10])

np.savetxt(
    OUTPUT_DIR / "coefficients.txt",
    coefficients,
    fmt="%.8f",
)


# Calculate the total variance of the dataset.

total_variance = np.sum(centered**2) / (n - 1)


# Decide how many components to retain.

counts = sorted(
    {k for k in [0, 1, 5, 10, 25, 50, 100, args.components] if k <= args.components}
)


# Prepare the comparison figure.

fig, axes = plt.subplots(2, 5, figsize=(18, 8))

for ax in axes.flat:
    ax.axis("off")

axes.flat[0].imshow(
    pixels,
    cmap="gray",
    vmin=0,
    vmax=255,
)

axes.flat[0].set_title("Original photograph")

Image.fromarray(pixels.astype(np.uint8)).save(OUTPUT_DIR / "original.png")


# Reconstruct using different component counts.

results = []

for index, count in enumerate(counts):
    selected_coefficients = coefficients[:count]

    selected_components = components[:count]

    rebuilt = reconstruct(
        selected_coefficients,
        mean,
        selected_components,
    )

    mse = mean_squared_error(
        original,
        rebuilt,
    )

    variance = np.sum(values[:count]) / total_variance * 100

    results.append([count, mse, variance])

    print(f"Components: {count:3d} | MSE: {mse:10.4f} | Variance: {variance:6.2f}%")

    # Convert the numerical vector into an image.

    display = np.clip(
        np.rint(rebuilt.reshape(64, 64)),
        0,
        255,
    ).astype(np.uint8)

    image = Image.fromarray(display)

    image.save(OUTPUT_DIR / f"reconstruction_{count:03d}.png")

    ax = axes.flat[index + 1]

    ax.imshow(
        display,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    ax.set_title(f"{count} components\nMSE: {mse:.2f}")


# Save the visual comparison.

fig.suptitle(
    "Face reconstruction using custom PCA",
    fontsize=20,
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "comparison.png",
    dpi=200,
)

plt.close()


# Save the numerical reconstruction results.

results = np.array(results)

np.savetxt(
    OUTPUT_DIR / "reconstruction_errors.csv",
    results,
    delimiter=",",
    header="components,mse,explained_variance_percent",
    comments="",
)


# Plot reconstruction error.

plt.figure(figsize=(9, 5))

plt.plot(
    results[:, 0],
    results[:, 1],
    marker="o",
)

plt.xlabel("Number of eigenvectors")
plt.ylabel("Mean squared error")
plt.title("Reconstruction error vs. component count")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "reconstruction_error.png",
    dpi=200,
)

plt.close()

print("\nReconstruction completed.")
print("Results saved to:", OUTPUT_DIR)
