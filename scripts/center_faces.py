from pathlib import Path

import numpy as np
from PIL import Image

from image_subspace_engine.pixels import (
    load_grayscale,
    vectorize,
)
from image_subspace_engine.statistics import (
    center_vectors,
    mean_vector,
)

DATA_DIR = Path("data/faces")
OUTPUT_DIR = Path("outputs/centered")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

paths = sorted(DATA_DIR.glob("*.png"))

if not paths:
    raise ValueError("No face images found")

vectors = []

for path in paths:
    pixels = load_grayscale(path)

    if pixels.shape != (64, 64):
        raise ValueError(f"Invalid image dimensions: {path}")

    vectors.append(vectorize(pixels))

dataset = np.array(vectors, dtype=np.float64)

# Calculate the average face
mean = mean_vector(dataset)

# Center all 400 photographs
centered = center_vectors(dataset, mean)

print("Original dataset shape:", dataset.shape)
print("Centered dataset shape:", centered.shape)

print("\nOriginal first 10 pixels:")
print(dataset[0, :10])

print("\nAverage first 10 pixels:")
print(mean[:10])

print("\nCentered first 10 pixels:")
print(centered[0, :10])

print("\nMinimum centered value:", centered.min())
print("Maximum centered value:", centered.max())

# Verify that the centered dataset has a mean of zero
np.testing.assert_allclose(
    mean_vector(centered),
    np.zeros(dataset.shape[1]),
    atol=1e-10,
)

# Verify that centering is reversible
np.testing.assert_allclose(
    centered + mean,
    dataset,
)

# Save the complete mathematical results
np.save(OUTPUT_DIR / "centered_vectors.npy", centered)

np.savetxt(
    OUTPUT_DIR / "centered_face_000.txt",
    centered[0].reshape(64, 64),
    fmt="%.6f",
)

# Save visual results for every photograph
for index, vector in enumerate(centered):
    difference = vector.reshape(64, 64)

    # Map signed differences to displayable pixel values
    display = (difference + 255) / 2

    display = np.clip(np.rint(display), 0, 255).astype(np.uint8)

    image = Image.fromarray(display)

    image.save(OUTPUT_DIR / f"centered_face_{index:03d}.png")

print("\nCentering successful.")
print(f"Saved {len(centered)} centered images.")
