from pathlib import Path

import numpy as np
from PIL import Image

from image_subspace_engine.pixels import (
    load_grayscale,
    vectorize,
)
from image_subspace_engine.statistics import mean_vector


DATA_DIR = Path("data/faces")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

paths = sorted(DATA_DIR.glob("*.png"))

if not paths:
    raise ValueError("No face images found")

vectors = []
image_shape = None

# Load every photograph
for path in paths:
    pixels = load_grayscale(path)

    if image_shape is None:
        image_shape = pixels.shape

    if pixels.shape != image_shape:
        raise ValueError(f"Invalid image dimensions: {path}")

    vector = vectorize(pixels)
    vectors.append(vector)

# Build our dataset matrix
dataset = np.array(vectors, dtype=np.float64)

print("Number of images:", len(paths))
print("Image dimensions:", image_shape)
print("Dataset dimensions:", dataset.shape)

# Calculate the average using our own algorithm
mean = mean_vector(dataset)

print("\nMean vector dimensions:", mean.shape)
print("First 20 values:")
print(mean[:20])

# Convert the vector back into a matrix
mean_pixels = mean.reshape(image_shape)

# Save the full-precision mathematical result
np.save(OUTPUT_DIR / "mean_vector.npy", mean)

np.savetxt(
    OUTPUT_DIR / "mean_vector.txt",
    mean,
    fmt="%.6f",
)

np.savetxt(
    OUTPUT_DIR / "mean_matrix.txt",
    mean_pixels,
    fmt="%.6f",
)

# Convert to a displayable grayscale image
display_pixels = np.clip(np.rint(mean_pixels), 0, 255).astype(np.uint8)

mean_image = Image.fromarray(display_pixels)

mean_image.save(OUTPUT_DIR / "mean_face.png")

# Save an enlarged version for easier viewing
mean_image.resize(
    (512, 512),
    Image.Resampling.NEAREST,
).save(OUTPUT_DIR / "mean_face_large.png")

print("\nAverage face generated successfully.")
