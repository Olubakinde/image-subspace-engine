from pathlib import Path

import numpy as np
from PIL import Image

from image_subspace_engine.pixels import (
    load_grayscale,
    vectorize,
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load the photograph
pixels = load_grayscale("data/faces/face_000.png")

# Convert the matrix into a vector
vector = vectorize(pixels)

# Print every numerical value
np.set_printoptions(threshold=np.inf)

print("PIXEL MATRIX")
print(pixels)

print("\nPIXEL VECTOR")
print(vector)

print("\nMatrix shape:", pixels.shape)
print("Vector shape:", vector.shape)

# Save the numerical representations
np.savetxt(
    OUTPUT_DIR / "pixel_matrix.txt",
    pixels,
    fmt="%.0f",
)

np.savetxt(
    OUTPUT_DIR / "pixel_vector.txt",
    vector,
    fmt="%.0f",
)

# Turn the vector back into a matrix
reconstructed = vector.reshape(pixels.shape)

# Turn the matrix back into an image
image = Image.fromarray(reconstructed.astype(np.uint8))

image.save(OUTPUT_DIR / "reconstructed_face.png")

# Verify that no information was lost
assert np.array_equal(pixels, reconstructed)

print("\nReconstruction successful.")
print("All output files saved.")

# Brighten the photograph
brightened = np.clip(pixels + 50, 0, 255)

Image.fromarray(brightened.astype(np.uint8)).save(OUTPUT_DIR / "brightened_face.png")

# Darken the photograph
darkened = np.clip(pixels - 50, 0, 255)

Image.fromarray(darkened.astype(np.uint8)).save(OUTPUT_DIR / "darkened_face.png")

# Invert the photograph
inverted = 255 - pixels

Image.fromarray(inverted.astype(np.uint8)).save(OUTPUT_DIR / "inverted_face.png")
