from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_olivetti_faces

# Download the dataset
dataset = fetch_olivetti_faces(data_home="data/cache")

# Create the directory for our photographs
output_dir = Path("data/faces")
output_dir.mkdir(parents=True, exist_ok=True)

# Convert every photograph into a PNG file
for index, pixels in enumerate(dataset.images):
    pixels = np.rint(pixels * 255).astype(np.uint8)

    image = Image.fromarray(pixels)
    image.save(output_dir / f"face_{index:03d}.png")

print("Total images:", len(dataset.images))
print("Dataset shape:", dataset.images.shape)
print("Images saved successfully!")
