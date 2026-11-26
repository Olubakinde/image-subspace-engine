from pathlib import Path

import numpy as np
from PIL import Image


def load_grayscale(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        grayscale = image.convert("L")
        return np.array(grayscale, dtype=np.float64)


def vectorize(pixels: np.ndarray) -> np.ndarray:
    return pixels.flatten()
