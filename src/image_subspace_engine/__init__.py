import argparse

from .pixels import load_grayscale, vectorize


def main() -> None:
    parser = argparse.ArgumentParser(description="Image Subspace Engine")

    parser.add_argument("image", help="Path to an image file")
    args = parser.parse_args()

    pixels = load_grayscale(args.image)
    vector = vectorize(pixels)

    print("Pixel matrix:")
    print(pixels)

    print("\nMatrix shape:", pixels.shape)

    print("\nPixel vector:")
    print(vector)

    print("\nVector shape:", vector.shape)
    print("Number of pixels:", vector.size)
