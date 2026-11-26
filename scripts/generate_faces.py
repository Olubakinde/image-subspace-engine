import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from image_subspace_engine.generation import (
    interpolate,
    modify_component,
    random_coefficients,
)
from image_subspace_engine.pca import (
    project,
    reconstruct,
)
from image_subspace_engine.pixels import (
    load_grayscale,
    vectorize,
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    default="outputs/reconstruction/face_000_100/model.npz",
)

parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--scale", type=float, default=0.8)
parser.add_argument("--component", type=int, default=1)

parser.add_argument(
    "--first",
    default="data/faces/face_000.png",
)

parser.add_argument(
    "--second",
    default="data/faces/face_150.png",
)

args = parser.parse_args()

OUTPUT_DIR = Path("outputs/generation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load our previously trained mathematical model.

with np.load(args.model, allow_pickle=False) as model:
    mean = model["mean"]
    eigenvalues = model["eigenvalues"]
    components = model["components"]
    image_shape = tuple(model["image_shape"])

print("Loaded mathematical model")
print("Mean:", mean.shape)
print("Components:", components.shape)
print("Eigenvalues:", eigenvalues.shape)

if not 1 <= args.component <= len(eigenvalues):
    raise ValueError("Invalid component number")


def to_pixels(vector):
    return np.clip(
        np.rint(vector.reshape(image_shape)),
        0,
        255,
    ).astype(np.uint8)


def save_image(vector, path):
    pixels = to_pixels(vector)

    image = Image.fromarray(pixels)

    image.save(path)

    return pixels


def save_grid(images, titles, filename, columns):
    rows = (len(images) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 3, rows * 3),
        squeeze=False,
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(
            to_pixels(image),
            cmap="gray",
            vmin=0,
            vmax=255,
        )

        ax.set_title(title)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
    )

    plt.close(fig)


def load_vector(path):
    pixels = load_grayscale(path)

    if pixels.shape != image_shape:
        raise ValueError(f"Expected image shape {image_shape}: {path}")

    return vectorize(pixels)


# ==================================================
# EXPERIMENT 1: RANDOM FACE GENERATION
# ==================================================

print("\nGenerating 16 new faces...")

samples = random_coefficients(
    eigenvalues,
    count=16,
    scale=args.scale,
    seed=args.seed,
)

generated_faces = []

random_dir = OUTPUT_DIR / "random"
random_dir.mkdir(exist_ok=True)

for index, coefficients in enumerate(samples):
    generated = reconstruct(
        coefficients,
        mean,
        components,
    )

    generated_faces.append(generated)

    save_image(
        generated,
        random_dir / f"face_{index + 1:02d}.png",
    )

np.save(
    random_dir / "coefficients.npy",
    samples,
)

np.save(
    random_dir / "generated_vectors.npy",
    np.stack(generated_faces),
)

save_grid(
    generated_faces,
    [f"Generated face {i + 1}" for i in range(len(generated_faces))],
    "generated_faces.png",
    columns=4,
)


# ==================================================
# EXPERIMENT 2: FACE INTERPOLATION
# ==================================================

print("\nInterpolating between two photographs...")

first = load_vector(args.first)
second = load_vector(args.second)

first_coefficients = project(
    first,
    mean,
    components,
)

second_coefficients = project(
    second,
    mean,
    components,
)

interpolation_faces = []
interpolation_titles = []

interpolation_dir = OUTPUT_DIR / "interpolation"
interpolation_dir.mkdir(exist_ok=True)

for index, t in enumerate(np.linspace(0, 1, 7)):
    coefficients = interpolate(
        first_coefficients,
        second_coefficients,
        t,
    )

    generated = reconstruct(
        coefficients,
        mean,
        components,
    )

    interpolation_faces.append(generated)

    interpolation_titles.append(f"{t * 100:.0f}% toward B")

    save_image(
        generated,
        interpolation_dir / f"step_{index:02d}.png",
    )

save_grid(
    [first] + interpolation_faces + [second],
    ["Original A"] + interpolation_titles + ["Original B"],
    "face_interpolation.png",
    columns=3,
)


# ==================================================
# EXPERIMENT 3: MODIFY AN EXISTING FACE
# ==================================================

print(f"\nModifying component {args.component}...")

component_faces = []

component_index = args.component - 1

strengths = [-2, -1, 0, 1, 2]

manipulation_dir = OUTPUT_DIR / "manipulation"
manipulation_dir.mkdir(exist_ok=True)

for strength in strengths:
    modified = modify_component(
        first_coefficients,
        eigenvalues,
        component=component_index,
        strength=strength,
    )

    generated = reconstruct(
        modified,
        mean,
        components,
    )

    component_faces.append(generated)

    save_image(
        generated,
        manipulation_dir / f"component_{args.component:03d}_{strength:+d}.png",
    )

save_grid(
    component_faces,
    [f"Strength: {s:+d}" for s in strengths],
    f"component_{args.component:03d}_manipulation.png",
    columns=5,
)

print("\nAll generation experiments completed.")
print("Results saved to:", OUTPUT_DIR)
