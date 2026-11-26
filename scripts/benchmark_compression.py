import argparse
import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from image_subspace_engine.codec import (
    compression_ratio,
    decode,
    encode,
    storage_savings,
    to_uint8,
)
from image_subspace_engine.pca import fit_components
from image_subspace_engine.pixels import (
    load_grayscale,
    vectorize,
)
from image_subspace_engine.statistics import (
    center_vectors,
    mean_vector,
)

parser = argparse.ArgumentParser()

parser.add_argument("--components", type=int, default=100)

parser.add_argument("--seed", type=int, default=42)

args = parser.parse_args()

DATA_DIR = Path("data/faces")
OUTPUT_DIR = Path("outputs/benchmark")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. LOAD OUR DATASET
# ==========================================

paths = sorted(DATA_DIR.glob("*.png"))

if len(paths) < 5:
    raise ValueError("Not enough photographs")

vectors = []

for path in paths:
    pixels = load_grayscale(path)

    if pixels.shape != (64, 64):
        raise ValueError(f"Invalid image: {path}")

    vectors.append(vectorize(pixels))

dataset = np.array(vectors, dtype=np.uint8)

print("Complete dataset:", dataset.shape)


# ==========================================
# 2. SPLIT TRAINING AND TESTING IMAGES
# ==========================================

rng = np.random.default_rng(args.seed)

indices = rng.permutation(len(dataset))

split = int(len(dataset) * 0.8)

training_indices = indices[:split]
testing_indices = indices[split:]

training = dataset[training_indices]
testing = dataset[testing_indices]

print("Training dataset:", training.shape)
print("Testing dataset:", testing.shape)

if not 1 <= args.components <= min(len(training) - 1, training.shape[1]):
    raise ValueError("Invalid component count")

np.savez(
    OUTPUT_DIR / "split_indices.npz",
    training=training_indices,
    testing=testing_indices,
)


# ==========================================
# 3. TRAIN OUR MATHEMATICAL MODEL
# ==========================================

print("\nTraining custom PCA...")

start = perf_counter()

mean = mean_vector(training)

centered = center_vectors(training, mean)

values, components = fit_components(centered, args.components)

training_time = perf_counter() - start

print(f"Training time: {training_time:.4f}s")

np.testing.assert_allclose(
    components @ components.T,
    np.eye(args.components),
    atol=1e-7,
)

# Check the eigenvector equation.
left = (centered.T @ (centered @ components.T)) / (len(training) - 1)

right = components.T * values

relative_errors = np.linalg.norm(left - right, axis=0) / values

if relative_errors.max() > 1e-6:
    raise RuntimeError("Eigenvector verification failed")


# ==========================================
# 4. MEASURE ORIGINAL STORAGE
# ==========================================

original_path = OUTPUT_DIR / "original_pixels.npy"

np.save(original_path, testing)

original_bytes = original_path.stat().st_size

png_bytes = sum(paths[index].stat().st_size for index in testing_indices)

print("\nOriginal storage:")
print("Raw NumPy file:", original_bytes, "bytes")
print("Original PNGs:", png_bytes, "bytes")


# ==========================================
# 5. BENCHMARK DIFFERENT COMPONENT COUNTS
# ==========================================

counts = sorted(
    {k for k in [1, 5, 10, 25, 50, 100, args.components] if k <= args.components}
)

results = []
comparisons = [testing[0].reshape(64, 64)]
titles = ["Unseen original"]

for count in counts:
    selected = components[:count].astype(np.float32)

    stored_mean = mean.astype(np.float32)

    component_dir = OUTPUT_DIR / f"components_{count:03d}"

    component_dir.mkdir(exist_ok=True)

    model_path = component_dir / "model.npz"
    coefficient_path = component_dir / "coefficients.npy"

    # Save everything needed for decoding.
    np.savez(
        model_path,
        mean=stored_mean,
        components=selected,
        image_shape=np.array([64, 64]),
    )

    # Measure encoding time.
    encode_times = []

    for _ in range(5):
        start = perf_counter()

        coefficients = encode(
            testing,
            stored_mean,
            selected,
        )

        encode_times.append(perf_counter() - start)

    np.save(coefficient_path, coefficients)

    # Read our stored files back from disk.
    with np.load(model_path, allow_pickle=False) as model:
        loaded_mean = model["mean"]
        loaded_components = model["components"]

    loaded_coefficients = np.load(
        coefficient_path,
        allow_pickle=False,
    )

    # Measure decoding time.
    decode_times = []

    for _ in range(5):
        start = perf_counter()

        reconstructed = decode(
            loaded_coefficients,
            loaded_mean,
            loaded_components,
        )

        reconstructed = to_uint8(reconstructed)

        decode_times.append(perf_counter() - start)

    # Measure reconstruction quality.
    difference = testing.astype(np.float64) - reconstructed.astype(np.float64)

    mse = float(np.sum(difference**2) / difference.size)

    rmse = float(np.sqrt(mse))

    # Measure actual file sizes.
    model_bytes = model_path.stat().st_size

    coefficient_bytes = coefficient_path.stat().st_size

    total_bytes = model_bytes + coefficient_bytes

    ratio = compression_ratio(original_bytes, total_bytes)

    savings = storage_savings(original_bytes, total_bytes)

    results.append(
        {
            "components": count,
            "mse": mse,
            "rmse": rmse,
            "model_bytes": model_bytes,
            "coefficient_bytes": coefficient_bytes,
            "total_bytes": total_bytes,
            "original_bytes": original_bytes,
            "original_png_bytes": png_bytes,
            "compression_ratio": ratio,
            "storage_savings_percent": savings,
            "encode_ms": np.median(encode_times) * 1000,
            "decode_ms": np.median(decode_times) * 1000,
        }
    )

    print(
        f"Components: {count:3d} | "
        f"MSE: {mse:8.2f} | "
        f"Storage: {total_bytes:9d} bytes | "
        f"Saving: {savings:7.2f}%"
    )

    # Save the reconstructed photographs.
    for index, image in enumerate(reconstructed):
        Image.fromarray(image.reshape(64, 64)).save(
            component_dir / f"face_{index:03d}.png"
        )

    comparisons.append(reconstructed[0].reshape(64, 64))

    titles.append(f"{count} components")


# ==========================================
# 6. SAVE NUMERICAL RESULTS
# ==========================================

with open(
    OUTPUT_DIR / "benchmark_results.csv",
    "w",
    newline="",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0]),
    )

    writer.writeheader()
    writer.writerows(results)


# ==========================================
# 7. VISUALIZE RECONSTRUCTION QUALITY
# ==========================================

fig, axes = plt.subplots(2, 5, figsize=(16, 7))

for ax in axes.flat:
    ax.axis("off")

for ax, image, title in zip(axes.flat, comparisons, titles):
    ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    ax.set_title(title)

fig.suptitle("Reconstruction of an unseen photograph")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "unseen_reconstruction.png",
    dpi=200,
)

plt.close()


# ==========================================
# 8. PLOT QUALITY VS COMPONENT COUNT
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    counts,
    [r["mse"] for r in results],
    marker="o",
)

plt.xlabel("Number of eigenvectors")
plt.ylabel("Mean squared error")
plt.title("Unseen image reconstruction error")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "quality_benchmark.png",
    dpi=200,
)

plt.close()


# ==========================================
# 9. PLOT ACTUAL STORAGE REQUIREMENTS
# ==========================================

plt.figure(figsize=(10, 6))

model_sizes = np.array([r["model_bytes"] for r in results]) / 1024

coefficient_sizes = np.array([r["coefficient_bytes"] for r in results]) / 1024

positions = np.arange(len(counts))

plt.bar(
    positions,
    model_sizes,
    label="Shared mathematical model",
)

plt.bar(
    positions,
    coefficient_sizes,
    bottom=model_sizes,
    label="Image coefficients",
)

plt.axhline(
    original_bytes / 1024,
    linestyle="--",
    label="Original raw storage",
)

plt.axhline(
    png_bytes / 1024,
    linestyle=":",
    label="Original PNG storage",
)

plt.xticks(positions, counts)
plt.xlabel("Number of eigenvectors")
plt.ylabel("Storage (KiB)")
plt.title("Actual compression storage requirements")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "storage_benchmark.png",
    dpi=200,
)

plt.close()


# ==========================================
# 10. PLOT ENCODING AND DECODING SPEED
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    counts,
    [r["encode_ms"] for r in results],
    marker="o",
    label="Encoding",
)

plt.plot(
    counts,
    [r["decode_ms"] for r in results],
    marker="o",
    label="Decoding",
)

plt.xlabel("Number of eigenvectors")
plt.ylabel("Time (milliseconds)")
plt.title("Compression and reconstruction speed")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "speed_benchmark.png",
    dpi=200,
)

plt.close()

print("\nBenchmark completed successfully.")
print("Results saved to:", OUTPUT_DIR)
