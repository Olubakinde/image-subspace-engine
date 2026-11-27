# Image Subspace Engine

An image generation, reconstruction and compression engine built from scratch using linear algebra.

I built this project to explore the practical applications of eigenvalues, eigenvectors and vector spaces in image processing. The engine learns patterns from 400 photographs and uses them to generate new faces, reconstruct images and interpolate between photographs.

The eigensolver and PCA algorithms are implemented directly using NumPy rather than existing machine learning implementations.

[Live Demo](https://olubakinde-image-subspace-engine-app-6jqmtg.streamlit.app/)

## Getting started

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Olubakinde/image-subspace-engine.git
cd image-subspace-engine
uv sync --locked
uv run streamlit run app.py
```

Open `http://localhost:8501`.

The trained model is included in the repository. To access the original photographs and use face interpolation, download the dataset:

```bash
uv run python scripts/download_faces.py
```

## How it works

Each photograph is represented as a vector of 4,096 pixel values. The engine centers the dataset, calculates covariance and discovers principal components using power iteration and orthogonalization.

To reduce computational overhead, eigenvectors are calculated using a 400 × 400 Gram matrix instead of the full 4,096 × 4,096 covariance matrix.

Images are reconstructed through linear combinations of the learned eigenvectors.

$$
\hat{x} = \mu + \sum_{i=1}^{k} a_i v_i
$$

By changing the coefficients, the engine can generate new images without neural networks or external generation APIs.

## Reproduce the experiments

Run these commands in order to reproduce the entire mathematical pipeline.

```bash
uv run python scripts/download_faces.py
uv run python scripts/inspect_face.py
uv run python scripts/generate_mean_face.py
uv run python scripts/center_faces.py
uv run python scripts/analyze_covariance.py
uv run python scripts/generate_eigenfaces.py
uv run python scripts/reconstruct_faces.py --components 100
uv run python scripts/generate_faces.py
uv run python scripts/benchmark_compression.py --components 100
```

All generated images, models and experimental results are saved in `outputs/`.

To update the application with the newly generated model:

```bash
cp outputs/reconstruction/face_000_100/model.npz assets/model.npz
cp outputs/benchmark/benchmark_results.csv assets/benchmark_results.csv
```

## Experiments

Generate different faces:

```bash
uv run python scripts/generate_faces.py --seed 2026
```

Adjust generation strength:

```bash
uv run python scripts/generate_faces.py --scale 0.5
```

Explore an individual eigenvector:

```bash
uv run python scripts/generate_faces.py --component 5
```

Reconstruct a different photograph:

```bash
uv run python scripts/reconstruct_faces.py --image data/faces/face_150.png --components 50
```

Interpolate between photographs:

```bash
uv run python scripts/generate_faces.py --first data/faces/face_010.png --second data/faces/face_200.png
```

## Results

Using 100 principal components reduces each photograph from 4,096 pixel values to 100 coefficients.

The compression benchmark was conducted on 80 photographs excluded from training. Increasing the number of components from 1 to 100 reduced the mean squared reconstruction error from 960.03 to 181.55.

Although dimensionality is reduced by 97.56%, actual storage savings depend on the size of the shared model and the number of images being encoded.

Full results are available in [benchmark_results.csv](assets/benchmark_results.csv).

## Testing

```bash
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```

NumPy reference implementations are used in selected tests to verify the numerical correctness of the custom algorithms.

## Limitations

The engine is trained on aligned 64 × 64 grayscale faces. It is not designed for general image generation. Individual eigenvectors may represent multiple visual features, and randomly generated coefficients can produce unrealistic images.

The benchmark evaluates unseen photographs, not necessarily unseen individuals.

## Dataset

[Olivetti Faces](https://scikit-learn.org/stable/datasets/real_world.html#olivetti-faces-dataset), consisting of 400 photographs of 40 individuals, originally collected by AT&T Laboratories Cambridge.