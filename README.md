# Image Subspace Engine

An image processing and generation engine built from first principles using linear algebra and numerical methods.

The project explores how eigenvalues, eigenvectors, covariance matrices and vector projections can be used to discover patterns in images and reconstruct or generate new images.

The core mathematical algorithms are implemented from scratch rather than relying on existing PCA or machine learning implementations.

## Development

The project is currently under active development.

## Setup

```bash
uv sync
```

## Usage

```bash
uv run image-subspace-engine path/to/image.png
```

## Testing

```bash
uv run pytest
```

## Technologies

Python, NumPy, Pillow, pytest and Ruff.