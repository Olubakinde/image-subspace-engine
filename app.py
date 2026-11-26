from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from image_subspace_engine.codec import to_uint8
from image_subspace_engine.generation import (
    interpolate,
    random_coefficients,
)
from image_subspace_engine.pca import (
    mean_squared_error,
    project,
    reconstruct,
)
from image_subspace_engine.pixels import (
    load_grayscale,
    vectorize,
)

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "outputs/reconstruction/face_000_100/model.npz"

DATA_DIR = ROOT / "data/faces"
OUTPUT_DIR = ROOT / "outputs/studio"
BENCHMARK_PATH = ROOT / "outputs/benchmark/benchmark_results.csv"

st.set_page_config(
    page_title="Image Subspace Engine",
    page_icon="◈",
    layout="wide",
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# MODEL LOADING
# ==========================================


@st.cache_data
def load_model(path, modified_time):
    with np.load(path, allow_pickle=False) as model:
        return (
            model["mean"],
            model["eigenvalues"],
            model["components"],
            tuple(model["image_shape"]),
        )


if not MODEL_PATH.exists():
    st.error("Mathematical model not found.")

    st.code("uv run python scripts/reconstruct_faces.py --components 100")

    st.stop()


mean, eigenvalues, components, image_shape = load_model(
    str(MODEL_PATH),
    MODEL_PATH.stat().st_mtime_ns,
)

component_count = len(eigenvalues)
pixel_count = mean.size

face_paths = sorted(DATA_DIR.glob("*.png"))


# ==========================================
# IMAGE UTILITIES
# ==========================================


def image_pixels(vector):
    return to_uint8(np.asarray(vector).reshape(image_shape))


def show_image(vector, caption="", width=300):
    pixels = image_pixels(vector)

    image = Image.fromarray(pixels)

    image = image.resize(
        (width, width),
        Image.Resampling.NEAREST,
    )

    st.image(image, caption=caption, width=width)


def png_bytes(vector):
    image = Image.fromarray(image_pixels(vector))

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


def export_image(vector, name):
    data = png_bytes(vector)

    first, second = st.columns(2)

    with first:
        st.download_button(
            "Download PNG",
            data=data,
            file_name=f"{name}.png",
            mime="image/png",
            key=f"download_{name}",
        )

    with second:
        if st.button(
            "Save to outputs",
            key=f"save_{name}",
        ):
            path = OUTPUT_DIR / f"{name}.png"

            path.write_bytes(data)

            st.success(f"Saved: {path.name}")


@st.cache_data
def load_face(path):
    pixels = load_grayscale(path)

    if pixels.shape != image_shape:
        raise ValueError("Invalid photograph dimensions")

    return vectorize(pixels)


def eigenface_pixels(component):
    pattern = components[component]

    limit = np.max(np.abs(pattern))

    if limit == 0:
        return np.full(pixel_count, 128)

    return (pattern / limit + 1) * 127.5


def reset_offsets():
    for i in range(component_count):
        st.session_state[f"offset_{i}"] = 0.0


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("Image Subspace Engine")

st.caption(
    "Image synthesis and reconstruction through linear algebra and numerical methods."
)

first, second, third, fourth = st.columns(4)

first.metric("Principal components", component_count)
second.metric("Pixels per image", f"{pixel_count:,}")
third.metric("Local dataset", len(face_paths))
fourth.metric(
    "Resolution",
    f"{image_shape[1]} × {image_shape[0]}",
)

st.divider()

generate_tab, explore_tab, reconstruct_tab, interpolate_tab, benchmark_tab = st.tabs(
    [
        "Generate",
        "Eigenvectors",
        "Reconstruct",
        "Interpolate",
        "Benchmark",
    ]
)


# ==========================================
# TAB 1: FACE GENERATOR
# ==========================================

with generate_tab:
    st.subheader("Generative image space")

    st.latex(r"x = \mu + \sum_{i=1}^{k} a_i v_i")

    left, right = st.columns([1, 1])

    with right:
        mode = st.radio(
            "Starting point",
            ["Average face", "Random face"],
            horizontal=True,
        )

        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2_147_483_647,
            value=42,
            step=1,
        )

        scale = st.slider(
            "Random variation scale",
            0.0,
            2.0,
            0.8,
            0.1,
            disabled=mode == "Average face",
        )

        if mode == "Average face":
            base_coefficients = np.zeros(component_count)
        else:
            base_coefficients = random_coefficients(
                eigenvalues,
                count=1,
                scale=scale,
                seed=int(seed),
            )[0]

        st.button(
            "Reset component adjustments",
            on_click=reset_offsets,
        )

        offsets = np.zeros(component_count)

        # Divide the sliders into groups of ten.
        for start in range(0, component_count, 10):
            end = min(
                start + 10,
                component_count,
            )

            with st.expander(
                f"Components {start + 1}–{end}",
                expanded=start == 0,
            ):
                for i in range(start, end):
                    offsets[i] = st.slider(
                        f"Eigenvector {i + 1}",
                        min_value=-3.0,
                        max_value=3.0,
                        value=0.0,
                        step=0.1,
                        key=f"offset_{i}",
                    )

        coefficients = base_coefficients + offsets * np.sqrt(eigenvalues)

    generated = reconstruct(
        coefficients,
        mean,
        components,
    )

    with left:
        st.markdown("#### Generated image")

        show_image(
            generated,
            caption="Custom PCA synthesis",
            width=400,
        )

        export_image(
            generated,
            "generated_face",
        )

        clipped_percentage = (
            np.count_nonzero((generated < 0) | (generated > 255)) / pixel_count * 100
        )

        st.metric(
            "Pixels outside valid range",
            f"{clipped_percentage:.2f}%",
        )

        st.caption("Out-of-range values are clipped when exporting the image.")

    st.markdown("#### Coefficient representation")

    coefficient_data = pd.DataFrame(
        {
            "Component": np.arange(1, component_count + 1),
            "Coefficient": coefficients,
        }
    )

    st.bar_chart(
        coefficient_data,
        x="Component",
        y="Coefficient",
    )

    st.dataframe(coefficient_data)


# ==========================================
# TAB 2: EIGENVECTOR EXPLORER
# ==========================================

with explore_tab:
    st.subheader("Explore learned patterns")

    selected = st.selectbox(
        "Principal component",
        list(range(component_count)),
        format_func=lambda i: f"Eigenvector {i + 1}",
    )

    strength = st.slider(
        "Pattern strength (standard deviations)",
        -3.0,
        3.0,
        1.0,
        0.1,
    )

    eigenvalue = eigenvalues[selected]
    deviation = np.sqrt(eigenvalue)

    pattern = components[selected]

    modified = mean + strength * deviation * pattern

    first, second, third = st.columns(3)

    with first:
        st.markdown("#### Mean face")
        show_image(mean)

    with second:
        st.markdown("#### Eigenvector")
        show_image(
            eigenface_pixels(selected),
            caption="Signed change pattern",
        )

    with third:
        st.markdown("#### Combined result")
        show_image(modified)

    first, second, third = st.columns(3)

    first.metric(
        "Eigenvalue",
        f"{eigenvalue:,.2f}",
    )

    second.metric(
        "Standard deviation",
        f"{deviation:,.2f}",
    )

    third.metric(
        "Applied coefficient",
        f"{strength * deviation:,.2f}",
    )

    st.latex(r"x = \mu + s\sqrt{\lambda_i}v_i")

    st.caption(
        "White represents positive changes; "
        "black represents negative changes. "
        "The eigenvector image is rescaled for display."
    )

    st.markdown("#### Eigenvalue spectrum")

    spectrum = pd.DataFrame(
        {
            "Component": np.arange(1, component_count + 1),
            "Eigenvalue": eigenvalues,
        }
    )

    st.bar_chart(
        spectrum,
        x="Component",
        y="Eigenvalue",
    )


# ==========================================
# TAB 3: IMAGE RECONSTRUCTION
# ==========================================

with reconstruct_tab:
    st.subheader("Image decomposition and reconstruction")

    uploaded = st.file_uploader(
        "Upload an aligned 64 × 64 face",
        type=["png", "jpg", "jpeg"],
    )

    original = None

    if uploaded is not None:
        try:
            with Image.open(uploaded) as image:
                grayscale = image.convert("L")

                pixels = np.array(
                    grayscale,
                    dtype=np.float64,
                )

            if pixels.shape != image_shape:
                st.warning(
                    f"Expected dimensions: {image_shape}. "
                    "Crop and resize the image first."
                )
            else:
                original = vectorize(pixels)

        except (OSError, ValueError):
            st.error("Unable to read uploaded image.")

    elif face_paths:
        path = st.selectbox(
            "Choose a dataset photograph",
            face_paths,
            format_func=lambda p: p.name,
        )

        original = load_face(str(path))

    retained = st.slider(
        "Number of retained eigenvectors",
        0,
        component_count,
        min(25, component_count),
    )

    if original is not None:
        selected_components = components[:retained]

        coefficients = project(
            original,
            mean,
            selected_components,
        )

        rebuilt = reconstruct(
            coefficients,
            mean,
            selected_components,
        )

        first, second, third = st.columns(3)

        with first:
            st.markdown("#### Original")
            show_image(original)

        with second:
            st.markdown("#### Reconstruction")
            show_image(rebuilt)

        with third:
            st.markdown("#### Absolute error")

            difference = np.abs(original - rebuilt)

            show_image(difference)

        mse = mean_squared_error(
            original,
            image_pixels(rebuilt).flatten(),
        )

        first, second, third = st.columns(3)

        first.metric(
            "Mean squared error",
            f"{mse:.2f}",
        )

        second.metric(
            "Pixel RMSE",
            f"{np.sqrt(mse):.2f}",
        )

        third.metric(
            "Coefficient payload",
            f"{retained * 4} bytes",
        )

        st.caption(
            "Payload assumes float32 coefficients "
            "and excludes the shared model and headers. "
            "Quality is measured after pixel rounding "
            "and clipping."
        )

        export_image(
            rebuilt,
            "reconstructed_face",
        )

        st.markdown("#### Extracted coefficients")

        st.dataframe(
            pd.DataFrame(
                {
                    "Component": np.arange(1, retained + 1),
                    "Coefficient": coefficients,
                }
            )
        )

    else:
        st.info("Choose or upload a compatible photograph.")


# ==========================================
# TAB 4: FACE INTERPOLATION
# ==========================================

with interpolate_tab:
    st.subheader("Navigate between two faces")

    if len(face_paths) >= 2:
        first, second = st.columns(2)

        with first:
            first_path = st.selectbox(
                "Starting photograph",
                face_paths,
                format_func=lambda p: p.name,
                key="first_face",
            )

        with second:
            second_path = st.selectbox(
                "Destination photograph",
                face_paths,
                index=min(150, len(face_paths) - 1),
                format_func=lambda p: p.name,
                key="second_face",
            )

        first_face = load_face(str(first_path))
        second_face = load_face(str(second_path))

        first_coefficients = project(
            first_face,
            mean,
            components,
        )

        second_coefficients = project(
            second_face,
            mean,
            components,
        )

        position = st.slider(
            "Interpolation position",
            0.0,
            1.0,
            0.5,
            0.01,
        )

        blended_coefficients = interpolate(
            first_coefficients,
            second_coefficients,
            position,
        )

        blended = reconstruct(
            blended_coefficients,
            mean,
            components,
        )

        first, middle, last = st.columns(3)

        with first:
            show_image(
                first_face,
                caption="Original A",
            )

        with middle:
            show_image(
                blended,
                caption=f"{position * 100:.0f}% toward B",
            )

        with last:
            show_image(
                second_face,
                caption="Original B",
            )

        st.latex(r"a(t) = (1-t)a_A + ta_B")

        export_image(
            blended,
            "interpolated_face",
        )

        st.caption(
            "Interpolation occurs inside the learned "
            "linear image space. Endpoints are PCA "
            "reconstructions, not exact originals."
        )

    else:
        st.info("At least two local faces are required.")


# ==========================================
# TAB 5: COMPRESSION BENCHMARK
# ==========================================

with benchmark_tab:
    st.subheader("Compression laboratory")

    st.caption("Results from the separate held-out photograph evaluation.")

    if BENCHMARK_PATH.exists():
        results = pd.read_csv(BENCHMARK_PATH)

        st.markdown("#### Reconstruction quality")

        st.line_chart(
            results,
            x="components",
            y="mse",
        )

        st.markdown("#### Storage requirements")

        storage = results[
            [
                "components",
                "model_bytes",
                "coefficient_bytes",
                "total_bytes",
                "original_bytes",
                "original_png_bytes",
            ]
        ].copy()

        for column in storage.columns[1:]:
            storage[column] /= 1024

        st.caption("Storage measured in KiB.")

        st.line_chart(
            storage,
            x="components",
            y=[
                "total_bytes",
                "original_bytes",
                "original_png_bytes",
            ],
        )

        st.markdown("#### Encoding and decoding speed")

        st.line_chart(
            results,
            x="components",
            y=["encode_ms", "decode_ms"],
        )

        st.markdown("#### Complete benchmark results")

        st.dataframe(results)

        st.download_button(
            "Download benchmark CSV",
            data=BENCHMARK_PATH.read_bytes(),
            file_name="benchmark_results.csv",
            mime="text/csv",
        )

    else:
        st.info("Run the compression benchmark first.")

        st.code("uv run python scripts/benchmark_compression.py --components 100")
