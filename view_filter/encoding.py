"""Stage 2: embed images with a self-supervised encoder and cluster them.

Header fields do not reliably identify a view. This stage looks at the images
instead: it embeds each one with a frozen self-supervised vision encoder
(DINOv2 by default), clusters the embeddings, and writes a contact sheet per
cluster. A human looks at the sheets and decides which clusters to keep.

The decision is not automated, and should not be. Clusters group images by
appearance, which correlates with view but also with vendor, exposure and
collimation. Only someone looking at the images can say which clusters hold
usable frontal films.

Cluster indices mean nothing across fits
----------------------------------------
``KMeans`` numbers its clusters arbitrarily. Index 4 in one fit has no
relationship to index 4 in another, even on the same data with a different
seed. So:

* a keep list is only valid for the centroids it was reviewed against;
* re-review after any refit;
* re-review if the image population changes, because a cluster can keep its
  index and change its contents.

:func:`assign_clusters` exists so new images can be mapped onto *existing*
centroids without refitting, which is the only way to extend a cohort while
keeping an earlier keep list meaningful.

Preprocessing here is not the general-purpose pipeline
------------------------------------------------------
Images here get both border crops and no CLAHE, which is what the encoder was
run with. A path that has to replay the geometry onto an annotation mask
wants the opposite, the first crop only and CLAHE applied, so the two are
deliberately not the same. Both call the same helpers in
:mod:`preprocessing`, so neither can drift from the other.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np

from preprocessing.pipeline import (
    PreprocessSettings,
    _apply_box,
    preprocess_to_crop1,
    second_border_box,
)

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "assign_clusters",
    "contact_sheet",
    "embed_array",
    "encoder_input",
    "fit_clusters",
    "load_centroids",
    "load_encoder",
    "save_centroids",
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Image -> encoder input
# ---------------------------------------------------------------------------
def encoder_input(
    source: Any,
    reference_hist: np.ndarray,
    *,
    image_size: int,
    settings: PreprocessSettings,
    encoder_input_size: int = 518,
    photometric: str | None = None,
    return_display: bool = False,
):
    """Prepare one image for the encoder.

    Returns a ``(3, S, S)`` float32 array, ImageNet-normalised, where ``S`` is
    ``encoder_input_size``. With ``return_display=True`` also returns the
    single-channel ``image_size`` version, which is what contact sheets show.

    ``image_size`` is required: it decides how much detail survives into the
    embedding, so it changes what the clusters separate and therefore which
    keep list is valid.

    ``encoder_input_size`` is fixed by the encoder rather than chosen. It must
    be a multiple of the patch size, 14 for DINOv2 ViT-S/14, and 518 is that
    model's published input size.
    """
    image, _, _ = preprocess_to_crop1(
        source, reference_hist, photometric, settings=settings
    )
    image = _apply_box(image, second_border_box(image))

    display = cv2.resize(
        image.astype(np.uint8),
        (int(image_size), int(image_size)),
        interpolation=cv2.INTER_LINEAR,
    )
    resized = cv2.resize(
        display,
        (int(encoder_input_size), int(encoder_input_size)),
        interpolation=cv2.INTER_LINEAR,
    )

    rgb = np.stack([resized] * 3, axis=2).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)

    return (tensor, display) if return_display else tensor


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------
def load_encoder(name: str = "dinov2_vits14", device: str = "cpu"):
    """Load a frozen DINOv2 encoder from torch.hub.

    **This downloads weights the first time it is called.** It is the only part
    of the toolkit that touches the network. The tests never call it: they pass
    their own callable to :func:`embed_array` instead, so the suite runs
    offline.

    Set ``TORCH_HOME`` to control where weights are cached.
    """
    import torch

    model = torch.hub.load("facebookresearch/dinov2", name)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def embed_array(
    batch: np.ndarray,
    encoder: Any,
    *,
    batch_size: int,
    device: str = "cpu",
) -> np.ndarray:
    """Embed a stack of prepared inputs.

    ``batch`` is ``(N, 3, S, S)``. ``encoder`` is anything callable on a torch
    tensor returning ``(B, D)`` - a real DINOv2 model, or a stub in tests.
    Returns ``(N, D)`` float32.

    ``batch_size`` is a property of the machine, not of the method, so it is
    stated rather than defaulted.
    """
    import torch

    batch = np.asarray(batch, dtype=np.float32)
    if batch.ndim != 4 or batch.shape[1] != 3:
        raise ValueError(f"expected (N, 3, S, S), got {batch.shape}")

    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(batch), batch_size):
            chunk = torch.from_numpy(batch[start : start + batch_size]).to(device)
            result = encoder(chunk)
            if hasattr(result, "detach"):
                result = result.detach().cpu().numpy()
            outputs.append(np.asarray(result, dtype=np.float32))

    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), np.float32)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
def fit_clusters(
    embeddings: np.ndarray, *, n_clusters: int, seed: int = 42
) -> np.ndarray:
    """Fit k-means and return the ``(n_clusters, D)`` centroids.

    ``n_clusters`` is required. It decides how finely the image population is
    split, so it decides what a keep list can express: too few and one cluster
    holds both usable and unusable views, too many and the review is long.
    Fit it, look at the contact sheets, and change it if the groups do not
    separate what you need to separate.

    Embeddings are **not** scaled before fitting, so that
    :func:`assign_clusters` (nearest centroid by Euclidean distance) is exactly
    equivalent to ``KMeans.predict``. Scaling here and not there would make
    assignment silently disagree with the fit.
    """
    from sklearn.cluster import KMeans

    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2:
        raise ValueError(f"expected (N, D) embeddings, got {embeddings.shape}")
    if len(embeddings) < n_clusters:
        raise ValueError(
            f"{len(embeddings)} embeddings cannot be split into {n_clusters} clusters"
        )

    kmeans = KMeans(n_clusters=int(n_clusters), random_state=int(seed), n_init=10)
    kmeans.fit(embeddings)
    return kmeans.cluster_centers_.astype(np.float32)


def assign_clusters(embeddings: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Nearest centroid for each embedding, by Euclidean distance.

    Equivalent to ``KMeans.predict`` for centroids fitted on unscaled
    embeddings. Use this to place new images into an existing clustering rather
    than refitting, which would renumber everything and invalidate the keep
    list.
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)
    centroids = np.asarray(centroids, dtype=np.float32)
    if embeddings.ndim != 2 or centroids.ndim != 2:
        raise ValueError("embeddings and centroids must both be 2D")
    if embeddings.shape[1] != centroids.shape[1]:
        raise ValueError(
            f"embedding width {embeddings.shape[1]} does not match centroid width "
            f"{centroids.shape[1]}; these come from different encoders"
        )

    # (N, K) squared distances without forming an (N, K, D) intermediate.
    distances = (
        (embeddings**2).sum(axis=1, keepdims=True)
        - 2.0 * embeddings @ centroids.T
        + (centroids**2).sum(axis=1)[None, :]
    )
    return np.argmin(distances, axis=1).astype(np.int32)


def save_centroids(
    centroids: np.ndarray,
    path: str | os.PathLike,
    *,
    encoder_name: str = "",
    n_clusters: int | None = None,
    seed: int | None = None,
) -> Path:
    """Save centroids with the provenance needed to tell them apart later.

    The encoder name is recorded because centroids are only meaningful with the
    encoder that produced them, and nothing about the array itself says which
    that was.
    """
    centroids = np.asarray(centroids, dtype=np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        centroids=centroids,
        encoder_name=np.array(encoder_name),
        n_clusters=np.array(
            int(n_clusters if n_clusters is not None else len(centroids))
        ),
        seed=np.array(int(seed) if seed is not None else -1),
    )
    return path if path.suffix else path.with_suffix(".npz")


def load_centroids(path: str | os.PathLike) -> tuple[np.ndarray, dict]:
    """Load centroids and their provenance. Returns ``(centroids, metadata)``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"no centroids at '{path}'. None are shipped with this repository: "
            "they are fitted from your own images, and cluster indices from "
            "another fit are meaningless. Fit them with view_filter.fit_clusters."
        )
    with np.load(path, allow_pickle=False) as data:
        centroids = data["centroids"].astype(np.float32)
        metadata = {
            "encoder_name": str(data["encoder_name"]) if "encoder_name" in data else "",
            "n_clusters": int(data["n_clusters"]) if "n_clusters" in data else len(centroids),
            "seed": int(data["seed"]) if "seed" in data else -1,
        }
    return centroids, metadata


# ---------------------------------------------------------------------------
# Review
# ---------------------------------------------------------------------------
def contact_sheet(
    images: Sequence[np.ndarray],
    path: str | os.PathLike,
    columns: int = 5,
    tile: int = 192,
) -> Path:
    """Write a grid of images as one PNG, for reviewing a cluster.

    Written with cv2 rather than matplotlib so there is no figure state and no
    display backend to configure on a headless machine.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not images:
        cv2.imwrite(str(path), np.zeros((tile, tile), np.uint8))
        return path

    tiles = [
        cv2.resize(np.asarray(im).astype(np.uint8), (tile, tile),
                   interpolation=cv2.INTER_AREA)
        for im in images
    ]
    columns = max(1, int(columns))
    rows = (len(tiles) + columns - 1) // columns
    sheet = np.zeros((rows * tile, columns * tile), dtype=np.uint8)
    for index, image in enumerate(tiles):
        r, c = divmod(index, columns)
        sheet[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile] = image

    cv2.imwrite(str(path), sheet)
    return path
