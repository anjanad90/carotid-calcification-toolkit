"""The reference histogram: fitting it, saving it, loading it.

Histogram matching maps each image onto a common intensity distribution, so
that films from different vendors, exposures and processing chains arrive at
the model looking comparable. That target distribution is the "reference
histogram": 256 bins over the 0-255 range.

No reference histogram ships with this repository. It is a fitted artefact,
derived from a particular set of patient images, and it is specific to them.
Fit your own with :func:`fit_reference_histogram` and record where it went in
``paths.reference_histogram``.

The one rule that matters
-------------------------
Use the *same* reference at training time and at inference time. Which images
you fit it from matters much less than that it never changes underneath a
trained model: swapping it shifts every input distribution and silently
degrades a model that was trained against the old one. If you refit, retrain.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "fit_reference_histogram",
    "load_reference_histogram",
    "save_reference_histogram",
]

N_BINS = 256


def _normalised_histogram(image: np.ndarray) -> np.ndarray:
    """256-bin histogram of one image, scaled to 0-255 first, summing to 1."""
    image = np.asarray(image).astype(np.float32)
    spread = float(image.max() - image.min())
    scaled = (image - image.min()) / (spread + 1e-5) * 255.0
    hist, _ = np.histogram(scaled.flatten(), bins=N_BINS, range=(0, N_BINS))
    total = hist.sum()
    if total == 0:
        raise ValueError("image produced an empty histogram")
    return hist.astype(np.float64) / float(total)


def fit_reference_histogram(
    images: Iterable[Any],
    photometric_key: str = "PhotometricInterpretation",
) -> np.ndarray:
    """Average the per-image intensity histogram over ``images``.

    ``images`` may be pydicom datasets or 2D arrays, in any mix. Each image is
    normalised to 0-255 and inverted first if it is MONOCHROME1, matching what
    the pipeline does before matching, so the reference is in the same space as
    the images that will be mapped onto it.

    Averaging over many images rather than picking one gives a target that is
    not shaped by a single film's exposure. Anywhere from a few dozen upward is
    reasonable; the result stabilises quickly.

    Returns a 256-element array summing to 1.
    """
    accumulated = np.zeros(N_BINS, dtype=np.float64)
    count = 0

    for item in images:
        if hasattr(item, "pixel_array"):
            array = item.pixel_array.astype(np.float32)
            if getattr(item, photometric_key, None) == "MONOCHROME1":
                array = array.max() - array
        else:
            array = np.asarray(item).astype(np.float32)
        if array.ndim != 2:
            raise ValueError(f"expected 2D images, got shape {array.shape}")
        accumulated += _normalised_histogram(array)
        count += 1

    if count == 0:
        raise ValueError("no images supplied; cannot fit a reference histogram")

    return accumulated / float(count)


def save_reference_histogram(hist: np.ndarray, path: str | os.PathLike) -> Path:
    """Write a fitted histogram to ``path`` as .npy. Parent directories are created."""
    hist = np.asarray(hist, dtype=np.float64)
    if hist.shape != (N_BINS,):
        raise ValueError(f"expected shape ({N_BINS},), got {hist.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, hist)
    return path


def load_reference_histogram(path: str | os.PathLike) -> np.ndarray:
    """Load a fitted histogram, checking its shape.

    Raises a message that names the fitting function rather than just reporting
    a missing file, because "no such file" is the expected first experience for
    anyone who has cloned this repository and not yet fitted one.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"no reference histogram at '{path}'. None is shipped with this "
            "repository: it is fitted from your own images. Build one with "
            "preprocessing.fit_reference_histogram and save it with "
            "save_reference_histogram, then set paths.reference_histogram."
        )
    hist = np.load(path)
    if hist.shape != (N_BINS,):
        raise ValueError(
            f"'{path}' holds shape {hist.shape}, expected ({N_BINS},)"
        )
    if hist.sum() <= 0:
        raise ValueError(f"'{path}' sums to zero and carries no distribution")
    return hist.astype(np.float64)
