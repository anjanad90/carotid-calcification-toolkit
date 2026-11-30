"""The preprocessing pipeline, with its geometry recorded for replay on masks.

Order of operations::

    photometric fix -> normalise to 0-255 -> histogram match
      -> border crop 1 -> [optional border crop 2] -> percentile clip
      -> CLAHE -> resize

The intensity steps (photometric fix, normalise, histogram match, clip, CLAHE)
apply to images only. The geometric steps (the crops and the resize) are
recorded in a :class:`TransformParams` so that
:func:`apply_geometry_to_mask` can replay exactly those on an annotation
drawn in original image coordinates.

Why the separation is necessary
-------------------------------
Both crops derive their boxes from the image's own intensities. Running a mask
through the same function would recompute the boxes from the *mask's* pixel
values and misalign the result. The mask must therefore be cropped using the
boxes computed from the image, which is what the recorded parameters carry.

A warning about the second border crop
--------------------------------------
``second_border_pass`` defaults to ``False``. A tighter crop is unsafe on
this anatomy: carotid calcifications sit at the collimated field margin,
exactly where a border trim cuts, so a crop tight enough to remove the wasted
border can remove real lesions with it. Enabling it on your own data is
reasonable only after checking it against your own annotations; an unchecked
tighter crop fails silently, by deleting findings rather than by raising.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy import ndimage

__all__ = [
    "PreprocessSettings",
    "TransformParams",
    "apply_geometry_to_mask",
    "preprocess_image",
    "preprocess_pair",
    "preprocess_to_crop1",
    "second_border_box",
]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PreprocessSettings:
    """The tunable parts of the pipeline, all of them required.

    None of these carries a default. Every value here changes what reaches the
    model, and a value carried over from another image population is silent
    rather than wrong: the output still looks like a radiograph. Build this
    from your config with :meth:`from_config`, or state the numbers in the
    call and record where they came from.

    ``second_border_pass`` is the exception, and defaults to ``False`` because
    off is the safe state rather than a tuned value - see the module docstring.
    """

    clip_percentiles: Tuple[float, float]
    clahe_clip_limit: float
    clahe_tile_grid: Tuple[int, int]
    border_removal_threshold_pct: float
    second_border_pass: bool = False

    @classmethod
    def from_config(cls, cfg: Any) -> "PreprocessSettings":
        """Build from a :class:`toolkit.config.Config`. No field falls back.

        Accepts either the whole config or its ``preprocessing`` section. A
        missing or null field raises, naming the key.
        """
        prefix = "" if "clip_percentiles" in cfg else "preprocessing."

        def need(key: str) -> Any:
            return cfg.require(f"{prefix}{key}")

        lo_hi = need("clip_percentiles")
        tile = need("clahe_tile_grid")
        return cls(
            clip_percentiles=(float(lo_hi[0]), float(lo_hi[1])),
            clahe_clip_limit=float(need("clahe_clip_limit")),
            clahe_tile_grid=(int(tile[0]), int(tile[1])),
            border_removal_threshold_pct=float(need("border_removal_threshold_pct")),
            second_border_pass=bool(cfg.get(f"{prefix}second_border_pass") or False),
        )


@dataclass
class TransformParams:
    """The geometry applied to an image, replayable on a mask.

    All boxes are inclusive-exclusive slices: ``img[rmin:rmax, cmin:cmax]``.

    ``crop1_box`` is in ORIGINAL image coordinates and is ``None`` if the crop
    was skipped. ``crop2_box`` is in the frame AFTER crop 1, not in original
    coordinates: the crops are sequential, and replaying them in the wrong
    frame misaligns the mask without raising.
    """

    orig_shape: Tuple[int, int]
    crop1_box: Optional[Tuple[int, int, int, int]]
    shape_after_crop1: Tuple[int, int]
    crop2_box: Optional[Tuple[int, int, int, int]]
    shape_before_resize: Tuple[int, int]
    out_size: Tuple[int, int]

    def total_scale(self) -> Tuple[float, float]:
        """(row_scale, col_scale) from the pre-resize frame to the output."""
        out_w, out_h = self.out_size
        h_before, w_before = self.shape_before_resize
        return out_h / h_before, out_w / w_before


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _apply_box(
    arr: np.ndarray, box: Optional[Tuple[int, int, int, int]]
) -> np.ndarray:
    if box is None:
        return arr
    rmin, rmax, cmin, cmax = box
    return arr[rmin:rmax, cmin:cmax]


def _read_pixels(
    source: Any, photometric: Optional[str]
) -> Tuple[np.ndarray, Optional[str]]:
    """Pixel array and photometric interpretation, from a DICOM or an array."""
    if hasattr(source, "pixel_array"):
        return (
            source.pixel_array.astype(np.float32),
            getattr(source, "PhotometricInterpretation", None),
        )
    array = np.asarray(source).astype(np.float32)
    if array.ndim != 2:
        raise ValueError(f"expected a 2D image, got shape {array.shape}")
    return array, photometric


def _match_histogram(image: np.ndarray, reference_hist: np.ndarray) -> np.ndarray:
    """Map ``image`` so its CDF approximates the reference's, via a 256-entry LUT."""
    reference_hist = np.asarray(reference_hist, dtype=np.float64)
    if reference_hist.shape != (256,):
        raise ValueError(
            f"reference histogram must have shape (256,), got {reference_hist.shape}"
        )
    if reference_hist.sum() <= 0:
        raise ValueError("reference histogram sums to zero; it carries no distribution")

    src_hist, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))
    src_cdf = np.cumsum(src_hist).astype(np.float64)
    src_cdf /= src_cdf[-1]
    ref_cdf = np.cumsum(reference_hist)
    ref_cdf /= ref_cdf[-1]

    # For each source level, the reference level whose CDF is nearest.
    lut = np.argmin(np.abs(ref_cdf[None, :] - src_cdf[:, None]), axis=1).astype(np.uint8)
    return lut[image]


def _content_box(
    mask: np.ndarray, shape: Tuple[int, int], pad_fraction: float
) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box of ``mask``, inset by ``pad_fraction`` of its own extent.

    The inset is deliberate: the detected content edge sits just inside the
    collimator, and trimming a little further removes the bright rim. Returns
    ``None`` when the mask is empty, which leaves the image uncropped rather
    than cropping it to nothing.
    """
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return None
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    height, width = shape
    pad_h = int((rmax - rmin) * pad_fraction)
    pad_w = int((cmax - cmin) * pad_fraction)
    r0 = min(rmin + pad_h, height - 1)
    r1 = max(rmax - pad_h, 0) + 1
    c0 = min(cmin + pad_w, width - 1)
    c1 = max(cmax - pad_w, 0) + 1
    return int(r0), int(r1), int(c0), int(c1)


def second_border_box(
    image: np.ndarray, threshold_pct: float = 15.0
) -> Optional[Tuple[int, int, int, int]]:
    """Box for the tighter second border crop, in the post-crop-1 frame.

    Otsu plus a fixed floor, closed, then the largest connected component. Read
    the warning in the module docstring before using this: on cervical spine
    films a crop this tight removes lesions that sit at the collimated margin.

    Exposed separately because the appearance-embedding path in
    :mod:`view_filter` applies both crops. A path that replays the geometry
    onto an annotation mask should apply only the first, since the second is
    the one that can cut a lesion off. Two callers, one copy of the maths.
    """
    _, otsu = cv2.threshold(
        image.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    content = otsu.astype(bool) & (image > max(10, image.max() * 0.15))
    content = ndimage.binary_closing(content, structure=np.ones((15, 15)), iterations=2)
    labelled, count = ndimage.label(content)
    if count > 0:
        sizes = ndimage.sum(content, labelled, range(1, count + 1))
        content = labelled == (int(np.argmax(sizes)) + 1)
    return _content_box(content, image.shape, pad_fraction=0.10)


# ---------------------------------------------------------------------------
# Intensity + first crop (the shared prefix)
# ---------------------------------------------------------------------------
def preprocess_to_crop1(
    source: Any,
    reference_hist: np.ndarray,
    photometric: Optional[str] = None,
    *,
    settings: PreprocessSettings,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], Tuple[int, int]]:
    """Run the intensity steps and the first border crop, then stop.

    Returns ``(image, crop1_box, orig_shape)``. This is the exact prefix that
    :func:`preprocess_image` runs, exposed separately so that callers which
    disable the second crop can stop here instead of running the whole pipeline
    and discarding the result. Keeping one copy of the intensity maths is the
    point: two copies drift.
    """
    image, pm = _read_pixels(source, photometric)
    orig_shape = tuple(int(v) for v in image.shape)

    # MONOCHROME1 means high value = dark. Invert so bone is bright.
    if pm == "MONOCHROME1":
        image = image.max() - image

    spread = image.max() - image.min()
    image = ((image - image.min()) / (spread + 1e-5) * 255).astype(np.uint8)
    image = _match_histogram(image, reference_hist)

    threshold = image.max() * (settings.border_removal_threshold_pct / 100.0)
    content = image > threshold
    content = ndimage.binary_closing(content, structure=np.ones((9, 9)))
    crop1_box = _content_box(content, image.shape, pad_fraction=0.05)
    image = _apply_box(image, crop1_box)

    return image, crop1_box, orig_shape


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def preprocess_image(
    source: Any,
    reference_hist: np.ndarray,
    photometric: Optional[str] = None,
    *,
    out_size: Tuple[int, int],
    settings: PreprocessSettings,
) -> Tuple[np.ndarray, TransformParams]:
    """Preprocess an image and return it with the geometry that was applied.

    Parameters
    ----------
    source
        A pydicom dataset, or a 2D array (then pass ``photometric`` yourself).
    reference_hist
        256-bin reference histogram. See :mod:`preprocessing.reference`.
    out_size
        ``(width, height)`` of the result. Required: the size the model sees
        is a decision, and the mask has to be resized to match it.
    settings
        Pipeline knobs. Required, and none of them has a default.
    """
    image, crop1_box, orig_shape = preprocess_to_crop1(
        source, reference_hist, photometric, settings=settings
    )
    shape_after_crop1 = tuple(int(v) for v in image.shape)

    crop2_box = None
    if settings.second_border_pass:
        crop2_box = second_border_box(image)
        image = _apply_box(image, crop2_box)

    shape_before_resize = tuple(int(v) for v in image.shape)

    lo, hi = np.percentile(image, settings.clip_percentiles)
    image = np.clip(image, lo, hi)
    image = ((image - lo) / (hi - lo + 1e-5) * 255).astype(np.uint8)
    image = cv2.createCLAHE(
        clipLimit=settings.clahe_clip_limit,
        tileGridSize=tuple(settings.clahe_tile_grid),
    ).apply(image)

    image = cv2.resize(image, tuple(out_size), interpolation=cv2.INTER_LINEAR)

    params = TransformParams(
        orig_shape=orig_shape,
        crop1_box=crop1_box,
        shape_after_crop1=shape_after_crop1,
        crop2_box=crop2_box,
        shape_before_resize=shape_before_resize,
        out_size=(int(out_size[0]), int(out_size[1])),
    )
    return image, params


def apply_geometry_to_mask(mask: np.ndarray, params: TransformParams) -> np.ndarray:
    """Replay the recorded crops and resize on a mask in ORIGINAL coordinates.

    Intensity steps are skipped; they are image-only. The resize uses nearest
    neighbour so the result stays a clean label map. Returns uint8 in {0, 1}.

    Raises if the mask does not match ``params.orig_shape``. That check is the
    whole safety value of this function: a mask in the wrong frame otherwise
    crops to a plausible-looking but wrong region.
    """
    mask = np.asarray(mask)
    if tuple(mask.shape) != tuple(params.orig_shape):
        raise ValueError(
            f"mask shape {mask.shape} does not match the original image shape "
            f"{params.orig_shape} recorded in params. The mask must be in the "
            "coordinates of the image that was annotated."
        )

    out = _apply_box(mask.copy(), params.crop1_box)
    if tuple(out.shape) != tuple(params.shape_after_crop1):
        raise RuntimeError(
            f"after crop 1 the mask is {out.shape}, expected "
            f"{params.shape_after_crop1}; params and mask disagree"
        )

    out = _apply_box(out, params.crop2_box)
    if tuple(out.shape) != tuple(params.shape_before_resize):
        raise RuntimeError(
            f"after crop 2 the mask is {out.shape}, expected "
            f"{params.shape_before_resize}; params and mask disagree"
        )

    out_w, out_h = params.out_size
    resized = cv2.resize(
        out.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST
    )
    return (resized > 0).astype(np.uint8)


def preprocess_pair(
    source: Any,
    mask_original_coords: np.ndarray,
    reference_hist: np.ndarray,
    photometric: Optional[str] = None,
    *,
    out_size: Tuple[int, int],
    settings: PreprocessSettings,
) -> Tuple[np.ndarray, np.ndarray, TransformParams]:
    """Preprocess an image and bring its mask into the same frame, in one call.

    Use this at training time: it is the only way to be sure the image and its
    label share geometry, because both come out of one recorded transform.
    """
    image, params = preprocess_image(
        source,
        reference_hist=reference_hist,
        photometric=photometric,
        out_size=out_size,
        settings=settings,
    )
    mask = apply_geometry_to_mask(mask_original_coords, params)
    return image, mask, params
