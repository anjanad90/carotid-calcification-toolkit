"""DICOM preprocessing with replayable geometry.

The point of this package is that the geometric part of preprocessing (the
border crops and the final resize) is *recorded*, so the identical transform
can be replayed on an annotation mask drawn in original image coordinates.

    from preprocessing import (
        PreprocessSettings, preprocess_image, apply_geometry_to_mask,
    )

    settings = PreprocessSettings.from_config(cfg)
    image, params = preprocess_image(
        dcm, reference_hist, out_size=(size, size), settings=settings
    )
    mask = apply_geometry_to_mask(mask_in_original_coords, params)

Nothing in this package has a default size or a default setting. See
:class:`~preprocessing.pipeline.PreprocessSettings`.
"""

from preprocessing.metrics import dice, iou, pixel_confusion
from preprocessing.pipeline import (
    PreprocessSettings,
    TransformParams,
    apply_geometry_to_mask,
    preprocess_image,
    preprocess_pair,
    preprocess_to_crop1,
    second_border_box,
)
from preprocessing.reference import (
    fit_reference_histogram,
    load_reference_histogram,
    save_reference_histogram,
)

__all__ = [
    "PreprocessSettings",
    "TransformParams",
    "apply_geometry_to_mask",
    "dice",
    "fit_reference_histogram",
    "iou",
    "load_reference_histogram",
    "pixel_confusion",
    "preprocess_image",
    "preprocess_pair",
    "preprocess_to_crop1",
    "second_border_box",
    "save_reference_histogram",
]
