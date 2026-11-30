"""Synthetic images and DICOMs for the tests.

Everything the test suite runs on is generated here. No patient data is needed
to check that this toolkit works, and none should ever be committed.

On UIDs
-------
UIDs are generated with ``generate_uid(prefix=None)``, which produces
``2.25.<uuid>`` identifiers derived from a random UUID. pydicom's *default*
prefix is a registered organisational root beginning ``1.2.826``, which is
also the kind of root a real anonymiser emits. Keeping synthetic UIDs in the
``2.25.`` space means a repository-wide search for real UID roots does not
match the test fixtures, so that search stays a useful check instead of
returning noise on every run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    DigitalXRayImageStorageForPresentation,
    ExplicitVRLittleEndian,
    generate_uid,
)

__all__ = [
    "synthetic_radiograph",
    "synthetic_study_tree",
    "uid",
    "write_dicom",
]


def uid() -> str:
    """A synthetic UID in the 2.25 (UUID-derived) space."""
    return str(generate_uid(prefix=None))


def synthetic_radiograph(
    height: int = 420,
    width: int = 340,
    *,
    border: int = 40,
    lesions: Sequence[tuple[int, int, int]] = (),
    seed: int = 0,
    dtype=np.uint16,
) -> np.ndarray:
    """A crude radiograph: dark collimated border, textured body, bright spots.

    The dark border exists so the border-removal step has something real to
    find; without it, crop detection is untested. ``lesions`` is a sequence of
    ``(row, col, radius)`` bright discs, standing in for calcifications.
    """
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width), dtype=np.float32)

    body = rng.normal(1800.0, 180.0, (height - 2 * border, width - 2 * border))
    image[border:-border, border:-border] = body

    # A brighter vertical column, roughly where a spine would sit.
    spine_half = max(2, width // 12)
    centre = width // 2
    image[border:-border, centre - spine_half : centre + spine_half] += 900.0

    for row, col, radius in lesions:
        rr, cc = np.ogrid[:height, :width]
        disc = (rr - row) ** 2 + (cc - col) ** 2 <= radius**2
        image[disc] = 4000.0

    image = np.clip(image, 0, 65535)
    return image.astype(dtype)


def write_dicom(
    array: np.ndarray,
    path: str | Path,
    *,
    study_uid: str | None = None,
    series_uid: str | None = None,
    sop_uid: str | None = None,
    photometric: str = "MONOCHROME2",
    view_position: str = "AP",
    series_description: str = "CSPINE AP",
    series_number: int = 1,
    instance_number: int = 1,
    manufacturer_model: str = "SYNTHETIC UNIT",
    pixel_spacing: tuple[float, float] | None = (0.139, 0.139),
) -> Path:
    """Write ``array`` as a single-frame DICOM and return the path."""
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError(f"expected a 2D array, got shape {array.shape}")
    array = array.astype(np.uint16)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sop_uid = sop_uid or uid()

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = DigitalXRayImageStorageForPresentation
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = DigitalXRayImageStorageForPresentation
    ds.SOPInstanceUID = sop_uid
    ds.StudyInstanceUID = study_uid or uid()
    ds.SeriesInstanceUID = series_uid or uid()

    ds.Modality = "DX"
    ds.ViewPosition = view_position
    ds.SeriesDescription = series_description
    ds.SeriesNumber = series_number
    ds.InstanceNumber = instance_number
    ds.BodyPartExamined = "CSPINE"
    ds.ManufacturerModelName = manufacturer_model
    if pixel_spacing is not None:
        ds.PixelSpacing = [float(pixel_spacing[0]), float(pixel_spacing[1])]

    ds.Rows, ds.Columns = array.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = array.tobytes()

    ds.save_as(path, enforce_file_format=True)
    return path


def synthetic_study_tree(
    root: str | Path,
    n_studies: int = 4,
    *,
    layout: str = "nested",
    views: Sequence[str] = ("AP", "LATERAL"),
    seed: int = 0,
    manufacturer_models: Sequence[str] | None = None,
) -> list[dict]:
    """Build a small DICOM tree and return one record per written instance.

    ``layout='nested'`` writes ``<root>/<patient>/<study>/<series>/<sop>.dcm``;
    ``layout='flat'`` writes ``<root>/<sop>.dcm``. Each study gets one series
    per entry in ``views``, so there is something for a view filter to reject.
    """
    root = Path(root)
    records: list[dict] = []
    models = list(manufacturer_models or ["SYNTHETIC UNIT"])

    for study_index in range(n_studies):
        patient_id = f"patient_{study_index:03d}"
        study_uid = uid()
        model = models[study_index % len(models)]

        for series_index, view in enumerate(views, start=1):
            series_uid = uid()
            sop = uid()
            array = synthetic_radiograph(
                seed=seed + study_index * 10 + series_index,
                lesions=((180, 150, 7),) if view == "AP" else (),
            )

            if layout == "nested":
                path = root / patient_id / study_uid / series_uid / f"{sop}.dcm"
            elif layout == "flat":
                path = root / f"{sop}.dcm"
            else:
                raise ValueError(f"unknown layout {layout!r}")

            write_dicom(
                array,
                path,
                study_uid=study_uid,
                series_uid=series_uid,
                sop_uid=sop,
                view_position=view,
                series_description=f"CSPINE {view}",
                series_number=series_index,
                manufacturer_model=model,
            )
            records.append(
                {
                    "patient_id": patient_id,
                    "study_uid": study_uid,
                    "series_uid": series_uid,
                    "sop_uid": sop,
                    "view": view,
                    "path": str(path),
                    "manufacturer_model": model,
                }
            )

    return records
