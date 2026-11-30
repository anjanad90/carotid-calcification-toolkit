"""Stage 1: classify views from DICOM headers and pick one image per study.

This stage reads headers only, never pixels, so it is fast enough to run over
a whole archive. It answers two questions: which series is a frontal (AP) view,
and which single image represents each study.

What it cannot do
-----------------
Header fields are frequently wrong or blank. A film labelled ``AP`` may be a
lateral; a whole vendor's output may carry no ``ViewPosition`` and no
``SeriesDescription`` at all, in which case nothing here can classify it and
every one of its images is silently dropped. Check how many instances come
back ``AMBIGUOUS`` and how that breaks down by manufacturer before trusting
the output. Stage 2 (:mod:`view_filter.clustering`) exists because this stage
is not sufficient on its own.

Ordering, and why it matters
----------------------------
When a study has several frontal images, this module takes the first by
``(SeriesNumber, InstanceNumber, SOPInstanceUID)``.

That ordering is deliberate and worth keeping. Selecting in filesystem order
instead - which is what ``Path.rglob`` gives you, and what is easy to write by
accident - picks an essentially arbitrary image, and on cervical spine series
that lands on an odontoid or open-mouth view a large fraction of the time.
Those views do not show the carotid region at all. The ``SOPInstanceUID``
tiebreak makes the result reproducible rather than dependent on directory
order.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd
import pydicom

__all__ = [
    "AMBIGUOUS",
    "AP",
    "NON_AP",
    "HEADER_COLUMNS",
    "classify_view",
    "read_header",
    "scan_tree",
    "select_ap_images",
]

AP = "AP"
NON_AP = "NON_AP"
AMBIGUOUS = "AMBIGUOUS"

DEFAULT_AP_KEYWORDS: tuple[str, ...] = ("AP", "ANTERIOR", "FRONTAL")
DEFAULT_NON_AP_KEYWORDS: tuple[str, ...] = (
    "LATERAL", "LAT", "OBLIQUE", "OBL", "SWIMMER", "SWIMMERS",
    "ODONTOID", "OPEN MOUTH", "FLEX", "EXT",
)

#: Header fields read for every instance. Nothing identifying is collected:
#: no names, no dates, no accession numbers, no institution or station fields.
HEADER_COLUMNS: tuple[str, ...] = (
    "path",
    "study_uid",
    "series_uid",
    "sop_uid",
    "series_number",
    "instance_number",
    "view_position",
    "series_description",
    "body_part",
    "manufacturer_model",
    "rows",
    "columns",
    "photometric",
    "view_class",
)


def _normalise(value: Any) -> str:
    return str(value or "").strip().upper()


def _contains_word(haystack: str, word: str) -> bool:
    """Whole-token match, so ``LAT`` does not match ``LATERALITY``."""
    return word in haystack.split() or f" {word} " in f" {haystack} "


def classify_view(
    view_position: Any,
    series_description: Any,
    ap_keywords: Sequence[str] = DEFAULT_AP_KEYWORDS,
    non_ap_keywords: Sequence[str] = DEFAULT_NON_AP_KEYWORDS,
) -> str:
    """Classify one series as ``AP``, ``NON_AP`` or ``AMBIGUOUS``.

    An explicit ``ViewPosition`` wins. Otherwise the description is checked
    against the rejection list *before* the acceptance list, so that a
    description naming both (``"AP AND LATERAL"``) is rejected rather than
    accepted. Rejecting a usable image costs less than accepting a wrong one.
    """
    position = _normalise(view_position)
    description = _normalise(series_description)

    if position == "AP":
        return AP
    if position in {"LL", "LATERAL", "OBL", "SWIMMERS", "ODONTOID"}:
        return NON_AP

    for keyword in non_ap_keywords:
        if _contains_word(description, _normalise(keyword)):
            return NON_AP

    for keyword in ap_keywords:
        if _contains_word(description, _normalise(keyword)):
            return AP

    return AMBIGUOUS


def read_header(
    path: str | os.PathLike,
    ap_keywords: Sequence[str] = DEFAULT_AP_KEYWORDS,
    non_ap_keywords: Sequence[str] = DEFAULT_NON_AP_KEYWORDS,
) -> dict | None:
    """Read one instance's header fields. Returns ``None`` if unreadable.

    Unreadable files are skipped rather than raised on: an archive of this size
    always contains a few, and one bad file should not end a scan of a million.
    The count of skipped files is reported by :func:`scan_tree`.
    """
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    except Exception:
        return None

    if not hasattr(ds, "SOPInstanceUID"):
        return None

    view_position = getattr(ds, "ViewPosition", "")
    series_description = getattr(ds, "SeriesDescription", "")

    def _int(attr: str) -> int:
        try:
            return int(getattr(ds, attr))
        except (AttributeError, TypeError, ValueError):
            return -1

    return {
        "path": str(path),
        "study_uid": str(getattr(ds, "StudyInstanceUID", "")),
        "series_uid": str(getattr(ds, "SeriesInstanceUID", "")),
        "sop_uid": str(ds.SOPInstanceUID),
        "series_number": _int("SeriesNumber"),
        "instance_number": _int("InstanceNumber"),
        "view_position": str(view_position or ""),
        "series_description": str(series_description or ""),
        "body_part": _normalise(getattr(ds, "BodyPartExamined", "")),
        "manufacturer_model": str(getattr(ds, "ManufacturerModelName", "") or ""),
        "rows": _int("Rows"),
        "columns": _int("Columns"),
        "photometric": str(getattr(ds, "PhotometricInterpretation", "") or ""),
        "view_class": classify_view(
            view_position, series_description, ap_keywords, non_ap_keywords
        ),
    }


def _iter_dicom_files(root: Path, layout: str) -> Iterable[Path]:
    if layout == "flat":
        yield from sorted(p for p in root.glob("*.dcm") if p.is_file())
        return
    if layout != "nested":
        raise ValueError(f"unknown layout {layout!r}; expected 'nested' or 'flat'")

    found_any = False
    for path in sorted(root.rglob("*.dcm")):
        if path.is_file():
            found_any = True
            yield path
    if not found_any:
        # Some archives ship extensionless files. Fall back rather than
        # reporting an empty tree, which looks like a path mistake.
        for path in sorted(root.rglob("*")):
            if path.is_file():
                yield path


def _read_header_star(args):
    path, ap_keywords, non_ap_keywords = args
    return read_header(path, ap_keywords, non_ap_keywords)


def scan_tree(
    root: str | os.PathLike,
    layout: str = "nested",
    workers: int = 8,
    ap_keywords: Sequence[str] = DEFAULT_AP_KEYWORDS,
    non_ap_keywords: Sequence[str] = DEFAULT_NON_AP_KEYWORDS,
    progress: bool = False,
) -> pd.DataFrame:
    """Read every instance header under ``root``.

    Returns one row per readable instance, with the columns in
    :data:`HEADER_COLUMNS`. Files that cannot be read are omitted; compare
    ``len(result)`` against the file count if you need the skipped total.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"no DICOM tree at '{root}'")

    paths = list(_iter_dicom_files(root, layout))
    if not paths:
        return pd.DataFrame(columns=list(HEADER_COLUMNS))

    jobs = [(p, tuple(ap_keywords), tuple(non_ap_keywords)) for p in paths]

    if workers and workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(_read_header_star, jobs, chunksize=16))
    else:
        records = [_read_header_star(job) for job in jobs]

    if progress:
        print(f"scanned {len(paths)} files, read {sum(r is not None for r in records)}")

    rows = [r for r in records if r is not None]
    if not rows:
        return pd.DataFrame(columns=list(HEADER_COLUMNS))
    return pd.DataFrame(rows, columns=list(HEADER_COLUMNS))


def select_ap_images(headers: pd.DataFrame, unit: str = "study") -> pd.DataFrame:
    """Pick one frontal image per ``unit`` (``'study'`` or ``'patient'``).

    Selection is the first row by ``(series_number, instance_number, sop_uid)``
    among those classified ``AP``. See the module docstring for why this
    ordering is not optional.

    ``unit='patient'`` requires a ``patient_id`` column. Studies with no AP
    image are absent from the result; compare against the input's distinct
    unit count to see how many were lost.
    """
    if unit not in {"study", "patient"}:
        raise ValueError(f"unit must be 'study' or 'patient', got {unit!r}")

    key = "study_uid" if unit == "study" else "patient_id"
    if key not in headers.columns:
        raise KeyError(f"headers has no '{key}' column, which unit={unit!r} needs")

    frontal = headers[headers["view_class"] == AP]
    if frontal.empty:
        return frontal.copy()

    ordered = frontal.sort_values(
        [key, "series_number", "instance_number", "sop_uid"], kind="mergesort"
    )
    return ordered.groupby(key, as_index=False, sort=True).head(1).reset_index(drop=True)
