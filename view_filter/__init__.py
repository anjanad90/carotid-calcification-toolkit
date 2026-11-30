"""Two-stage view filtering: header classification, then appearance clustering.

Stage 1 (:mod:`view_filter.headers`) reads DICOM headers and keeps frontal
views. Stage 2 (:mod:`view_filter.clustering`) embeds the surviving images and
clusters them, so that views the headers mislabel can be found and excluded by
appearance.

Neither stage decides on its own what to keep. Stage 2 produces clusters and
contact sheets; a human reviews them and writes the keep list into the config.
"""

from view_filter.headers import (
    AMBIGUOUS,
    AP,
    HEADER_COLUMNS,
    NON_AP,
    classify_view,
    read_header,
    scan_tree,
    select_ap_images,
)

__all__ = [
    "AMBIGUOUS",
    "AP",
    "HEADER_COLUMNS",
    "NON_AP",
    "classify_view",
    "read_header",
    "scan_tree",
    "select_ap_images",
]
