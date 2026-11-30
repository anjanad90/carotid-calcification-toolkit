"""Two-stage view filtering: header classification, then appearance clustering.

Stage 1 (:mod:`view_filter.headers`) reads DICOM headers and keeps frontal
views. Stage 2 (:mod:`view_filter.clustering`) embeds the surviving images and
clusters them, so that views the headers mislabel can be found and excluded by
appearance.

Neither stage decides on its own what to keep. Stage 2 produces clusters and
contact sheets; a human reviews them and writes the keep list into the config.
"""

from view_filter.encoding import (
    assign_clusters,
    contact_sheet,
    embed_array,
    encoder_input,
    fit_clusters,
    load_centroids,
    load_encoder,
    save_centroids,
)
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

from view_filter.keep import apply_keep_rule, keep_funnel

__all__ = [
    "AMBIGUOUS",
    "apply_keep_rule",
    "assign_clusters",
    "contact_sheet",
    "embed_array",
    "encoder_input",
    "fit_clusters",
    "keep_funnel",
    "load_centroids",
    "load_encoder",
    "save_centroids",
    "AP",
    "HEADER_COLUMNS",
    "NON_AP",
    "classify_view",
    "read_header",
    "scan_tree",
    "select_ap_images",
]
