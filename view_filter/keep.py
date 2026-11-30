"""Turn a cluster assignment into an explicit keep/drop decision.

Two rules combine:

1. **Cluster**: keep an image if its cluster is in ``view_filter.keep_clusters``.
2. **Device**: drop an image whose ``ManufacturerModelName`` is in
   ``view_filter.excluded_device_models``, whatever its cluster.

Neither list has a default. See :mod:`toolkit.config` for why.

Why a device rule exists at all
-------------------------------
Some units write inverted pixel data - dark bone on a light background - while
declaring a photometric interpretation that says otherwise, and no other tag
reveals it. A model trained on normal films does not see such an image
correctly, and because nothing is malformed, nothing raises.

Excluding the device is deliberately cruder than detecting the problem from
pixel statistics. A statistical test for inversion has to separate a handful
of inverted films from tens of thousands of correct ones, and at any threshold
that catches most of the inverted films it also flags a large multiple of
correct ones - the test over-calls on tightly collimated images, which have no
dark border to measure. Excluding a device catches every film it produced, at
a known and reportable cost.

Identify such devices in your own data. Do not inherit a list.

Every exclusion is recorded
---------------------------
:func:`apply_keep_rule` adds four columns rather than filtering rows, so the
funnel stays auditable and an exclusion can be reversed without recomputing
anything:

``keep_cluster``        the cluster rule's verdict
``is_excluded_device``  the device rule's verdict
``exclude_reason``      ``none``, ``cluster_<n>`` or ``device``, one per row
``keep``                both rules passed
"""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd

__all__ = ["apply_keep_rule", "keep_funnel"]

CLUSTER_COLUMN = "cluster"
DEVICE_COLUMN = "manufacturer_model"


def _normalise_model(value: object) -> str:
    return str(value or "").strip().upper()


def apply_keep_rule(
    frame: pd.DataFrame,
    keep_clusters: Iterable[int],
    excluded_device_models: Iterable[str],
    cluster_column: str = CLUSTER_COLUMN,
    device_column: str = DEVICE_COLUMN,
) -> pd.DataFrame:
    """Add the keep decision columns. Returns a copy; nothing is dropped.

    ``keep_clusters`` must be non-empty - an empty list keeps nothing, which is
    almost always a config mistake rather than an intention.
    ``excluded_device_models`` may be empty, meaning exclude no device, and
    matching is case-insensitive on the stripped string.

    The cluster rule takes precedence in ``exclude_reason`` when both fire, so
    each row carries exactly one reason and the reasons sum to the total.
    """
    keep_clusters = list(keep_clusters)
    if not keep_clusters:
        raise ValueError(
            "keep_clusters is empty, which would keep no images. List the "
            "cluster indices your own review judged usable."
        )
    if cluster_column not in frame.columns:
        raise KeyError(f"frame has no '{cluster_column}' column")

    excluded = {_normalise_model(m) for m in excluded_device_models}
    excluded.discard("")

    out = frame.copy()
    out["keep_cluster"] = out[cluster_column].isin(keep_clusters)

    if device_column in out.columns:
        out["is_excluded_device"] = (
            out[device_column].map(_normalise_model).isin(excluded)
        )
    else:
        # No device column: the device rule cannot fire. Say so by recording
        # False rather than by leaving the column out, so downstream code does
        # not have to guess whether the rule ran.
        out["is_excluded_device"] = False

    out["exclude_reason"] = "none"
    out.loc[out["is_excluded_device"], "exclude_reason"] = "device"
    out.loc[~out["keep_cluster"], "exclude_reason"] = (
        "cluster_" + out.loc[~out["keep_cluster"], cluster_column].astype(str)
    )
    out["keep"] = out["keep_cluster"] & ~out["is_excluded_device"]
    return out


def keep_funnel(frame: pd.DataFrame) -> pd.DataFrame:
    """Count rows by ``exclude_reason``, most frequent first.

    Run this and read it. A keep rule that drops far more or far less than
    expected is the cheapest error in the pipeline to catch here, and the most
    expensive to catch after training.
    """
    if "exclude_reason" not in frame.columns:
        raise KeyError("frame has no 'exclude_reason' column; run apply_keep_rule first")

    counts = (
        frame["exclude_reason"]
        .value_counts()
        .rename_axis("exclude_reason")
        .reset_index(name="n")
    )
    counts["pct"] = (100.0 * counts["n"] / len(frame)).round(2)
    return counts
