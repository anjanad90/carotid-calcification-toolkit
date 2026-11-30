"""Configuration loading.

Every path, size and threshold the toolkit uses comes from one YAML file, and
**none of them has a default**. A default path would point at a machine that
is not yours. A default image size or threshold would be a value tuned on one
image population, shipped as though it were a property of the method, and
applied unexamined to another population.

This repository publishes the pipeline, not a set of settings. Every tuned
value is a required field, listed in :data:`REQUIRED_FIELDS` and written as
``null`` in ``config.example.yaml``. Values that are fixed by an external
library, a file format or the model architecture - DINOv2's input size, the
number of histogram bins - are filled in rather than required, because they
are not choices made on anyone's data.

A few fields deserve their own warning:

``view_filter.keep_clusters``
    Cluster indices are arbitrary labels from one k-means fit. They carry no
    meaning across fits, and a list copied from another fit will silently keep
    the wrong images.

``view_filter.excluded_device_models``
    An exclusion list is a statement about one institution's equipment. An
    empty list is a valid answer; an inherited list is not.

Usage::

    from toolkit.config import load_config
    cfg = load_config("config.yaml")
    root = cfg.path("paths.dicom_root")
    keep = cfg.require("view_filter.keep_clusters")

Running one section only, rather than filling in the whole file::

    from toolkit.config import load_config, REQUIRED_BY_SECTION
    cfg = load_config("config.yaml", required=REQUIRED_BY_SECTION["view_filter"])
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

__all__ = [
    "Config",
    "ConfigError",
    "load_config",
    "REQUIRED_FIELDS",
    "REQUIRED_BY_SECTION",
]


class ConfigError(ValueError):
    """Raised when the configuration is missing or malformed.

    Always carries the dotted key at fault, so the message names the line of
    YAML to edit rather than the line of Python that noticed.
    """


#: Required keys grouped by the part of the toolkit that reads them, so a
#: caller running one section need not fill in the whole file. See the module
#: docstring for why none of these carries a default.
REQUIRED_BY_SECTION: dict[str, tuple[str, ...]] = {
    "paths": (
        "paths.dicom_root",
        "paths.output_dir",
    ),
    "preprocessing": (
        "preprocessing.clip_percentiles",
        "preprocessing.clahe_clip_limit",
        "preprocessing.clahe_tile_grid",
        "preprocessing.border_removal_threshold_pct",
    ),
    "view_filter": (
        "view_filter.keep_clusters",
        "view_filter.excluded_device_models",
        "view_filter.n_clusters",
        "view_filter.image_size",
        "view_filter.batch_size",
    ),
}

#: Every required key, in section order.
REQUIRED_FIELDS: tuple[str, ...] = tuple(
    key for group in REQUIRED_BY_SECTION.values() for key in group
)

_MISSING = object()


class Config:
    """Read-only view over the parsed YAML, addressed by dotted key."""

    def __init__(self, data: Mapping[str, Any], source: str | os.PathLike | None = None):
        if not isinstance(data, Mapping):
            raise ConfigError(
                f"configuration root must be a mapping, got {type(data).__name__}"
            )
        self._data = dict(data)
        self.source = str(source) if source is not None else "<dict>"

    # -- access --------------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        """Value at ``dotted``, or ``default`` if any part of the path is absent."""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        """Value at ``dotted``. Raises if it is absent or null.

        Null is treated as absent on purpose: the shipped example config sets
        every required field to ``null`` so that an unedited copy fails loudly
        here instead of running with a value nobody chose.
        """
        value = self.get(dotted, _MISSING)
        if value is _MISSING:
            raise ConfigError(f"{self.source}: required key '{dotted}' is missing")
        if value is None:
            raise ConfigError(
                f"{self.source}: required key '{dotted}' is null and has no default; "
                "set it explicitly"
            )
        return value

    def path(self, dotted: str, required: bool = True) -> Path | None:
        """Value at ``dotted`` as an expanded :class:`~pathlib.Path`.

        ``~`` and ``$VAR`` are expanded. The path is not required to exist:
        output locations legitimately do not yet.
        """
        value = self.require(dotted) if required else self.get(dotted)
        if value is None:
            return None
        if not isinstance(value, (str, os.PathLike)):
            raise ConfigError(
                f"{self.source}: key '{dotted}' should be a path string, "
                f"got {type(value).__name__}"
            )
        return Path(os.path.expandvars(str(value))).expanduser()

    def section(self, name: str) -> "Config":
        """A sub-mapping as its own :class:`Config`, for passing to one component."""
        value = self.get(name, _MISSING)
        if value is _MISSING:
            raise ConfigError(f"{self.source}: section '{name}' is missing")
        if not isinstance(value, Mapping):
            raise ConfigError(
                f"{self.source}: section '{name}' should be a mapping, "
                f"got {type(value).__name__}"
            )
        return Config(value, source=f"{self.source}:{name}")

    def as_dict(self) -> dict[str, Any]:
        """A shallow copy of the parsed mapping."""
        return dict(self._data)

    def __contains__(self, dotted: str) -> bool:
        return self.get(dotted, _MISSING) is not _MISSING

    def __repr__(self) -> str:
        return f"Config(source={self.source!r}, keys={sorted(self._data)})"

    # -- validation ----------------------------------------------------------
    def validate(self, required: Iterable[str] = REQUIRED_FIELDS) -> "Config":
        """Check the required keys, and the shape of the fields worth checking.

        Pass a narrower ``required`` - one entry of
        :data:`REQUIRED_BY_SECTION` - to run a single section without filling
        in the whole file.

        Returns ``self`` so it can be chained. Reports every problem at once:
        finding one error per run makes filling in a fresh config tedious.
        """
        problems: list[str] = []

        for key in required:
            try:
                self.require(key)
            except ConfigError as exc:
                problems.append(str(exc).split(": ", 1)[-1])

        keep = self.get("view_filter.keep_clusters")
        if keep is not None:
            if not isinstance(keep, Sequence) or isinstance(keep, (str, bytes)):
                problems.append(
                    "'view_filter.keep_clusters' should be a list of integers"
                )
            elif not keep:
                problems.append(
                    "'view_filter.keep_clusters' is empty, which would keep no images; "
                    "list the cluster indices your own review judged usable"
                )
            elif not all(isinstance(c, int) and not isinstance(c, bool) for c in keep):
                problems.append(
                    "'view_filter.keep_clusters' should contain integers only"
                )

        excluded = self.get("view_filter.excluded_device_models")
        if excluded is not None:
            if not isinstance(excluded, Sequence) or isinstance(excluded, (str, bytes)):
                problems.append(
                    "'view_filter.excluded_device_models' should be a list of strings "
                    "(an empty list is valid and means exclude nothing)"
                )
            elif not all(isinstance(m, str) for m in excluded):
                problems.append(
                    "'view_filter.excluded_device_models' should contain strings only"
                )

        if problems:
            joined = "\n  - ".join(problems)
            raise ConfigError(f"{self.source} is not usable:\n  - {joined}")
        return self


def load_config(
    path: str | os.PathLike | None = None,
    *,
    validate: bool = True,
    required: Iterable[str] = REQUIRED_FIELDS,
) -> Config:
    """Load a YAML config.

    ``path`` defaults to ``$CAROTID_TOOLKIT_CONFIG`` if set, else ``config.yaml``
    in the current directory. Pass ``validate=False`` to load a partial config,
    which tests do when exercising one component in isolation.
    """
    if path is None:
        path = os.environ.get("CAROTID_TOOLKIT_CONFIG", "config.yaml")
    path = Path(os.path.expandvars(str(path))).expanduser()

    if not path.is_file():
        raise ConfigError(
            f"no configuration file at '{path}'. Copy config.example.yaml to "
            "config.yaml and fill it in, or set CAROTID_TOOLKIT_CONFIG."
        )

    with path.open("r", encoding="utf-8") as fh:
        try:
            data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path} is not valid YAML: {exc}") from exc

    if data is None:
        raise ConfigError(f"{path} is empty")

    cfg = Config(data, source=str(path))
    return cfg.validate(required) if validate else cfg
