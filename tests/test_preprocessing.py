"""Preprocessing runs, and its geometry replays correctly onto masks."""

from __future__ import annotations

import dataclasses

import numpy as np
import pydicom
import pytest

from preprocessing import (
    PreprocessSettings,
    apply_geometry_to_mask,
    dice,
    fit_reference_histogram,
    iou,
    load_reference_histogram,
    pixel_confusion,
    preprocess_image,
    preprocess_pair,
    preprocess_to_crop1,
    save_reference_histogram,
)
from tests.synthetic import synthetic_radiograph, write_dicom


LESIONS = ((180, 150, 8), (240, 190, 6))

# The tests pick their own numbers. Nothing here is a recommended setting: the
# sizes are small so the suite is quick, and every value is written out so that
# no test silently depends on a default - the library has none to depend on.
OUT_SIZE = (256, 256)
SETTINGS = PreprocessSettings(
    clip_percentiles=(1.0, 99.0),
    clahe_clip_limit=3.0,
    clahe_tile_grid=(4, 4),
    border_removal_threshold_pct=12.0,
)


@pytest.fixture
def image() -> np.ndarray:
    return synthetic_radiograph(lesions=LESIONS, seed=1)


@pytest.fixture
def reference_hist(image: np.ndarray) -> np.ndarray:
    others = [synthetic_radiograph(seed=s) for s in range(2, 6)]
    return fit_reference_histogram([image, *others])


def _mask_for(shape, lesions) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    rows, cols = np.ogrid[: shape[0], : shape[1]]
    for row, col, radius in lesions:
        mask[(rows - row) ** 2 + (cols - col) ** 2 <= radius**2] = 1
    return mask


# -- reference histogram ----------------------------------------------------
def test_reference_histogram_is_a_normalised_256_bin_distribution(reference_hist):
    assert reference_hist.shape == (256,)
    assert reference_hist.sum() == pytest.approx(1.0)
    assert (reference_hist >= 0).all()


def test_reference_histogram_round_trips_through_disk(tmp_path, reference_hist):
    path = save_reference_histogram(reference_hist, tmp_path / "ref" / "hist.npy")
    assert np.allclose(load_reference_histogram(path), reference_hist)


def test_missing_reference_histogram_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="fit_reference_histogram"):
        load_reference_histogram(tmp_path / "absent.npy")


def test_fitting_needs_at_least_one_image():
    with pytest.raises(ValueError, match="no images"):
        fit_reference_histogram([])


# -- the pipeline -----------------------------------------------------------
def test_preprocess_image_returns_the_requested_size(image, reference_hist):
    out, params = preprocess_image(
        image, reference_hist, photometric="MONOCHROME2",
        out_size=OUT_SIZE, settings=SETTINGS,
    )
    assert out.shape == OUT_SIZE
    assert out.dtype == np.uint8
    assert params.orig_shape == image.shape


def test_border_crop_removes_the_dark_margin(image, reference_hist):
    _, crop1_box, orig_shape = preprocess_to_crop1(
        image, reference_hist, photometric="MONOCHROME2", settings=SETTINGS
    )
    assert crop1_box is not None, "the dark collimated border should be detected"
    r0, r1, c0, c1 = crop1_box
    assert r0 > 0 and c0 > 0
    assert r1 < orig_shape[0] and c1 < orig_shape[1]


def test_second_border_pass_is_off_by_default(image, reference_hist):
    _, params = preprocess_image(
        image, reference_hist, photometric="MONOCHROME2",
        out_size=OUT_SIZE, settings=SETTINGS,
    )
    assert params.crop2_box is None


def test_second_border_pass_records_a_box_when_enabled(image, reference_hist):
    settings = dataclasses.replace(SETTINGS, second_border_pass=True)
    _, params = preprocess_image(
        image, reference_hist, photometric="MONOCHROME2",
        out_size=OUT_SIZE, settings=settings,
    )
    assert params.crop2_box is not None


def test_settings_have_no_defaults_to_fall_back_on():
    """Every preprocessing value is required; only the safety flag defaults."""
    with pytest.raises(TypeError):
        PreprocessSettings()


def test_monochrome1_is_inverted(reference_hist):
    """A MONOCHROME1 film and its inverse should preprocess to the same thing."""
    base = synthetic_radiograph(lesions=LESIONS, seed=7).astype(np.int32)
    inverted = (base.max() - base).astype(np.uint16)

    as_mono2, _ = preprocess_image(
        base.astype(np.uint16), reference_hist, photometric="MONOCHROME2",
        out_size=OUT_SIZE, settings=SETTINGS,
    )
    as_mono1, _ = preprocess_image(
        inverted, reference_hist, photometric="MONOCHROME1",
        out_size=OUT_SIZE, settings=SETTINGS,
    )
    assert dice(as_mono2 > 200, as_mono1 > 200) > 0.95


def test_rejects_non_2d_input(reference_hist):
    with pytest.raises(ValueError, match="2D"):
        preprocess_image(
            np.zeros((4, 4, 3)), reference_hist,
            out_size=OUT_SIZE, settings=SETTINGS,
        )


def test_rejects_a_malformed_reference_histogram(image):
    with pytest.raises(ValueError, match="shape"):
        preprocess_image(
            image, np.zeros(10), photometric="MONOCHROME2",
            out_size=OUT_SIZE, settings=SETTINGS,
        )

    with pytest.raises(ValueError, match="sums to zero"):
        preprocess_image(
            image, np.zeros(256), photometric="MONOCHROME2",
            out_size=OUT_SIZE, settings=SETTINGS,
        )


# -- geometry replay --------------------------------------------------------
def test_mask_replay_keeps_the_lesions(image, reference_hist):
    mask = _mask_for(image.shape, LESIONS)
    out, replayed, params = preprocess_pair(
        image, mask, reference_hist, photometric="MONOCHROME2",
        out_size=OUT_SIZE, settings=SETTINGS,
    )
    assert replayed.shape == out.shape
    assert replayed.sum() > 0, "lesions should survive the crop and resize"
    assert set(np.unique(replayed)) <= {0, 1}


def test_replayed_mask_lands_on_the_bright_pixels(image, reference_hist):
    """The replayed mask should cover image pixels that are actually bright.

    This is the check that catches a misaligned replay. A mask cropped with the
    wrong box still has a plausible shape and a plausible area; what it loses
    is agreement with the image underneath it.
    """
    mask = _mask_for(image.shape, LESIONS)
    out, replayed, _ = preprocess_pair(
        image, mask, reference_hist, photometric="MONOCHROME2",
        out_size=OUT_SIZE, settings=SETTINGS,
    )
    inside = out[replayed > 0]
    outside = out[replayed == 0]
    assert inside.mean() > outside.mean() + 20


def test_mask_in_the_wrong_frame_raises(image, reference_hist):
    _, params = preprocess_image(
        image, reference_hist, photometric="MONOCHROME2",
        out_size=OUT_SIZE, settings=SETTINGS,
    )
    wrong = np.zeros((params.orig_shape[0] + 5, params.orig_shape[1]), dtype=np.uint8)
    with pytest.raises(ValueError, match="does not match the original image shape"):
        apply_geometry_to_mask(wrong, params)


def test_replay_is_deterministic(image, reference_hist):
    mask = _mask_for(image.shape, LESIONS)
    kwargs = dict(photometric="MONOCHROME2", out_size=OUT_SIZE, settings=SETTINGS)
    _, first, _ = preprocess_pair(image, mask, reference_hist, **kwargs)
    _, second, _ = preprocess_pair(image, mask, reference_hist, **kwargs)
    assert np.array_equal(first, second)


# -- reading a real DICOM off disk -----------------------------------------
def test_pipeline_accepts_a_dicom_dataset(tmp_path, image, reference_hist):
    path = write_dicom(image, tmp_path / "one.dcm")
    ds = pydicom.dcmread(path)
    out, params = preprocess_image(
        ds, reference_hist, out_size=OUT_SIZE, settings=SETTINGS
    )
    assert out.shape == OUT_SIZE
    assert params.orig_shape == (int(ds.Rows), int(ds.Columns))


# -- metrics ----------------------------------------------------------------
def test_metrics_on_known_overlap():
    a = np.zeros((10, 10), dtype=np.uint8)
    b = np.zeros((10, 10), dtype=np.uint8)
    a[:, :4] = 1          # 40 px
    b[:, 2:6] = 1         # 40 px, 20 px shared

    assert dice(a, b) == pytest.approx(2 * 20 / 80)
    assert iou(a, b) == pytest.approx(20 / 60)

    confusion = pixel_confusion(a, b)
    assert (confusion["tp"], confusion["fp"], confusion["fn"]) == (20, 20, 20)
    assert confusion["sensitivity"] == pytest.approx(0.5)
    assert confusion["precision"] == pytest.approx(0.5)


def test_two_empty_masks_score_zero_not_one():
    empty = np.zeros((8, 8), dtype=np.uint8)
    assert dice(empty, empty) == pytest.approx(0.0)
    assert iou(empty, empty) == pytest.approx(0.0)


def test_undefined_rates_are_nan_not_zero():
    empty = np.zeros((8, 8), dtype=np.uint8)
    confusion = pixel_confusion(empty, empty)
    assert np.isnan(confusion["sensitivity"])
    assert np.isnan(confusion["precision"])
