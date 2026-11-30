"""The view filter runs on synthetic images, with a stub in place of DINOv2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from preprocessing import PreprocessSettings, fit_reference_histogram
from tests.synthetic import synthetic_radiograph, synthetic_study_tree, uid, write_dicom
from view_filter import (
    AMBIGUOUS,
    AP,
    NON_AP,
    apply_keep_rule,
    assign_clusters,
    classify_view,
    contact_sheet,
    embed_array,
    encoder_input,
    fit_clusters,
    keep_funnel,
    load_centroids,
    save_centroids,
    scan_tree,
    select_ap_images,
)


# The tests pick their own numbers. Nothing here is a recommended setting:
# they are small so the suite is quick, and written out because the library
# has no defaults to inherit.
SETTINGS = PreprocessSettings(
    clip_percentiles=(1.0, 99.0),
    clahe_clip_limit=3.0,
    clahe_tile_grid=(4, 4),
    border_removal_threshold_pct=12.0,
)


class StubEncoder:
    """A deterministic stand-in for DINOv2.

    Average-pools each channel to 8x8 and applies a fixed random projection.
    It has no meaning as a feature extractor; it exists so the clustering and
    assignment code can be exercised without downloading weights or touching
    the network.
    """

    def __init__(self, dim: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.projection = torch.from_numpy(
            rng.normal(0.0, 1.0, (3 * 8 * 8, dim)).astype(np.float32)
        )

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.adaptive_avg_pool2d(batch, (8, 8)).flatten(1)
        return pooled @ self.projection


@pytest.fixture
def reference_hist() -> np.ndarray:
    return fit_reference_histogram([synthetic_radiograph(seed=s) for s in range(4)])


# -- stage 1: header classification ----------------------------------------
@pytest.mark.parametrize(
    "position, description, expected",
    [
        ("AP", "", AP),
        ("ap", "anything", AP),
        ("LATERAL", "", NON_AP),
        ("LL", "", NON_AP),
        ("", "CSPINE AP", AP),
        ("", "CSPINE LATERAL", NON_AP),
        ("", "C SPINE ODONTOID", NON_AP),
        ("", "SWIMMERS VIEW", NON_AP),
        ("", "", AMBIGUOUS),
        ("", "SOMETHING UNRELATED", AMBIGUOUS),
    ],
)
def test_classify_view(position, description, expected):
    assert classify_view(position, description) == expected


def test_rejection_beats_acceptance_when_both_match():
    """'AP AND LATERAL' is rejected, not accepted.

    Keeping a lateral film costs more than dropping an ambiguous one, so the
    rejection list is checked first.
    """
    assert classify_view("", "CSPINE AP AND LATERAL") == NON_AP


def test_keyword_match_is_whole_token():
    """'LAT' must not match 'LATERALITY' or any other word containing it."""
    assert classify_view("", "COLLATERAL STUDY") == AMBIGUOUS


# -- stage 1: scanning ------------------------------------------------------
def test_scan_tree_reads_every_instance(tmp_path):
    records = synthetic_study_tree(tmp_path, n_studies=3)
    headers = scan_tree(tmp_path, layout="nested", workers=1)

    assert len(headers) == len(records)
    assert set(headers["sop_uid"]) == {r["sop_uid"] for r in records}
    assert set(headers["view_class"]) == {AP, NON_AP}


def test_scan_tree_handles_a_flat_tree(tmp_path):
    records = synthetic_study_tree(tmp_path, n_studies=2, layout="flat")
    headers = scan_tree(tmp_path, layout="flat", workers=1)
    assert len(headers) == len(records)


def test_scan_tree_collects_no_identifying_fields(tmp_path):
    synthetic_study_tree(tmp_path, n_studies=1)
    headers = scan_tree(tmp_path, layout="nested", workers=1)
    forbidden = {"patient_name", "patient_id", "accession", "study_date",
                 "institution", "station", "birth_date"}
    assert forbidden.isdisjoint(set(headers.columns))


def test_scan_tree_on_an_empty_directory_returns_no_rows(tmp_path):
    empty = tmp_path / "nothing"
    empty.mkdir()
    assert scan_tree(empty, workers=1).empty


def test_scan_tree_rejects_a_missing_root(tmp_path):
    with pytest.raises(NotADirectoryError):
        scan_tree(tmp_path / "absent", workers=1)


def test_unreadable_files_are_skipped_not_fatal(tmp_path):
    synthetic_study_tree(tmp_path, n_studies=1)
    (tmp_path / "broken.dcm").write_bytes(b"not a dicom at all")
    headers = scan_tree(tmp_path, layout="nested", workers=1)
    assert len(headers) == 2          # the study's AP and lateral, not the junk


# -- stage 1: selection -----------------------------------------------------
def _write_two_ap_series(root, study):
    """Two AP images in one study, written so filesystem order is misleading."""
    later = write_dicom(
        synthetic_radiograph(seed=1), root / "b_written_first.dcm",
        study_uid=study, sop_uid=uid(), series_number=9, instance_number=1,
        view_position="AP",
    )
    earlier = write_dicom(
        synthetic_radiograph(seed=2), root / "a_written_second.dcm",
        study_uid=study, sop_uid=uid(), series_number=1, instance_number=1,
        view_position="AP",
    )
    return earlier, later


def test_selection_takes_the_lowest_series_number(tmp_path):
    study = uid()
    earlier, _ = _write_two_ap_series(tmp_path, study)
    headers = scan_tree(tmp_path, layout="flat", workers=1)

    selected = select_ap_images(headers, unit="study")
    assert len(selected) == 1
    assert selected.iloc[0]["path"] == str(earlier)
    assert selected.iloc[0]["series_number"] == 1


def test_selection_is_independent_of_row_order(tmp_path):
    study = uid()
    _write_two_ap_series(tmp_path, study)
    headers = scan_tree(tmp_path, layout="flat", workers=1)

    forward = select_ap_images(headers, unit="study")
    reversed_ = select_ap_images(headers.iloc[::-1].reset_index(drop=True), unit="study")
    assert forward.iloc[0]["sop_uid"] == reversed_.iloc[0]["sop_uid"]


def test_selection_keeps_one_row_per_study(tmp_path):
    synthetic_study_tree(tmp_path, n_studies=4)
    headers = scan_tree(tmp_path, layout="nested", workers=1)
    selected = select_ap_images(headers, unit="study")

    assert len(selected) == 4
    assert selected["study_uid"].is_unique
    assert (selected["view_class"] == AP).all()


def test_selection_drops_studies_with_no_frontal_image(tmp_path):
    synthetic_study_tree(tmp_path, n_studies=2, views=("LATERAL",))
    headers = scan_tree(tmp_path, layout="nested", workers=1)
    assert select_ap_images(headers, unit="study").empty


def test_selection_rejects_an_unknown_unit(tmp_path):
    synthetic_study_tree(tmp_path, n_studies=1)
    headers = scan_tree(tmp_path, layout="nested", workers=1)
    with pytest.raises(ValueError, match="unit must be"):
        select_ap_images(headers, unit="series")


# -- stage 2: encoder input -------------------------------------------------
def test_encoder_input_shape_and_normalisation(reference_hist):
    image = synthetic_radiograph(lesions=((180, 150, 8),), seed=3)
    tensor, display = encoder_input(
        image, reference_hist, image_size=256, encoder_input_size=224,
        settings=SETTINGS, photometric="MONOCHROME2", return_display=True,
    )
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == np.float32
    assert display.shape == (256, 256)
    # ImageNet-normalised data leaves the 0-1 range.
    assert tensor.min() < 0.0


def test_encoder_input_is_deterministic(reference_hist):
    image = synthetic_radiograph(seed=4)
    kwargs = dict(
        image_size=128, encoder_input_size=112,
        settings=SETTINGS, photometric="MONOCHROME2",
    )
    first = encoder_input(image, reference_hist, **kwargs)
    second = encoder_input(image, reference_hist, **kwargs)
    assert np.array_equal(first, second)


# -- stage 2: embedding and clustering --------------------------------------
def test_embed_array_returns_one_row_per_image(reference_hist):
    batch = np.stack([
        encoder_input(synthetic_radiograph(seed=s), reference_hist,
                      image_size=128, encoder_input_size=112,
                      settings=SETTINGS, photometric="MONOCHROME2")
        for s in range(6)
    ])
    embeddings = embed_array(batch, StubEncoder(), batch_size=4)
    assert embeddings.shape == (6, 16)
    assert np.isfinite(embeddings).all()


def test_embed_array_rejects_a_bad_shape():
    with pytest.raises(ValueError, match=r"\(N, 3, S, S\)"):
        embed_array(
            np.zeros((4, 1, 8, 8), dtype=np.float32), StubEncoder(), batch_size=2
        )


def test_assignment_matches_a_direct_kmeans_predict():
    """assign_clusters must agree exactly with KMeans.predict.

    If it did not, images placed onto existing centroids would land in
    different clusters than the fit put them in, and a reviewed keep list
    would quietly stop meaning what it meant.
    """
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(0)
    data = np.vstack(
        [rng.normal(centre, 0.4, (40, 16)) for centre in (-3.0, 0.0, 3.0)]
    ).astype(np.float32)

    centroids = fit_clusters(data, n_clusters=3, seed=42)
    reference = KMeans(n_clusters=3, random_state=42, n_init=10).fit(data)

    assert np.array_equal(assign_clusters(data, centroids), reference.predict(data))


def test_assignment_separates_obviously_different_images():
    rng = np.random.default_rng(1)
    group_a = rng.normal(-5.0, 0.2, (20, 8)).astype(np.float32)
    group_b = rng.normal(5.0, 0.2, (20, 8)).astype(np.float32)
    data = np.vstack([group_a, group_b])

    labels = assign_clusters(data, fit_clusters(data, n_clusters=2, seed=0))
    assert len(set(labels[:20])) == 1
    assert len(set(labels[20:])) == 1
    assert labels[0] != labels[20]


def test_fit_rejects_more_clusters_than_images():
    with pytest.raises(ValueError, match="cannot be split"):
        fit_clusters(np.zeros((3, 8), dtype=np.float32), n_clusters=5)


def test_assignment_rejects_mismatched_widths():
    with pytest.raises(ValueError, match="different encoders"):
        assign_clusters(np.zeros((4, 8), np.float32), np.zeros((3, 16), np.float32))


# -- stage 2: centroid storage ---------------------------------------------
def test_centroids_round_trip_with_provenance(tmp_path):
    centroids = np.arange(24, dtype=np.float32).reshape(3, 8)
    path = save_centroids(
        centroids, tmp_path / "c.npz", encoder_name="stub", n_clusters=3, seed=7
    )
    loaded, metadata = load_centroids(path)

    assert np.array_equal(loaded, centroids)
    assert metadata["encoder_name"] == "stub"
    assert metadata["n_clusters"] == 3
    assert metadata["seed"] == 7


def test_missing_centroids_explain_that_none_are_shipped(tmp_path):
    with pytest.raises(FileNotFoundError, match="fitted from your own images"):
        load_centroids(tmp_path / "absent.npz")


def test_contact_sheet_writes_a_grid(tmp_path):
    images = [np.full((64, 64), v, np.uint8) for v in (10, 20, 30, 40, 50)]
    path = contact_sheet(images, tmp_path / "sheet.png", columns=3, tile=32)

    assert path.is_file()
    import cv2
    sheet = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert sheet.shape == (2 * 32, 3 * 32)      # 5 images over 3 columns


def test_contact_sheet_handles_an_empty_cluster(tmp_path):
    assert contact_sheet([], tmp_path / "empty.png").is_file()


# -- the keep rule ----------------------------------------------------------
@pytest.fixture
def decided() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "sop_uid": [f"s{i}" for i in range(5)],
            "cluster": [0, 1, 2, 1, 3],
            "manufacturer_model": ["Good", "Good", "Good", "bad unit", "Good"],
        }
    )
    return apply_keep_rule(frame, keep_clusters=[1, 2],
                           excluded_device_models=["BAD UNIT"])


def test_keep_rule_adds_the_audit_columns(decided):
    for column in ("keep_cluster", "is_excluded_device", "exclude_reason", "keep"):
        assert column in decided.columns


def test_keep_rule_drops_nothing(decided):
    assert len(decided) == 5


def test_keep_rule_outcome(decided):
    assert list(decided["keep"]) == [False, True, True, False, False]
    assert list(decided["exclude_reason"]) == [
        "cluster_0", "none", "none", "device", "cluster_3"
    ]


def test_device_match_is_case_insensitive(decided):
    assert bool(decided.loc[3, "is_excluded_device"]) is True


def test_cluster_reason_wins_when_both_rules_fire():
    frame = pd.DataFrame({"cluster": [7], "manufacturer_model": ["BAD UNIT"]})
    out = apply_keep_rule(frame, keep_clusters=[1], excluded_device_models=["BAD UNIT"])
    assert out.loc[0, "exclude_reason"] == "cluster_7"
    assert not out.loc[0, "keep"]


def test_empty_device_list_excludes_nothing():
    frame = pd.DataFrame({"cluster": [1, 1], "manufacturer_model": ["A", "B"]})
    out = apply_keep_rule(frame, keep_clusters=[1], excluded_device_models=[])
    assert out["keep"].all()


def test_empty_keep_list_is_refused():
    frame = pd.DataFrame({"cluster": [1]})
    with pytest.raises(ValueError, match="would keep no images"):
        apply_keep_rule(frame, keep_clusters=[], excluded_device_models=[])


def test_missing_device_column_disables_only_the_device_rule():
    frame = pd.DataFrame({"cluster": [1, 2]})
    out = apply_keep_rule(frame, keep_clusters=[1], excluded_device_models=["X"])
    assert not out["is_excluded_device"].any()
    assert list(out["keep"]) == [True, False]


def test_funnel_counts_sum_to_the_total(decided):
    funnel = keep_funnel(decided)
    assert funnel["n"].sum() == len(decided)
    assert funnel["pct"].sum() == pytest.approx(100.0, abs=0.05)
