"""Behaviour of the Session, driven through its public interface only."""

from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import two_cells
from immu_selector import Session, find_experiments

SHAPE = (4, 6)


def blank():
    return np.zeros(SHAPE, dtype=np.uint16)


def ramp():
    return np.arange(24, dtype=np.uint16).reshape(SHAPE)


def add_standard(experiment, image_id, channels, **intensities):
    """Image with the given channel order; every non-DAPI channel gets a mask."""
    data = {name: intensities.get(name, blank()) for name in channels}
    masks = {name: np.ones(SHAPE) for name in channels if name != "DAPI"}
    return experiment.add_image(
        image_id, data, masks=masks, cells=two_cells(SHAPE), nuclei=two_cells(SHAPE)
    )


def test_lists_selectable_markers_without_dapi(experiment):
    add_standard(experiment, "INFa-1", ["HBsAg", "DQ-BSA", "DAPI"])
    add_standard(experiment, "NC-1", ["CD63", "HBsAg", "DAPI"])

    session = Session.open(experiment.directory)

    assert session.selectable_markers() == ["CD63", "DQ-BSA", "HBsAg"]


def test_marker_names_are_case_sensitive(experiment):
    add_standard(experiment, "INFa-1", ["HBsAg", "DAPI"])
    add_standard(experiment, "NC-1", ["HBsAG", "DAPI"])

    session = Session.open(experiment.directory)

    assert set(session.selectable_markers()) == {"HBsAg", "HBsAG"}
    assert session.select("HBsAg").image_ids == ["INFa-1"]


def test_group_and_replicate_come_from_the_image_id(experiment):
    add_standard(experiment, "Bay11-7082+P3C-10", ["HBsAg", "DAPI"])

    session = Session.open(experiment.directory)
    session.select("HBsAg")

    row = session.cells()[0]
    assert (row["image_id"], row["group"], row["replicate"]) == ("Bay11-7082+P3C-10", "Bay11-7082+P3C", 10)


def test_missing_hyphen_before_the_replicate_is_tolerated(experiment):
    add_standard(experiment, "NC-9", ["HBsAg", "DAPI"])
    add_standard(experiment, "NC10", ["HBsAg", "DAPI"])

    session = Session.open(experiment.directory)
    selection = session.select("HBsAg")

    assert set(selection.image_ids) == {"NC-9", "NC10"}
    assert {(r["group"], r["replicate"]) for r in session.cells()} == {("NC", 9), ("NC", 10)}
    (warning,) = session.warnings
    assert "NC10_HBsAg_DAPI.tif" in warning


def test_digits_in_the_group_stay_in_the_group_when_there_is_a_hyphen(experiment):
    add_standard(experiment, "IFNa1000-3", ["HBsAg", "DAPI"])

    session = Session.open(experiment.directory)
    session.select("HBsAg")

    assert (session.cells()[0]["group"], session.cells()[0]["replicate"]) == ("IFNa1000", 3)
    assert session.warnings == []


def test_finds_every_experiment_below_a_directory(tmp_path):
    from conftest import ExperimentBuilder

    for name in ("b", "a/nested", ".hidden"):
        directory = tmp_path / name
        directory.mkdir(parents=True)
        add_standard(ExperimentBuilder(directory), "NC-1", ["HBsAg", "DAPI"])
    (tmp_path / "empty").mkdir()

    assert find_experiments(tmp_path) == [tmp_path / "a" / "nested", tmp_path / "b"]
    assert find_experiments(tmp_path / "b") == [tmp_path / "b"]
    assert find_experiments(tmp_path / "empty") == []


def test_mask_whose_name_contradicts_the_image_is_ignored_with_a_warning(experiment):
    add_standard(experiment, "NC-1", ["HBsAg", "CD63", "DAPI"])
    (experiment.directory / "NC-1_ch1_CD63.tif").rename(
        experiment.directory / "NC-1_ch1_LC3.tif"
    )

    session = Session.open(experiment.directory)

    assert session.selectable_markers() == ["HBsAg"]
    (warning,) = session.warnings
    assert "NC-1_ch1_LC3.tif" in warning


def test_selection_loads_only_images_containing_the_marker(experiment):
    add_standard(experiment, "INFa-1", ["HBsAg", "DQ-BSA", "DAPI"])
    add_standard(experiment, "NC-1", ["CD63", "DAPI"])

    session = Session.open(experiment.directory)
    selection = session.select("HBsAg")

    assert selection.image_ids == ["INFa-1"]
    assert {row["image_id"] for row in session.cells()} == {"INFa-1"}


def test_channels_align_by_marker_name_across_images(experiment):
    hbsag_a = np.full(SHAPE, 7, dtype=np.uint16)
    hbsag_b = np.full(SHAPE, 9, dtype=np.uint16)
    add_standard(experiment, "INFa-1", ["HBsAg", "DQ-BSA", "DAPI"], HBsAg=hbsag_a)
    add_standard(experiment, "NC-1", ["DQ-BSA", "HBsAg", "DAPI"], HBsAg=hbsag_b)

    selection = Session.open(experiment.directory).select("HBsAg")

    stack = selection.intensities["HBsAg"]
    assert stack.shape == (2, *SHAPE)
    assert (stack[selection.stack_index("INFa-1")] == 7).all()
    assert (stack[selection.stack_index("NC-1")] == 9).all()
    assert selection.cells.shape == (2, *SHAPE)


def test_intensity_metrics_match_hand_computed_values(experiment):
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[0:2, 0:3] = 1  # six positive pixels, all in cell 1
    experiment.add_image(
        "NC-1",
        {"HBsAg": ramp(), "DAPI": blank()},
        masks={"HBsAg": mask},
        cells=two_cells(SHAPE),
        nuclei=two_cells(SHAPE),
    )

    session = Session.open(experiment.directory)
    session.select("HBsAg")
    rows = {int(r["cell_id"]): r for r in session.cells()}

    # Cell 1 positive pixels: 0, 1, 2, 6, 7, 8
    assert rows[1]["mean_HBsAg"] == pytest.approx(4.0)
    assert rows[1]["median_HBsAg"] == pytest.approx(4.0)
    assert rows[1]["std_HBsAg"] == pytest.approx(math.sqrt(58 / 6))
    assert rows[1]["area_px_HBsAg"] == 6
    assert rows[1]["raw_int_den_HBsAg"] == pytest.approx(120.0)  # whole cell, mask ignored
    assert rows[1]["cell_area_px"] == 12
    assert rows[1]["centroid_x_px"] == pytest.approx(1.0)
    assert rows[1]["centroid_y_px"] == pytest.approx(1.5)

    # Cell 2 has no positive pixels: statistics are 0, RawIntDen still counts.
    assert (rows[2]["mean_HBsAg"], rows[2]["median_HBsAg"], rows[2]["std_HBsAg"]) == (0.0, 0.0, 0.0)
    assert rows[2]["area_px_HBsAg"] == 0
    assert rows[2]["raw_int_den_HBsAg"] == pytest.approx(156.0)


def test_metric_columns_are_named_after_the_marker(experiment):
    add_standard(experiment, "NC-1", ["HBsAg", "DAPI"])

    session = Session.open(experiment.directory)
    session.select("HBsAg")

    assert {
        "mean_HBsAg",
        "median_HBsAg",
        "std_HBsAg",
        "area_px_HBsAg",
        "raw_int_den_HBsAg",
    } <= set(session.cells()[0])


def test_intensity_plot_has_one_entry_per_group_and_points_keyed_by_cell(experiment):
    add_standard(experiment, "NC-1", ["HBsAg", "DAPI"], HBsAg=ramp())
    add_standard(experiment, "NC-2", ["HBsAg", "DAPI"], HBsAg=ramp())
    add_standard(experiment, "INFa-1", ["HBsAg", "DAPI"], HBsAg=ramp())

    session = Session.open(experiment.directory)
    session.select("HBsAg")
    (plot,) = session.plots()

    assert plot.groups == ("INFa", "NC")
    assert plot.categories == ("Mean", "Median", "Std")
    mean_points = [p for p in plot.points if p.category == 0]
    assert {p.cell for p in mean_points} == {
        ("NC-1", 1), ("NC-1", 2), ("NC-2", 1), ("NC-2", 2), ("INFa-1", 1), ("INFa-1", 2),
    }
    assert {p.group for p in mean_points if p.cell[0].startswith("NC")} == {"NC"}


def test_core_does_not_import_napari_or_qt():
    import subprocess
    import sys

    code = (
        "import sys, immu_selector.session, immu_selector.plots;"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('napari','qtpy','PyQt5','PyQt6','PySide2','PySide6')];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
