"""Behaviour of the Session, driven through its public interface only."""

from __future__ import annotations

import math

import numpy as np
import pytest
import tifffile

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
    plot = session.plots()[0]

    assert plot.groups == ("INFa", "NC")
    assert plot.categories == ("Mean", "Median", "Std")
    mean_points = [p for p in plot.points if p.category == 0]
    assert {p.cell for p in mean_points} == {
        ("NC-1", 1), ("NC-1", 2), ("NC-2", 1), ("NC-2", 2), ("INFa-1", 1), ("INFa-1", 2),
    }
    assert {p.group for p in mean_points if p.cell[0].startswith("NC")} == {"NC"}


def distance_image(experiment, image_id, pixel_size_um):
    """Cell 1 (left 8 columns) holds Nucleus 5 in column 0. Marker components
    in Cell 1: 1 px at distance 3 px, and 3 px centred at distance 6 px."""
    shape = (5, 16)
    cells = two_cells(shape)
    nuclei = np.zeros(shape, np.uint16)
    nuclei[:, 0] = 5
    nuclei[0:2, 9] = 6  # two Nuclei in Cell 2
    nuclei[3:5, 9] = 7
    mask = np.zeros(shape, np.uint8)
    mask[0, 3] = 1
    mask[2:5, 6] = 1
    mask[2, 12] = 1
    experiment.add_image(
        image_id,
        {"HBsAg": np.ones(shape, np.uint16), "DAPI": np.zeros(shape, np.uint16)},
        masks={"HBsAg": mask}, cells=cells, nuclei=nuclei, pixel_size_um=pixel_size_um,
    )


def test_nucleus_distance_is_area_weighted_in_each_images_own_pixel_size(experiment):
    distance_image(experiment, "NC-1", 0.5)
    distance_image(experiment, "NC-2", 2.0)

    session = Session.open(experiment.directory)
    session.select("HBsAg")
    rows = {(r["image_id"], int(r["cell_id"])): r for r in session.cells()}

    in_pixels = (1 * 3 + 3 * 6) / 4
    assert rows["NC-1", 1]["nucleus_id"] == 5
    assert rows["NC-1", 1]["median_distance_HBsAg"] == pytest.approx(in_pixels * 0.5)
    assert rows["NC-2", 1]["median_distance_HBsAg"] == pytest.approx(in_pixels * 2.0)
    # Cell 2 holds two Nuclei: ambiguous, so both stay blank.
    assert rows["NC-1", 2]["nucleus_id"] is None
    assert rows["NC-1", 2]["median_distance_HBsAg"] is None

    plot = session.plots()[1]
    assert plot.key == "distance_HBsAg_nucleus"
    assert {p.cell for p in plot.points} == {("NC-1", 1), ("NC-2", 1)}


def test_nucleus_crossing_the_cell_border_or_absent_leaves_the_distance_blank(experiment):
    nuclei = np.zeros(SHAPE, np.uint16)
    nuclei[1, 2:4] = 1  # straddles Cells 1 and 2
    experiment.add_image(
        "NC-1", {"HBsAg": ramp(), "DAPI": blank()},
        masks={"HBsAg": np.ones(SHAPE)}, cells=two_cells(SHAPE), nuclei=nuclei,
    )

    session = Session.open(experiment.directory)
    session.select("HBsAg")

    assert [(r["nucleus_id"], r["median_distance_HBsAg"]) for r in session.cells()] == [(None, None)] * 2


def test_cell_without_marker_signal_keeps_its_nucleus_but_has_no_distance(experiment):
    experiment.add_image(
        "NC-1", {"HBsAg": ramp(), "DAPI": blank()},
        masks={"HBsAg": np.zeros(SHAPE)}, cells=two_cells(SHAPE), nuclei=two_cells(SHAPE),
    )

    session = Session.open(experiment.directory)
    session.select("HBsAg")

    assert [(r["nucleus_id"], r["median_distance_HBsAg"]) for r in session.cells()] == [(1, None), (2, None)]


@pytest.mark.parametrize("missing", ["pixel size", "nuclei"])
def test_image_without_distance_inputs_still_loads_with_a_warning(experiment, missing):
    experiment.add_image(
        "NC-1", {"HBsAg": ramp(), "DAPI": blank()},
        masks={"HBsAg": np.ones(SHAPE)}, cells=two_cells(SHAPE),
        nuclei=None if missing == "nuclei" else two_cells(SHAPE),
        pixel_size_um=None if missing == "pixel size" else 1.0,
    )

    session = Session.open(experiment.directory)
    selection = session.select("HBsAg")

    assert selection.image_ids == ["NC-1"]
    (warning,) = selection.warnings
    assert "no nucleus distance" in warning
    assert all(r["median_distance_HBsAg"] is None for r in session.cells())


def pair_image(experiment, image_id="NC-1"):
    """Cell 1 (left 3 columns): A positive in row 0, B in rows 0-1, so IoU is
    3/6. Cell 2 has no B at all."""
    a, b = np.zeros(SHAPE, np.uint16), np.zeros(SHAPE, np.uint16)
    a[0, :3] = [10, 20, 30]
    a[3, :3] = 999  # outside A's mask: must not count
    b[0, :3] = [2, 4, 6]
    b[1, :3] = 4
    a[0, 3:] = 8
    mask_a, mask_b = np.zeros(SHAPE), np.zeros(SHAPE)
    mask_a[0] = 1
    mask_b[0:2, :3] = 1
    experiment.add_image(
        image_id, {"A": a, "B": b, "DAPI": blank()},
        masks={"A": mask_a, "B": mask_b}, cells=two_cells(SHAPE), nuclei=two_cells(SHAPE),
    )


def test_pair_metrics_match_hand_computed_values(experiment):
    pair_image(experiment)

    session = Session.open(experiment.directory)
    session.select(("A", "B"))
    one, two = session.cells()

    # Filtered pixels of Cell 1: A = 10 20 30 + nine 0s, B = 2 4 6 4 4 4 + six 0s.
    x = [10, 20, 30] + [0] * 9
    y = [2, 4, 6, 4, 4, 4] + [0] * 6
    mx, my = sum(x) / 12, sum(y) / 12
    pearson = sum((p - mx) * (q - my) for p, q in zip(x, y)) / math.sqrt(
        sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)
    )
    rx = [10, 11, 12] + [5] * 9  # ranks, ties averaged
    ry = [7, 9.5, 12, 9.5, 9.5, 9.5] + [3.5] * 6
    spearman = sum((p - 6.5) * (q - 6.5) for p, q in zip(rx, ry)) / math.sqrt(
        sum((p - 6.5) ** 2 for p in rx) * sum((q - 6.5) ** 2 for q in ry)
    )
    assert one["IoU_A_B"] == pytest.approx(0.5)
    assert one["Pearson_A_B"] == pytest.approx(pearson)
    assert one["Spearman_A_B"] == pytest.approx(spearman)
    assert one["ratio_A_B"] == pytest.approx(20 / 4)

    # Cell 2 has no B: B is constant 0 there, and its mean is 0.
    assert two["IoU_A_B"] == 0
    assert (two["Pearson_A_B"], two["Spearman_A_B"], two["ratio_A_B"]) == (None, None, None)


def test_swapping_a_pair_equals_selecting_it_the_other_way_round(experiment):
    pair_image(experiment)
    session = Session.open(experiment.directory)
    session.select(("A", "B"))

    swapped = session.swap()
    rows, keys = session.cells(), [p.key for p in session.plots()]

    fresh = session.select(("B", "A"))
    assert swapped.markers == fresh.markers == ("B", "A")
    assert rows == session.cells()
    assert keys == [p.key for p in session.plots()]
    assert rows[0]["ratio_B_A"] == pytest.approx(4 / 20)
    assert "ratio_A_B" not in rows[0]


def test_pair_loads_only_images_with_both_markers_and_offers_all_plots(experiment):
    pair_image(experiment)
    add_standard(experiment, "NC-2", ["A", "DAPI"])
    add_standard(experiment, "NC-3", ["C", "DAPI"])

    session = Session.open(experiment.directory)
    selection = session.select(("A", "B"))

    assert session.partners("A") == ["B"]
    assert session.partners("C") == []
    assert selection.image_ids == ["NC-1"]
    assert [p.key for p in session.plots()] == [
        "intensity_A", "intensity_B", "distance_A_nucleus", "distance_B_nucleus",
        "colocalization_A_B", "ratio_A_B", "scatter_mean_A_B", "scatter_mean_A_B_log",
    ]


@pytest.mark.parametrize("markers", [("A", "C"), ("A", "A"), ("A", "B", "C"), ()])
def test_impossible_selections_are_refused(experiment, markers):
    pair_image(experiment)
    add_standard(experiment, "NC-3", ["C", "DAPI"])

    with pytest.raises(ValueError):
        Session.open(experiment.directory).select(markers)


def constant_cells_image(experiment, image_id, a_values, b_values):
    """One Cell per column; A and B are constant within each Cell. A value of
    0 leaves that Marker's mask empty there."""
    shape = (2, len(a_values))
    a = np.tile(np.array(a_values, np.uint16), (2, 1))
    b = np.tile(np.array(b_values, np.uint16), (2, 1))
    cells = np.tile(np.arange(1, shape[1] + 1, dtype=np.uint16), (2, 1))
    experiment.add_image(
        image_id, {"A": a, "B": b, "DAPI": np.zeros(shape, np.uint16)},
        masks={"A": a > 0, "B": b > 0}, cells=cells, nuclei=cells,
    )


def test_scatter_has_a_fitted_series_per_group_without_zero_mean_cells(experiment):
    # y = 2x + 1 for NC; y = 3 * x^2 for P3C, a straight line in log-log.
    constant_cells_image(experiment, "NC-1", [1, 2, 5, 0, 7], [3, 5, 11, 9, 0])
    constant_cells_image(experiment, "P3C-1", [1, 2, 4], [3, 12, 48])

    session = Session.open(experiment.directory)
    session.select(("A", "B"))
    plots = {p.key: p for p in session.plots()}
    linear, log = plots["scatter_mean_A_B"], plots["scatter_mean_A_B_log"]

    nc, p3c = linear.series
    assert (nc.group, p3c.group) == ("NC", "P3C")
    assert {(p.x, p.y, p.cell) for p in nc.points} == {
        (1, 3, ("NC-1", 1)), (2, 5, ("NC-1", 2)), (5, 11, ("NC-1", 3)),
    }
    assert (nc.fit.slope, nc.fit.intercept) == (pytest.approx(2), pytest.approx(1))
    assert (nc.fit.x_min, nc.fit.x_max) == (1, 5)
    assert nc.pearson_r == pytest.approx(1)

    fit = log.series[1].fit
    assert (fit.slope, 10**fit.intercept) == (pytest.approx(2), pytest.approx(3))
    x, y = fit.curve()
    assert y == pytest.approx(3 * x**2)
    assert log.series[1].pearson_r == p3c.pearson_r
    assert len(linear.points) == len(log.points) == 6


def test_correlation_table_matches_scipy_and_is_blank_when_undefined(experiment):
    from scipy import stats

    a, b = [1, 2, 5, 9, 4], [3, 9, 4, 20, 8]
    constant_cells_image(experiment, "NC-1", a + [0], b + [5])
    constant_cells_image(experiment, "P3C-1", [1, 2], [3, 4])  # too few Cells
    constant_cells_image(experiment, "Rapa-1", [1, 2, 3], [4, 4, 4])  # constant

    session = Session.open(experiment.directory)
    session.select(("A", "B"))
    nc, p3c, rapa = session.correlations()

    assert (nc["marker_x"], nc["marker_y"], nc["group"]) == ("A", "B", "NC")
    assert (nc["n_cells_total"], nc["n_cells_used"]) == (6, 5)
    pearson, spearman = stats.pearsonr(a, b), stats.spearmanr(a, b)
    assert nc["pearson_r"] == pytest.approx(pearson.statistic)
    assert nc["pearson_p"] == pytest.approx(pearson.pvalue)
    assert nc["spearman_rho"] == pytest.approx(spearman.statistic)
    assert nc["spearman_p"] == pytest.approx(spearman.pvalue)
    for row in (p3c, rapa):
        assert [row[k] for k in ("pearson_r", "pearson_p", "spearman_rho", "spearman_p")] == [None] * 4

    session.select("A")
    assert session.correlations() == []


def test_selected_cell_follows_the_current_selection(experiment):
    add_standard(experiment, "NC-1", ["A", "B", "DAPI"])
    add_standard(experiment, "NC-2", ["A", "DAPI"])
    session = Session.open(experiment.directory)
    selection = session.select("A")
    assert session.selected_cell is None

    cell = selection.cell_at(selection.stack_index("NC-2"), 0, 5)
    assert cell == ("NC-2", 2)
    session.select_cell(cell)
    assert session.selected_cell == ("NC-2", 2)
    with pytest.raises(ValueError):
        session.select_cell(("NC-2", 99))
    assert session.selected_cell == ("NC-2", 2)

    session.select("B")  # NC-2 has no B
    assert session.selected_cell is None


def test_no_cell_on_background_or_outside_the_stack(experiment):
    cells = two_cells(SHAPE)
    cells[0, 0] = 0
    experiment.add_image("NC-1", {"A": ramp(), "DAPI": blank()}, masks={"A": np.ones(SHAPE)}, cells=cells)

    selection = Session.open(experiment.directory).select("A")

    assert selection.cell_at(0, 0, 0) is None
    assert selection.cell_at(0, 0, 1) == ("NC-1", 1)
    for outside in ((1, 0, 0), (0, -1, 0), (0, 4, 0), (0, 0, 6)):
        assert selection.cell_at(*outside) is None


def test_excluded_cell_leaves_plots_and_statistics_until_included_again(experiment):
    constant_cells_image(experiment, "NC-1", [1, 2, 5, 9], [3, 9, 4, 20])
    session = Session.open(experiment.directory)
    session.select(("A", "B"))
    plots, table = session.plots(), session.correlations()
    cell = ("NC-1", 4)

    session.exclude(cell)

    assert session.excluded_cells() == [cell]
    assert all(cell not in {p.cell for p in plot.points} for plot in session.plots())
    assert (session.correlations()[0]["n_cells_total"], session.correlations()[0]["n_cells_used"]) == (3, 3)
    assert session.plots()[-2].series[0].fit != plots[-2].series[0].fit
    assert {int(r["cell_id"]): r["excluded"] for r in session.cells()} == {1: False, 2: False, 3: False, 4: True}

    session.include(cell)

    assert session.excluded_cells() == []
    assert (session.plots(), session.correlations()) == (plots, table)


def test_exclusion_holds_under_every_selection(experiment):
    constant_cells_image(experiment, "NC-1", [1, 2, 5], [3, 9, 4])
    add_standard(experiment, "NC-2", ["C", "DAPI"])
    cell = ("NC-1", 2)
    session = Session.open(experiment.directory)
    session.select("A")
    session.exclude(cell)

    session.select(("A", "B"))
    session.swap()
    assert all(cell not in {p.cell for p in plot.points} for plot in session.plots())

    session.select("C")  # the Cell's Image isn't loaded, its exclusion remains
    assert session.excluded_cells() == [cell]
    with pytest.raises(ValueError):
        session.exclude(("NC-1", 1))
    session.include(cell)
    session.select("B")
    assert cell in {p.cell for p in session.plots()[0].points}


def test_progress_survives_reopening(experiment):
    constant_cells_image(experiment, "NC-1", [1, 2, 5, 9], [3, 9, 4, 20])
    folder = experiment.directory / ".immu_selector"
    before = set(experiment.directory.iterdir())
    session = Session.open(experiment.directory)
    assert (session.last_markers, session.excluded_cells()) == ((), [])
    assert not folder.exists(), "opening alone writes nothing"

    session.select(("A", "B"))
    session.swap()
    session.exclude(("NC-1", 4))
    session.exclude(("NC-1", 2))
    session.exclude(("NC-1", 3))
    session.include(("NC-1", 4))

    again = Session.open(experiment.directory)
    assert again.last_markers == ("B", "A")
    assert again.excluded_cells() == [("NC-1", 2), ("NC-1", 3)]
    assert again.warnings == []
    selection = again.select(again.last_markers)
    assert selection.warnings == []
    assert {p.cell for p in again.plots()[0].points} == {("NC-1", 1), ("NC-1", 4)}
    assert [p.name for p in folder.iterdir()] == ["session.json"]
    assert set(experiment.directory.iterdir()) - before == {folder}


def test_last_selection_is_ignored_when_no_longer_possible(experiment):
    add_standard(experiment, "NC-1", ["A", "B", "DAPI"])
    Session.open(experiment.directory).select(("A", "B"))
    (experiment.directory / "NC-1_ch1_B.tif").unlink()

    assert Session.open(experiment.directory).last_markers == ()


@pytest.mark.parametrize("content", ["{ broken", "[]", '{"version": 99}', '{"version": 1, "selection": []}'])
def test_unreadable_session_file_is_reported_and_kept(experiment, content):
    add_standard(experiment, "NC-1", ["A", "DAPI"])
    folder = experiment.directory / ".immu_selector"
    folder.mkdir()
    (folder / "session.json").write_text(content)

    session = Session.open(experiment.directory)
    assert "session.json" in session.warnings[0]
    assert (folder / "session.json").read_text() == content

    session.select("A")
    assert (folder / "session.unreadable-1.json").read_text() == content
    assert Session.open(experiment.directory).last_markers == ("A",)


def test_failed_save_is_reported_and_the_next_change_tries_again(experiment):
    add_standard(experiment, "NC-1", ["A", "DAPI"])
    blocker = experiment.directory / ".immu_selector"
    session = Session.open(experiment.directory)
    blocker.write_text("a file where the folder should be")

    session.select("A")
    assert "could not be saved" in session.save_error

    blocker.unlink()
    session.exclude(("NC-1", 1))
    assert session.save_error is None
    assert Session.open(experiment.directory).excluded_cells() == [("NC-1", 1)]


def test_exclusions_are_questioned_after_the_segmentation_changed(experiment):
    add_standard(experiment, "NC-1", ["A", "DAPI"])
    session = Session.open(experiment.directory)
    session.select("A")
    session.exclude(("NC-1", 1))
    experiment.add_image(  # Cells 1 and 2 trade places
        "NC-1", {"A": blank(), "DAPI": blank()},
        masks={"A": np.ones(SHAPE)}, cells=3 - two_cells(SHAPE), nuclei=two_cells(SHAPE),
    )

    (warning,) = Session.open(experiment.directory).select("A").warnings

    assert "NC-1 cell 1" in warning


def read_csv(path):
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_pair_export_writes_cells_plots_and_correlations(experiment, tmp_path_factory):
    pair_image(experiment, "NC-1")
    constant_cells_image(experiment, "P3C-1", [1, 2, 5, 9], [3, 9, 4, 20])
    out = tmp_path_factory.mktemp("results")
    session = Session.open(experiment.directory)
    session.select(("A", "B"))
    session.exclude(("P3C-1", 4))
    before = {p: p.stat().st_mtime_ns for p in experiment.directory.rglob("*")}

    folder = session.export(out)

    assert folder == out / experiment.directory.name / "A_B"
    assert {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} == {
        "cells/NC-1.csv", "cells/P3C-1.csv", "cell_correlation.csv",
        *(f"plots/{plot.key}.png" for plot in session.plots()),
    }
    assert {p: p.stat().st_mtime_ns for p in experiment.directory.rglob("*")} == before

    one, two = read_csv(folder / "cells" / "NC-1.csv")
    assert list(one) == [
        "cell_id", "nucleus_id", "centroid_x_px", "centroid_y_px", "cell_area_px",
        "mean_A", "median_A", "std_A", "area_px_A", "raw_int_den_A",
        "mean_B", "median_B", "std_B", "area_px_B", "raw_int_den_B",
        "IoU_A_B", "Pearson_A_B", "Spearman_A_B",
        "median_distance_A", "median_distance_B", "ratio_A_B", "excluded",
    ]
    assert (one["cell_id"], one["nucleus_id"], one["cell_area_px"], one["area_px_A"]) == ("1", "1", "12", "3")
    assert (one["mean_A"], one["std_A"], one["ratio_A_B"]) == ("20.000", "8.165", "5.000")
    assert (two["Pearson_A_B"], two["ratio_A_B"]) == ("", "")
    excluded = [row["excluded"] for row in read_csv(folder / "cells" / "P3C-1.csv")]
    assert excluded == ["false", "false", "false", "true"]

    nc, p3c = read_csv(folder / "cell_correlation.csv")
    assert (p3c["group"], p3c["n_cells_total"], p3c["n_cells_used"]) == ("P3C", "3", "3")
    assert p3c["pearson_r"] == f"{session.correlations()[1]['pearson_r']:.4g}"
    assert nc["pearson_r"] == ""


def test_single_marker_export_has_no_pair_results(experiment, tmp_path_factory):
    pair_image(experiment)
    out = tmp_path_factory.mktemp("results")
    session = Session.open(experiment.directory)
    with pytest.raises(ValueError):
        session.export(out)
    session.select("A")

    folder = session.export(out)

    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    assert files == {"cells/NC-1.csv", "plots/intensity_A.png", "plots/distance_A_nucleus.png"}
    columns = set(read_csv(folder / "cells" / "NC-1.csv")[0])
    assert not any("B" in column or column.startswith(("IoU", "ratio")) for column in columns)


def test_stacks_pad_smaller_images_and_index_like_arrays(experiment):
    small, large = (4, 6), (7, 8)
    for image_id, shape, value in (("NC-1", small, 5), ("NC-2", large, 9)):
        experiment.add_image(
            image_id, {"A": np.full(shape, value, np.uint16), "DAPI": np.zeros(shape, np.uint16)},
            masks={"A": np.ones(shape)}, cells=np.full(shape, 3), nuclei=np.full(shape, 2),
        )
    selection = Session.open(experiment.directory).select("A")

    for stack, first, second in (
        (selection.intensities["A"], 5, 9), (selection.cells, 3, 3), (selection.masks["A"], 1, 1)
    ):
        expected = np.zeros((2, *large), int)
        expected[0, :4, :6], expected[1] = first, second
        assert stack.shape == expected.shape and stack.size == expected.size
        keys = (0, -1, (0, 3, 5), (1, slice(1, 3)), slice(None), (slice(0, 1), 2), (slice(None), slice(2, 6), 7))
        for key in keys:
            np.testing.assert_array_equal(stack[key], expected[key])
        with pytest.raises(IndexError):
            stack[2]
    assert selection.cell_at(0, 5, 0) is None


def test_image_that_became_unreadable_is_shown_blank_with_a_warning(experiment):
    add_standard(experiment, "NC-1", ["A", "DAPI"], A=np.full(SHAPE, 7, np.uint16))
    session = Session.open(experiment.directory)
    selection = session.select("A")
    (path,) = experiment.directory.glob("NC-1_A_DAPI*")
    content = path.read_bytes()
    path.unlink()

    with pytest.warns(UserWarning, match="NC-1_A_DAPI"):
        assert not selection.intensities["A"][0].any()
    assert len(session.cells()) == 2, "measurements don't need the file"

    path.write_bytes(content)
    assert (selection.intensities["A"][0] == 7).all()


def two_images(experiment, shape=(16, 18), channels=("A", "DAPI"), **changes):
    """NC-1 is fine; NC-2 has `changes`. Returns the path of NC-2."""
    parts = {"masks": {"A": np.ones(shape)}, "cells": two_cells(shape), "nuclei": two_cells(shape)}
    image = np.random.default_rng(0).integers(1, 900, shape).astype(np.uint16)
    experiment.add_image("NC-1", {"A": image, "DAPI": image}, **parts)
    return experiment.add_image("NC-2", {name: image for name in channels}, **{**parts, **changes})


def warnings_after_selecting(experiment, image_ids, markers="A"):
    session = Session.open(experiment.directory)
    selection = session.select(markers)
    assert selection.image_ids == image_ids
    assert {row["image_id"] for row in session.cells()} <= set(image_ids)
    return session.warnings + selection.warnings


def test_image_without_a_needed_segmentation_is_skipped_and_named(experiment):
    two_images(experiment, cells=None)
    (warning,) = warnings_after_selecting(experiment, ["NC-1"])
    assert "NC-2_A_DAPI.tif" in warning and "NC-2_cell" in warning

    two_images(experiment)
    (experiment.directory / "NC-2_ch0_A.tif").unlink()
    (warning,) = warnings_after_selecting(experiment, ["NC-1"])
    assert "NC-2_A_DAPI.tif" in warning and "no mask for A" in warning


def test_images_without_the_marker_are_not_reported(experiment):
    add_standard(experiment, "NC-1", ["A", "B", "DAPI"])
    add_standard(experiment, "NC-2", ["B", "DAPI"])
    assert warnings_after_selecting(experiment, ["NC-1"]) == []
    assert warnings_after_selecting(experiment, ["NC-1"], ("A", "B")) == []


@pytest.mark.parametrize("name", ["NC-2_A_DAPI.tif", "NC-2_ch0_A.tif", "NC-2_cell.tif", "NC-2_nucleus.tif"])
@pytest.mark.parametrize("damage", ["empty", "garbage", "cut"])
def test_damaged_file_only_costs_its_own_image(experiment, name, damage):
    two_images(experiment)
    path = experiment.directory / name
    content = path.read_bytes()
    path.write_bytes({"empty": b"", "garbage": b"not a tiff", "cut": content[: len(content) // 3]}[damage])

    (warning,) = warnings_after_selecting(experiment, ["NC-1"])

    assert "NC-2_A_DAPI.tif" in warning


@pytest.mark.parametrize("which", ["_A_DAPI", "_ch0_A", "_cell", "_nucleus"])
def test_3d_files_are_rejected(experiment, which):
    path = two_images(experiment)
    leading = (5, 2) if path.stem.endswith(which) else (5,)
    tifffile.imwrite(
        experiment.directory / f"NC-2{which}.tif", np.zeros((*leading, 16, 18), np.uint16),
        photometric="minisblack",
    )
    (warning,) = warnings_after_selecting(experiment, ["NC-1"])
    assert "expected a 2D" in warning and "NC-2" in warning


def test_image_whose_name_lists_the_wrong_number_of_channels_is_skipped(experiment):
    path = two_images(experiment)
    path.rename(path.with_name("NC-2_A_red_DAPI.tif"))
    (warning,) = warnings_after_selecting(experiment, ["NC-1"])
    assert "name lists 3 channel(s)" in warning


def test_membrane_stain_is_not_a_marker_and_raises_no_warning(experiment):
    two_images(experiment, channels=("A", "β-catenin", "DAPI"))
    assert Session.open(experiment.directory).selectable_markers() == ["A"]
    assert warnings_after_selecting(experiment, ["NC-1", "NC-2"]) == []


def test_images_with_unusable_names_are_skipped_and_named(experiment):
    path = two_images(experiment)
    for name in ("NC_A_DAPI.tif", "NC-3_A_A.tif", "NC-4.tif", "NC-1_A_B.tif"):
        (experiment.directory / name).write_bytes(path.read_bytes())
    messages = warnings_after_selecting(experiment, ["NC-1", "NC-2"])
    # NC-1_A_B sorts before NC-1_A_DAPI, so it is the latter that repeats the ID.
    for expected in ("NC_A_DAPI.tif", "NC-3_A_A.tif", "NC-4.tif", "duplicate Image ID 'NC-1'"):
        assert any(expected in message for message in messages)


def test_tif_and_tiff_are_accepted_but_not_both_for_the_same_thing(experiment):
    two_images(experiment)
    for path in list(experiment.directory.glob("NC-2*.tif")):
        path.rename(path.with_suffix(".tiff"))
    assert warnings_after_selecting(experiment, ["NC-1", "NC-2"]) == []

    for name in ("NC-2_cell", "NC-2_ch0_A"):
        (experiment.directory / f"{name}.tif").write_bytes(b"other version")
        (experiment.directory / f"{name}.tif").write_bytes(
            (experiment.directory / f"{name}.tiff").read_bytes()
        )
    messages = warnings_after_selecting(experiment, ["NC-1", "NC-2"])
    assert len(messages) == 2 and all(m.startswith("ignored NC-2_") for m in messages)


def test_labels_saved_as_decimals_count_if_they_are_whole_numbers(experiment):
    two_images(experiment)
    path = experiment.directory / "NC-2_cell.tif"
    labels = two_cells((16, 18)).astype(np.float32)
    tifffile.imwrite(path, labels)
    assert warnings_after_selecting(experiment, ["NC-1", "NC-2"]) == []

    tifffile.imwrite(path, labels / 2)
    (warning,) = warnings_after_selecting(experiment, ["NC-1"])
    assert "whole numbers" in warning


def test_image_without_dapi_or_cells_loads_with_a_warning(experiment):
    two_images(experiment, channels=("A", "B"), cells=np.zeros((16, 18)))
    messages = warnings_after_selecting(experiment, ["NC-1", "NC-2"])
    assert any("NC-2: no DAPI" in m for m in messages)
    assert any("NC-2_cell.tif contains no Cells" in m for m in messages)
    selection = Session.open(experiment.directory).select("A")
    assert selection.nuclear[0].any() and not selection.nuclear[1].any()


def test_nothing_usable_leaves_an_empty_selection(experiment):
    from matplotlib.figure import Figure

    from immu_selector.render import draw

    two_images(experiment)
    for path in experiment.directory.glob("*_cell.tif"):
        path.unlink()
    session = Session.open(experiment.directory)
    selection = session.select("A")
    assert selection.image_ids == [] and len(selection.warnings) == 2
    for plot in session.plots():
        draw(Figure(figsize=(3, 5)), plot, selection.style)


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
