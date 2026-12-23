"""Smoke test: the dock widget wires a Session into a napari viewer."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import two_cells

pytest.importorskip("napari")


def wait_until(condition, timeout=20):
    import time

    from qtpy.QtWidgets import QApplication

    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)


def load_and_wait(widget):
    widget.load_button.click()
    wait_until(lambda: widget._worker is None)


def test_open_and_select_creates_layers_and_plot(make_napari_viewer, experiment):
    from immu_selector.widget import SelectorWidget

    shape = (4, 6)
    for image_id in ("NC-1", "INFa-1"):
        experiment.add_image(
            image_id,
            {"HBsAg": np.arange(24, dtype=np.uint16).reshape(shape), "DAPI": np.zeros(shape, np.uint16)},
            masks={"HBsAg": np.ones(shape)},
            cells=two_cells(shape),
            nuclei=two_cells(shape),
        )

    viewer = make_napari_viewer()
    widget = SelectorWidget(viewer)
    widget.open_directory(experiment.directory)
    assert widget.marker_combo.itemText(0) == "HBsAg"

    widget.load_selection("HBsAg")

    names = {layer.name for layer in viewer.layers}
    assert {"immu: DAPI", "immu: HBsAg", "immu: HBsAg mask", "immu: nuclei", "immu: cells"} <= names
    assert viewer.layers["immu: cells"].data.shape == (2, *shape)
    assert widget.figure.axes, "intensity plot was drawn"

    # Two plots, one at a time.
    title = lambda: widget.figure.get_suptitle()
    assert "intensity" in title()
    assert not widget.previous_button.isEnabled()
    widget.next_button.click()
    assert "distance" in title()
    assert widget.plot_combo.currentIndex() == 1
    assert not widget.next_button.isEnabled()
    widget.previous_button.click()
    assert "intensity" in title()
    widget.plot_combo.setCurrentIndex(1)
    assert "distance" in title()


def test_picker_switches_between_experiments(make_napari_viewer, tmp_path):
    from conftest import ExperimentBuilder
    from immu_selector.widget import SelectorWidget

    shape = (4, 6)
    for name, marker in (("exp_a", "HBsAg"), ("exp_b", "CD63")):
        directory = tmp_path / name
        directory.mkdir()
        ExperimentBuilder(directory).add_image(
            "NC-1",
            {marker: np.ones(shape, np.uint16), "DAPI": np.zeros(shape, np.uint16)},
            masks={marker: np.ones(shape)},
            cells=two_cells(shape),
        )
    (tmp_path / "empty").mkdir()

    viewer = make_napari_viewer()
    widget = SelectorWidget(viewer)
    widget.open_directory(tmp_path)
    combo = widget.experiment_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["exp_a", "exp_b"]
    assert widget.marker_combo.currentText() == "HBsAg"
    widget.load_selection("HBsAg")

    combo.setCurrentIndex(1)

    assert widget.session.directory == tmp_path / "exp_b"
    assert widget.marker_combo.currentText() == "CD63"
    assert not [l for l in viewer.layers if l.name.startswith("immu: ")]
    assert not widget.figure.axes

    widget.open_directory(tmp_path / "empty")
    assert widget.session is None
    assert "No Images found" in widget.status_label.text()


def test_pair_can_be_chosen_loaded_and_swapped(make_napari_viewer, experiment):
    from immu_selector.widget import SelectorWidget

    shape = (4, 6)
    ramp = np.arange(24, dtype=np.uint16).reshape(shape)
    experiment.add_image(
        "NC-1",
        {"HBsAg": ramp, "CD63": ramp + 1, "DAPI": np.zeros(shape, np.uint16)},
        masks={"HBsAg": np.ones(shape), "CD63": np.ones(shape)},
        cells=two_cells(shape),
        nuclei=two_cells(shape),
    )
    viewer = make_napari_viewer()
    widget = SelectorWidget(viewer)
    widget.open_directory(experiment.directory)
    assert not widget.swap_button.isEnabled()

    widget.marker_combo.setCurrentText("CD63")
    widget.partner_combo.setCurrentText("HBsAg")
    load_and_wait(widget)

    assert {"immu: CD63", "immu: HBsAg"} <= {layer.name for layer in viewer.layers}
    assert widget.plot_combo.count() == 8
    widget.plot_combo.setCurrentIndex(5)
    assert "CD63/HBsAg" in widget.figure.get_suptitle()

    widget.swap_button.click()

    assert widget.session.selection.markers == ("HBsAg", "CD63")
    assert widget.marker_combo.currentText() == "HBsAg"
    assert widget.partner_combo.currentText() == "CD63"
    assert "HBsAg/CD63" in widget.figure.get_suptitle()

    for index in range(widget.plot_combo.count()):
        widget.plot_combo.setCurrentIndex(index)
        widget.canvas.draw()
    (ax,) = widget.figure.axes
    assert (ax.get_xscale(), ax.get_yscale()) == ("log", "log")


@pytest.fixture
def linked(make_napari_viewer, experiment):
    """A loaded widget: 2 Images x 2 Cells; Cell values differ by column."""
    from immu_selector.widget import SelectorWidget

    shape = (40, 60)
    columns = np.tile(np.arange(60, dtype=np.uint16) * 10, (40, 1))
    for offset, image_id in enumerate(("INFa-1", "NC-1")):
        experiment.add_image(
            image_id,
            {"HBsAg": columns + 100 * offset, "DAPI": np.zeros(shape, np.uint16)},
            masks={"HBsAg": np.ones(shape)}, cells=two_cells(shape), nuclei=two_cells(shape),
        )
    viewer = make_napari_viewer()
    widget = SelectorWidget(viewer)
    widget.open_directory(experiment.directory)
    widget.load_selection("HBsAg")
    widget.canvas.draw()
    return viewer, widget


def click_plot(widget, collection, index):
    from matplotlib.backend_bases import MouseEvent

    x, y = collection.axes.transData.transform(collection.get_offsets()[index])
    event = MouseEvent("button_press_event", widget.canvas, x, y, 1)
    widget.canvas.callbacks.process("button_press_event", event)


def click_viewer(widget, position, *, drag=False):
    from types import SimpleNamespace

    event = SimpleNamespace(type="mouse_press", button=1, position=position)
    handler = widget._viewer_clicked(widget.viewer, event)
    next(handler)
    event.type = "mouse_move" if drag else "mouse_release"
    next(handler, None)


def highlighted(widget):
    return sum(len(ring.get_offsets()) for ring in widget.drawing._rings)


def test_clicking_a_point_moves_the_viewer_to_its_cell(linked):
    viewer, widget = linked
    collection, cells = widget.drawing._points[1]  # Mean panel, Group NC
    limits = collection.axes.get_xlim(), collection.axes.get_ylim()

    click_plot(widget, collection, cells.index(("NC-1", 2)))

    assert widget.session.selected_cell == ("NC-1", 2)
    assert viewer.dims.current_step[0] == 1
    assert tuple(viewer.camera.center[-2:]) == pytest.approx((19.5, 44.5))
    outline = viewer.layers["immu: selected Cell"]
    assert outline.data.sum() == 40 * 30
    assert outline.translate[0] == 1
    assert highlighted(widget) == 3  # Mean, Median, Std
    assert (collection.axes.get_xlim(), collection.axes.get_ylim()) == limits


def test_clicking_a_cell_highlights_its_points_in_every_plot(linked):
    viewer, widget = linked

    click_viewer(widget, (0.0, 10.2, 5.4))

    assert widget.session.selected_cell == ("INFa-1", 1)
    assert highlighted(widget) == 3
    widget.next_button.click()  # distance plot: no Marker outside the Nucleus, one point
    assert highlighted(widget) == 1
    assert "INFa-1, cell 1" in widget.cell_label.text()

    click_viewer(widget, (0.0, 10.0, 50.0), drag=True)
    assert widget.session.selected_cell == ("INFa-1", 1), "dragging only pans"
    click_viewer(widget, (0.0, 10.0, 50.0))
    assert widget.session.selected_cell == ("INFa-1", 2)
    assert highlighted(widget) == 1


def test_clicking_overlapping_points_selects_one_of_them(linked):
    _viewer, widget = linked
    collection, cells = widget.drawing._points[0]
    collection.set_offsets(np.repeat(collection.get_offsets()[:1], len(cells), axis=0))

    click_plot(widget, collection, 0)

    assert widget.session.selected_cell in cells


def test_a_click_only_hits_points_it_touches_even_on_the_axis_edge(linked):
    from matplotlib.backend_bases import MouseEvent

    _viewer, widget = linked
    collection, cells = widget.drawing._points[0]
    ax = collection.axes
    left = ax.bbox.x0
    bottom = ax.bbox.y0  # like a value of 0
    pixels = [(left + 10, bottom), (left + 25, bottom)]
    collection.set_offsets(ax.transData.inverted().transform(pixels))

    def hits(x, y):
        event = MouseEvent("button_press_event", widget.canvas, x, y, 1)
        return widget.drawing.cells_at(event)

    assert hits(left + 10, bottom - 1) == [cells[0]]
    assert hits(left + 25, bottom - 1) == [cells[1]]
    assert hits(left + 17.5, bottom + 20) == []


def test_x_and_the_button_toggle_the_selected_cell(linked):
    from qtpy.QtCore import Qt

    viewer, widget = linked
    cell = ("NC-1", 2)
    assert not widget.exclude_button.isEnabled()
    assert widget.exclude_shortcut.key().toString() == "X"
    assert widget.exclude_shortcut.context() == Qt.ShortcutContext.ApplicationShortcut
    other = widget.drawing._points[1]
    positions = dict(zip(other[1], map(tuple, other[0].get_offsets().tolist())))
    click_viewer(widget, (1.0, 10.0, 50.0))

    widget.exclude_shortcut.activated.emit()

    assert widget.session.excluded_cells() == [cell]
    grey = np.asarray(viewer.layers["immu: excluded Cells"].data)
    assert grey[1, :, 30:].all() and grey.sum() == 40 * 30
    assert highlighted(widget) == 0
    remaining = widget.drawing._points[1]
    assert remaining[1] == [("NC-1", 1)]
    assert tuple(remaining[0].get_offsets()[0]) == positions["NC-1", 1], "other points stay put"
    assert "excluded" in widget.cell_label.text()

    widget.exclude_button.click()

    assert widget.session.excluded_cells() == []
    assert np.asarray(viewer.layers["immu: excluded Cells"].data).sum() == 0
    assert highlighted(widget) == 3


def test_excluded_list_shows_and_restores_cells(linked):
    viewer, widget = linked
    assert widget.excluded_box.isHidden()
    for position in ((0.0, 5.0, 5.0), (1.0, 5.0, 5.0)):
        click_viewer(widget, position)
        widget.toggle_excluded()
    items = [widget.excluded_list.item(i) for i in range(widget.excluded_list.count())]
    assert [item.text() for item in items] == ["NC-1, cell 1", "INFa-1, cell 1"]
    assert not widget.excluded_box.isHidden()

    widget.excluded_list.itemClicked.emit(items[1])
    assert widget.session.selected_cell == ("INFa-1", 1)
    assert viewer.dims.current_step[0] == 0

    widget.load_selection("HBsAg")  # reloading keeps the shading
    assert np.asarray(viewer.layers["immu: excluded Cells"].data).sum() == 2 * 40 * 30

    widget.excluded_list.item(1).setSelected(True)
    widget.restore_button.click()
    assert widget.session.excluded_cells() == [("NC-1", 1)]
    assert viewer.layers["immu: excluded Cells"].data[0].sum() == 0


def test_reopening_restores_choice_and_exclusions(linked):
    viewer, widget = linked
    widget.select_cell(("NC-1", 2))
    widget.toggle_excluded()
    directory = widget.session.directory

    widget.open_directory(directory)

    assert widget.marker_combo.currentText() == "HBsAg"
    assert widget.excluded_list.count() == 1
    load_and_wait(widget)
    assert np.asarray(viewer.layers["immu: excluded Cells"].data).sum() == 40 * 30
    assert widget.status_label.text() == ""


def test_failed_save_is_shown(linked, monkeypatch):
    _viewer, widget = linked

    def fail(*_args):
        raise PermissionError("read-only")

    monkeypatch.setattr("immu_selector.session.save_progress", fail)
    widget.select_cell(("NC-1", 2))
    widget.toggle_excluded()
    assert "could not be saved" in widget.status_label.text()

    monkeypatch.undo()
    widget.toggle_excluded()
    assert widget.status_label.text() == ""


def test_export_button_writes_results_and_asks_before_overwriting(linked, tmp_path_factory, monkeypatch):
    from immu_selector import widget as module

    _viewer, widget = linked
    out = tmp_path_factory.mktemp("results")
    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory", lambda *_: str(out))
    asked = []

    def answer_no(*args):
        asked.append(args)
        return module.QMessageBox.StandardButton.No

    monkeypatch.setattr(module.QMessageBox, "question", answer_no)

    widget.export_button.click()
    folder = widget.session.export_folder(out)
    csv_file = folder / "cells" / "NC-1.csv"
    assert "Exported to" in widget.status_label.text()
    assert csv_file.exists() and not asked

    csv_file.write_text("mine")
    widget.export_button.click()
    assert len(asked) == 1
    assert csv_file.read_text() == "mine"

    def locked(*_args, **_kwargs):
        raise PermissionError("in use")

    monkeypatch.setattr("immu_selector.session.write_export", locked)
    widget.export(out)
    assert "Export failed" in widget.status_label.text()

    widget.open_directory(out)
    assert not widget.export_button.isEnabled()


def test_loading_in_the_background_can_be_cancelled(linked, monkeypatch):
    import threading

    import immu_selector.session as session_module

    viewer, widget = linked
    gate, threads = threading.Event(), set()
    original = session_module._load_and_measure

    def slow(entry, markers):
        threads.add(threading.current_thread())
        assert gate.wait(20)
        return original(entry, markers)

    monkeypatch.setattr(session_module, "_load_and_measure", slow)

    widget.load_button.click()  # returns although nothing can finish yet
    wait_until(lambda: threads)
    assert threading.main_thread() not in threads
    assert not widget.loading_box.isHidden()
    for control in (widget.open_button, widget.load_button, widget.marker_combo, widget.export_button):
        assert not control.isEnabled()
    widget.toggle_excluded()  # nothing is loaded: must do nothing
    widget.cancel_button.click()
    gate.set()
    wait_until(lambda: widget._worker is None)

    assert widget.loading_box.isHidden()
    assert widget.session.selection is None
    assert not [l for l in viewer.layers if l.name.startswith("immu: ")]

    load_and_wait(widget)
    assert widget.session.selection.image_ids == ["INFa-1", "NC-1"]
    assert widget.progress_bar.value() == widget.progress_bar.maximum() == 2
    assert widget.export_button.isEnabled()


def test_failed_loading_is_reported_and_frees_the_controls(linked, monkeypatch):
    _viewer, widget = linked

    def broken(*_args):
        raise MemoryError("not enough")

    monkeypatch.setattr("immu_selector.session._load_and_measure", broken)
    monkeypatch.setattr("napari.utils.notifications.notification_manager.receive_error", lambda *_: None)
    load_and_wait(widget)

    assert "Loading failed: not enough" in widget.status_label.text()
    assert widget.load_button.isEnabled()


def test_long_warning_list_is_shortened(linked):
    _viewer, widget = linked
    widget._messages = [f"problem {i}" for i in range(20)]
    widget._show_messages("news")
    lines = widget.status_label.text().splitlines()
    assert lines[0] == "news" and len(lines) == 7 and "15 more" in lines[-1]
    assert widget.status_label.toolTip().splitlines()[-1] == "problem 19"
