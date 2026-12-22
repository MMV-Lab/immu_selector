"""Smoke test: the dock widget wires a Session into a napari viewer."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import two_cells

pytest.importorskip("napari")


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
    assert {"immu: DAPI", "immu: HBsAg", "immu: HBsAg mask", "immu: cells"} <= names
    assert viewer.layers["immu: cells"].data.shape == (2, *shape)
    assert widget.figure.axes, "intensity plot was drawn"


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
