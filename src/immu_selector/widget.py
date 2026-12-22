"""The napari dock widget: a thin layer over Session."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from immu_selector.experiment import find_experiments
from immu_selector.render import draw
from immu_selector.session import Selection, Session

if TYPE_CHECKING:
    import napari

LAYER_PREFIX = "immu: "


class SelectorWidget(QWidget):
    def __init__(self, napari_viewer: "napari.Viewer"):
        super().__init__()
        self.viewer = napari_viewer
        self.session: Session | None = None

        self.open_button = QPushButton("Open directory…")
        self.open_button.clicked.connect(self._choose_directory)
        self.directory_label = QLabel("No directory open")
        self.directory_label.setWordWrap(True)

        self.experiment_combo = QComboBox()
        self.experiment_combo.setEnabled(False)
        # Long folder names must not force the dock wide.
        self.experiment_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.experiment_combo.setMinimumContentsLength(20)
        self.experiment_combo.currentIndexChanged.connect(self._experiment_changed)
        experiment_row = QHBoxLayout()
        experiment_row.addWidget(QLabel("Experiment:"))
        experiment_row.addWidget(self.experiment_combo, stretch=1)

        self.marker_combo = QComboBox()
        self.load_button = QPushButton("Load")
        self.load_button.clicked.connect(self._load_clicked)
        selection_row = QHBoxLayout()
        selection_row.addWidget(QLabel("Marker:"))
        selection_row.addWidget(self.marker_combo, stretch=1)
        selection_row.addWidget(self.load_button)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)

        self.figure = Figure(figsize=(6, 4))
        self.canvas = FigureCanvasQTAgg(self.figure)

        layout = QVBoxLayout(self)
        layout.addWidget(self.open_button)
        layout.addWidget(self.directory_label)
        layout.addLayout(experiment_row)
        layout.addLayout(selection_row)
        layout.addWidget(self.status_label)
        layout.addWidget(self.canvas, stretch=1)
        self._set_selection_enabled(False)

    # --- actions (public so tests can drive them without dialogs) ---

    def open_directory(self, directory: str | Path) -> None:
        """List the Experiments at or below `directory` and open the first."""
        directory = Path(directory)
        experiments = find_experiments(directory)
        self.directory_label.setText(str(directory))
        self.experiment_combo.blockSignals(True)
        self.experiment_combo.clear()
        for path in experiments:
            label = directory.name if path == directory else str(path.relative_to(directory))
            self.experiment_combo.addItem(label, str(path))
        self.experiment_combo.blockSignals(False)
        self.experiment_combo.setEnabled(len(experiments) > 1)
        if experiments:
            self.open_experiment(experiments[0])
        else:
            self._reset()
            self._show_warnings(["No Images found in this directory or its subfolders."])

    def open_experiment(self, directory: str | Path) -> None:
        self._reset()
        self.session = Session.open(directory)
        self.marker_combo.addItems(self.session.selectable_markers())
        self._set_selection_enabled(self.marker_combo.count() > 0)
        messages = self.session.warnings
        if self.marker_combo.count() == 0:
            messages.insert(
                0, f"{self.session.image_count} Image(s) found, but no Marker masks (_ch<N>_<Marker>) yet."
            )
        self._show_warnings(messages)

    def load_selection(self, marker: str) -> Selection:
        assert self.session is not None, "open an Experiment first"
        selection = self.session.select(marker)
        self._show_layers(selection)
        self._show_plot(selection, 0)
        self._show_warnings(self.session.warnings + selection.warnings)
        return selection

    # --- internals ---

    def _choose_directory(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Open directory")
        if directory:
            self.open_directory(directory)

    def _experiment_changed(self, index: int) -> None:
        if index >= 0:
            self.open_experiment(self.experiment_combo.itemData(index))

    def _reset(self) -> None:
        """Drop everything belonging to the previously open Experiment."""
        self.session = None
        self.marker_combo.clear()
        self._set_selection_enabled(False)
        self._remove_layers()
        self.figure.clear()
        self.canvas.draw_idle()

    def _load_clicked(self) -> None:
        marker = self.marker_combo.currentText()
        if marker:
            self.load_selection(marker)

    def _set_selection_enabled(self, enabled: bool) -> None:
        self.marker_combo.setEnabled(enabled)
        self.load_button.setEnabled(enabled)

    def _show_warnings(self, warnings: list[str]) -> None:
        self.status_label.setText("\n".join(warnings))

    def _remove_layers(self) -> None:
        for layer in [l for l in self.viewer.layers if l.name.startswith(LAYER_PREFIX)]:
            self.viewer.layers.remove(layer)

    def _show_layers(self, selection: Selection) -> None:
        self._remove_layers()
        if not selection.image_ids:
            return
        if selection.nuclear is not None:
            self.viewer.add_image(
                selection.nuclear, name=f"{LAYER_PREFIX}DAPI", colormap="blue", blending="additive"
            )
        for marker in selection.markers:
            self.viewer.add_image(
                selection.intensities[marker],
                name=f"{LAYER_PREFIX}{marker}",
                colormap="green",
                blending="additive",
            )
            self.viewer.add_labels(
                selection.masks[marker].astype("uint8"),
                name=f"{LAYER_PREFIX}{marker} mask",
                opacity=0.3,
                visible=False,
            )
        cells = self.viewer.add_labels(selection.cells, name=f"{LAYER_PREFIX}cells", opacity=0.4)
        cells.contour = 1

    def _show_plot(self, selection: Selection, index: int) -> None:
        if selection.plots:
            draw(self.figure, selection.plots[index], selection.style)
        else:
            self.figure.clear()
        self.canvas.draw_idle()
