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

        self.open_button = QPushButton("Open Experiment…")
        self.open_button.clicked.connect(self._choose_directory)
        self.directory_label = QLabel("No Experiment open")
        self.directory_label.setWordWrap(True)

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
        layout.addLayout(selection_row)
        layout.addWidget(self.status_label)
        layout.addWidget(self.canvas, stretch=1)
        self._set_selection_enabled(False)

    # --- actions (public so tests can drive them without dialogs) ---

    def open_directory(self, directory: str | Path) -> None:
        self.session = Session.open(directory)
        self.directory_label.setText(str(self.session.directory))
        self.marker_combo.clear()
        self.marker_combo.addItems(self.session.selectable_markers())
        self._set_selection_enabled(self.marker_combo.count() > 0)
        self._show_warnings(self.session.warnings)

    def load_selection(self, marker: str) -> Selection:
        assert self.session is not None, "open an Experiment first"
        selection = self.session.select(marker)
        self._show_layers(selection)
        self._show_plot(selection, 0)
        self._show_warnings(self.session.warnings + selection.warnings)
        return selection

    # --- internals ---

    def _choose_directory(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Open Experiment directory")
        if directory:
            self.open_directory(directory)

    def _load_clicked(self) -> None:
        marker = self.marker_combo.currentText()
        if marker:
            self.load_selection(marker)

    def _set_selection_enabled(self, enabled: bool) -> None:
        self.marker_combo.setEnabled(enabled)
        self.load_button.setEnabled(enabled)

    def _show_warnings(self, warnings: list[str]) -> None:
        self.status_label.setText("\n".join(warnings))

    def _show_layers(self, selection: Selection) -> None:
        for layer in [l for l in self.viewer.layers if l.name.startswith(LAYER_PREFIX)]:
            self.viewer.layers.remove(layer)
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
