"""The napari dock widget: a thin layer over Session."""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from napari.qt.threading import GeneratorWorker, create_worker
from qtpy.QtCore import QTimer, Qt
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QShortcut,
    QVBoxLayout,
    QWidget,
)

from immu_selector.experiment import find_experiments
from immu_selector.render import Drawing, draw
from immu_selector.session import CellKey, Selection, Session

if TYPE_CHECKING:
    import napari

LAYER_PREFIX = "immu: "
MARKER_COLORMAPS = ("green", "magenta")
SELECTED_LAYER = f"{LAYER_PREFIX}selected Cell"
SELECTED_CONTOUR = 4
SHOWN_MESSAGES = 6
EXCLUDED_LAYER = f"{LAYER_PREFIX}excluded Cells"


class SelectorWidget(QWidget):
    def __init__(self, napari_viewer: "napari.Viewer"):
        super().__init__()
        self.viewer = napari_viewer
        self.session: Session | None = None
        self._messages: list[str] = []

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
        self.marker_combo.currentIndexChanged.connect(self._marker_changed)
        self.partner_combo = QComboBox()
        self.partner_combo.currentIndexChanged.connect(self._update_swap_button)
        self.swap_button = QPushButton("⇄")
        self.swap_button.setToolTip("Swap the order of the Marker pair")
        self.swap_button.clicked.connect(self.swap_markers)
        self.load_button = QPushButton("Load")
        self.load_button.clicked.connect(self._load_clicked)
        selection_row = QHBoxLayout()
        selection_row.addWidget(QLabel("Marker:"))
        selection_row.addWidget(self.marker_combo, stretch=1)
        selection_row.addWidget(self.swap_button)
        selection_row.addWidget(self.partner_combo, stretch=1)
        selection_row.addWidget(self.load_button)

        self._worker: GeneratorWorker | None = None
        self.progress_bar = QProgressBar()
        self.progress_bar.setFormat("Loading Image %v of %m")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel_loading)
        self.loading_box = QWidget()
        loading_row = QHBoxLayout(self.loading_box)
        loading_row.setContentsMargins(0, 0, 0, 0)
        loading_row.addWidget(self.progress_bar, stretch=1)
        loading_row.addWidget(self.cancel_button)
        self.loading_box.hide()

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)

        self.plot_combo = QComboBox()
        self.plot_combo.currentIndexChanged.connect(self._plot_changed)
        self.previous_button = QPushButton("◀")
        self.previous_button.setToolTip("Previous plot")
        self.previous_button.clicked.connect(lambda: self._step_plot(-1))
        self.next_button = QPushButton("▶")
        self.next_button.setToolTip("Next plot")
        self.next_button.clicked.connect(lambda: self._step_plot(1))
        plot_row = QHBoxLayout()
        plot_row.addWidget(self.previous_button)
        plot_row.addWidget(self.plot_combo, stretch=1)
        plot_row.addWidget(self.next_button)

        self.figure = Figure(figsize=(6, 4))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("button_press_event", self._plot_clicked)
        # The layout depends on the size, so redraw once resizing has paused.
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(200)
        self._resize_timer.timeout.connect(
            lambda: self._plot_changed(self.plot_combo.currentIndex())
        )
        self.canvas.mpl_connect("resize_event", lambda _event: self._resize_timer.start())
        self.drawing: Drawing | None = None
        self.cell_label = QLabel("")
        self.cell_label.setWordWrap(True)

        self.exclude_button = QPushButton()
        self.exclude_button.clicked.connect(self.toggle_excluded)
        # An application-wide shortcut works from the viewer and the plot alike,
        # and takes precedence over napari's own X on Labels layers. Text fields
        # still receive the letter.
        self.exclude_shortcut = QShortcut(QKeySequence("X"), self)
        self.exclude_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.exclude_shortcut.activated.connect(self.toggle_excluded)
        cell_row = QHBoxLayout()
        cell_row.addWidget(self.cell_label, stretch=1)
        cell_row.addWidget(self.exclude_button)

        self.excluded_label = QLabel("")
        self.excluded_list = QListWidget()
        self.excluded_list.setToolTip("Click a Cell to show it")
        self.excluded_list.setMaximumHeight(110)
        self.excluded_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.excluded_list.itemClicked.connect(self._excluded_item_clicked)
        self.excluded_list.itemSelectionChanged.connect(self._update_restore_button)
        self.restore_button = QPushButton("Restore")
        self.restore_button.setToolTip("Include the Cells marked in the list again")
        self.restore_button.clicked.connect(self._restore_clicked)
        self.excluded_box = QWidget()
        excluded_row = QHBoxLayout()
        excluded_row.addWidget(self.excluded_label, stretch=1)
        excluded_row.addWidget(self.restore_button)
        excluded_layout = QVBoxLayout(self.excluded_box)
        excluded_layout.setContentsMargins(0, 0, 0, 0)
        excluded_layout.addLayout(excluded_row)
        excluded_layout.addWidget(self.excluded_list)

        self.export_button = QPushButton("Export results…")
        self.export_button.setToolTip("Write CSVs and plots of the loaded Markers")
        self.export_button.clicked.connect(self._export_clicked)

        callbacks, on_click = self.viewer.mouse_drag_callbacks, self._viewer_clicked
        callbacks.append(on_click)
        # napari outlives the dock, so take the callback along when it closes.
        self.destroyed.connect(lambda: on_click in callbacks and callbacks.remove(on_click))

        layout = QVBoxLayout(self)
        layout.addWidget(self.open_button)
        layout.addWidget(self.directory_label)
        layout.addLayout(experiment_row)
        layout.addLayout(selection_row)
        layout.addWidget(self.loading_box)
        layout.addWidget(self.status_label)
        layout.addLayout(plot_row)
        layout.addWidget(self.canvas, stretch=1)
        layout.addLayout(cell_row)
        layout.addWidget(self.excluded_box)
        layout.addWidget(self.export_button)
        self._marker_changed(-1)
        self._set_selection_enabled(False)
        self._show_plots(None)
        self._list_excluded()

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
            self._messages = ["No Images found in this directory or its subfolders."]
            self._show_messages()

    def open_experiment(self, directory: str | Path) -> None:
        self._reset()
        self.session = Session.open(directory)
        self.marker_combo.addItems(self.session.selectable_markers())
        self._set_selection_enabled(self.marker_combo.count() > 0)
        if self.session.last_markers:
            self._choose_markers(self.session.last_markers)
        self._list_excluded()
        messages = self.session.warnings
        if self.marker_combo.count() == 0:
            messages.insert(
                0, f"{self.session.image_count} Image(s) found, but no Marker masks (_ch<N>_<Marker>) yet."
            )
        self._messages = messages
        self._show_messages()

    def load_selection(self, *markers: str) -> Selection:
        """Load one Marker or an ordered Marker pair, blocking until done."""
        assert self.session is not None, "open an Experiment first"
        return self._show_selection(self.session.select(markers))

    def start_loading(self, *markers: str) -> None:
        """Load in the background, showing progress. The current selection is
        dropped first, so that two never have to fit in memory."""
        if self._worker is not None:
            return
        self.session.unload()
        self._remove_layers()
        self._show_plots(None)
        self._messages = self.session.warnings
        self._show_messages()
        self.progress_bar.setRange(0, 0)
        self._set_loading(True)
        self._worker = create_worker(
            self.session.load,
            markers,
            _connect={
                "yielded": self._loading_progressed,
                "returned": self._loading_returned,
                "errored": self._loading_failed,
                "finished": self._loading_finished,
            },
        )

    def cancel_loading(self) -> None:
        if self._worker is not None:
            self.cancel_button.setEnabled(False)
            self._worker.quit()

    def _show_selection(self, selection: Selection) -> Selection:
        self._choose_markers(selection.markers)
        self._show_layers(selection)
        self._outline_selected_cell()
        self._show_plots(selection)
        self._messages = self.session.warnings + selection.warnings
        self._show_messages()
        return selection

    def select_cell(self, cell: CellKey, *, center: bool = False) -> None:
        """Select a Cell and highlight it in the viewer and the current plot.
        With `center`, the viewer also moves to it."""
        self.session.select_cell(cell)
        self._outline_selected_cell()
        self._highlight_selected_points()
        if center:
            selection = self.session.selection
            row = selection.row(cell)
            self.viewer.dims.set_current_step(0, selection.stack_index(cell[0]))
            self.viewer.camera.center = (row["centroid_y_px"], row["centroid_x_px"])

    def toggle_excluded(self) -> None:
        """Exclude the selected Cell, or include it if it is excluded."""
        cell = None if self.session is None else self.session.selected_cell
        if cell is None:
            return
        if self.session.is_excluded(cell):
            self.include_cells(cell)
        else:
            self.session.exclude(cell)
            self._exclusions_changed(cell)

    def include_cells(self, *cells: CellKey) -> None:
        self.session.include(*cells)
        self._exclusions_changed(*cells)

    def export(self, directory: str | Path) -> None:
        """Export the loaded selection below `directory`, reporting the outcome."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            message = f"Exported to {self.session.export(directory)}"
        except OSError as exc:  # e.g. a CSV that is open in Excel
            message = f"Export failed, the results are incomplete: {exc}"
        finally:
            QApplication.restoreOverrideCursor()
        self._show_messages(message)

    def swap_markers(self) -> None:
        """Swap the chosen pair; if it is the loaded one, its plots follow."""
        chosen = self._chosen_markers()
        if len(chosen) != 2:
            return
        self._choose_markers(chosen[::-1])
        selection = self.session.selection
        if selection is not None and selection.markers == chosen:
            self._show_plots(self.session.swap(), self.plot_combo.currentIndex())
            self._show_messages()

    # --- internals ---

    def _export_clicked(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Export results to")
        if not directory:
            return
        folder = self.session.export_folder(directory)
        if folder.exists():
            answer = QMessageBox.question(
                self, "Replace export?", f"{folder} already exists. Overwrite its files?"
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.export(directory)

    def _exclusions_changed(self, *cells: CellKey) -> None:
        if EXCLUDED_LAYER in self.viewer.layers:
            self.viewer.layers[EXCLUDED_LAYER].refresh()
        self._list_excluded()
        self._plot_changed(self.plot_combo.currentIndex())
        self._show_messages()

    def _list_excluded(self) -> None:
        cells = [] if self.session is None else self.session.excluded_cells()
        self.excluded_list.clear()
        for cell in reversed(cells):  # latest first
            item = QListWidgetItem(f"{cell[0]}, cell {cell[1]}")
            item.setData(Qt.ItemDataRole.UserRole, cell)
            self.excluded_list.addItem(item)
        self.excluded_label.setText(f"Excluded cells: {len(cells)}")
        self.excluded_box.setVisible(bool(cells))
        self._update_restore_button()

    def _update_restore_button(self) -> None:
        self.restore_button.setEnabled(bool(self.excluded_list.selectedItems()))

    def _excluded_item_clicked(self, item: QListWidgetItem) -> None:
        cell = tuple(item.data(Qt.ItemDataRole.UserRole))
        selection = self.session.selection
        if selection is not None and selection.row(cell) is not None:
            self.select_cell(cell, center=True)

    def _restore_clicked(self) -> None:
        items = self.excluded_list.selectedItems()
        if items:
            self.include_cells(*(tuple(i.data(Qt.ItemDataRole.UserRole)) for i in items))

    def _loading_progressed(self, progress: tuple[int, int]) -> None:
        done, total = progress
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(done)

    def _loading_returned(self, selection: Selection) -> None:
        self._show_selection(self.session.adopt(selection))

    def _loading_failed(self, error: Exception) -> None:
        self._show_messages(f"Loading failed: {error}")

    def _loading_finished(self) -> None:
        self._worker = None
        self._set_loading(False)

    def _set_loading(self, loading: bool) -> None:
        """While loading, nothing that would change the Experiment or the
        selection can be used."""
        self.loading_box.setVisible(loading)
        self.cancel_button.setEnabled(loading)
        self.open_button.setEnabled(not loading)
        self.experiment_combo.setEnabled(not loading and self.experiment_combo.count() > 1)
        self._set_selection_enabled(not loading and self.marker_combo.count() > 0)

    def _plot_clicked(self, event) -> None:
        if self.drawing is None or event.button != 1:
            return
        hits = self.drawing.cells_at(event)
        if hits:
            self.select_cell(random.choice(hits), center=True)

    def _viewer_clicked(self, _viewer, event):
        """Select the Cell under a click; a drag still pans the view."""
        if event.button != 1:
            return
        position = event.position
        yield
        if event.type == "mouse_move":
            return
        selection = None if self.session is None else self.session.selection
        if selection is None or len(position) != 3:
            return
        cell = selection.cell_at(*(int(round(c)) for c in position))
        if cell is not None:
            self.select_cell(cell)

    def _outline_selected_cell(self) -> None:
        layers = self.viewer.layers
        if SELECTED_LAYER in layers:
            layers.remove(SELECTED_LAYER)
        cell = None if self.session is None else self.session.selected_cell
        if cell is None:
            return
        # Only the Cell's surroundings, placed in the stack by `translate`: a
        # whole-stack layer would cost as much memory as the Cell labels.
        selection = self.session.selection
        index = selection.stack_index(cell[0])
        mask = selection.cells[index] == cell[1]
        ys, xs = np.nonzero(mask)
        top, left = (max(int(v.min()) - SELECTED_CONTOUR, 0) for v in (ys, xs))
        bottom, right = (int(v.max()) + SELECTED_CONTOUR + 1 for v in (ys, xs))
        active = list(layers.selection)
        outline = self.viewer.add_labels(
            mask[np.newaxis, top:bottom, left:right].astype(np.uint8),
            name=SELECTED_LAYER,
            translate=(index, top, left),
            colormap={None: "transparent", 1: "yellow"},
            opacity=1,
        )
        outline.contour = SELECTED_CONTOUR
        layers.selection = active

    def _highlight_selected_points(self) -> None:
        cell = None if self.session is None else self.session.selected_cell
        count = 0 if self.drawing is None else self.drawing.highlight(cell)
        excluded = cell is not None and self.session.is_excluded(cell)
        self.exclude_button.setText("Include (X)" if excluded else "Exclude (X)")
        self.exclude_button.setEnabled(cell is not None)
        if cell is None:
            self.cell_label.setText("")
        else:
            note = " (excluded)" if excluded else "" if count else " (no point in this plot)"
            self.cell_label.setText(f"Selected: {cell[0]}, cell {cell[1]}{note}")
        self.canvas.draw_idle()

    def _chosen_markers(self) -> tuple[str, ...]:
        chosen = (self.marker_combo.currentText(), self.partner_combo.currentData())
        return tuple(marker for marker in chosen if marker)

    def _choose_markers(self, markers: tuple[str, ...]) -> None:
        self.marker_combo.setCurrentText(markers[0])
        partner = markers[1] if len(markers) == 2 else None
        self.partner_combo.setCurrentIndex(max(self.partner_combo.findData(partner), 0))

    def _marker_changed(self, index: int) -> None:
        """Offer only partners that share an Image with the chosen Marker."""
        self.partner_combo.clear()
        self.partner_combo.addItem("(no second Marker)", None)
        if index >= 0 and self.session is not None:
            for partner in self.session.partners(self.marker_combo.currentText()):
                self.partner_combo.addItem(partner, partner)
        self.partner_combo.setEnabled(self.partner_combo.count() > 1)

    def _update_swap_button(self) -> None:
        self.swap_button.setEnabled(self.partner_combo.currentData() is not None)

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
        self._show_plots(None)
        self._list_excluded()

    def _load_clicked(self) -> None:
        markers = self._chosen_markers()
        if markers:
            self.start_loading(*markers)

    def _set_selection_enabled(self, enabled: bool) -> None:
        self.marker_combo.setEnabled(enabled)
        self.load_button.setEnabled(enabled)
        self.partner_combo.setEnabled(enabled and self.partner_combo.count() > 1)
        self.swap_button.setEnabled(enabled and self.partner_combo.currentData() is not None)

    def _show_messages(self, *news: str) -> None:
        """Show the warnings, headed by news and a failed save (it risks work)."""
        error = None if self.session is None else self.session.save_error
        lines = [*([error] if error else []), *news, *self._messages]
        shown = lines
        if len(lines) > SHOWN_MESSAGES:  # a long list would squeeze the plot out
            hidden = len(lines) - SHOWN_MESSAGES
            shown = [*lines[:SHOWN_MESSAGES], f"… and {hidden} more (hover here to read all)"]
        self.status_label.setText("\n".join(shown))
        self.status_label.setToolTip("\n".join(lines))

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
        # Colors follow the sorted names, so swapping the pair changes no layer.
        for marker, colormap in zip(sorted(selection.markers), MARKER_COLORMAPS):
            self.viewer.add_image(
                selection.intensities[marker],
                name=f"{LAYER_PREFIX}{marker}",
                colormap=colormap,
                blending="additive",
            )
            self.viewer.add_labels(
                selection.masks[marker],
                name=f"{LAYER_PREFIX}{marker} mask",
                opacity=0.3,
                visible=False,
            )
        nuclei = self.viewer.add_labels(
            selection.nuclei, name=f"{LAYER_PREFIX}nuclei", opacity=0.4
        )
        nuclei.contour = 1
        cells = self.viewer.add_labels(selection.cells, name=f"{LAYER_PREFIX}cells", opacity=0.4)
        cells.contour = 1
        self.viewer.add_labels(
            selection.excluded_stack(self.session.is_excluded),
            name=EXCLUDED_LAYER,
            colormap={None: "transparent", 1: "gray"},
            opacity=0.75,
        )
        for layer in self.viewer.layers:
            if layer.name.startswith(LAYER_PREFIX) and layer.name != SELECTED_LAYER and hasattr(layer, "contour"):
                layer.editable = False  # the stacks are read-only
        self.viewer.layers.selection.active = cells

    def _show_plots(self, selection: Selection | None, index: int = 0) -> None:
        """Offer the selection's plots and draw the one at `index`."""
        self.plot_combo.blockSignals(True)
        self.plot_combo.clear()
        if selection is not None:
            self.plot_combo.addItems([plot.title for plot in selection.plots])
            self.plot_combo.setCurrentIndex(index)
        self.plot_combo.blockSignals(False)
        self.export_button.setEnabled(selection is not None and bool(selection.image_ids))
        self._plot_changed(self.plot_combo.currentIndex())

    def _step_plot(self, step: int) -> None:
        index = self.plot_combo.currentIndex() + step
        if 0 <= index < self.plot_combo.count():
            self.plot_combo.setCurrentIndex(index)

    def _plot_changed(self, index: int) -> None:
        self.plot_combo.setEnabled(self.plot_combo.count() > 1)
        self.previous_button.setEnabled(index > 0)
        self.next_button.setEnabled(0 <= index < self.plot_combo.count() - 1)
        if index >= 0:
            selection = self.session.selection
            self.drawing = draw(self.figure, selection.plots[index], selection.style)
        else:
            self.drawing = None
            self.figure.clear()
        self._highlight_selected_points()
