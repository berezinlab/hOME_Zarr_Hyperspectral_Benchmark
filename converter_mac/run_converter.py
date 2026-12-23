"""Native macOS interface for the hOME-Zarr research converter."""

from __future__ import annotations

import argparse
import json
from multiprocessing import freeze_support
from pathlib import Path
import sys
from threading import Event

if __name__ == "__main__":
    freeze_support()

from PySide6.QtCore import QSaveFile, Qt, QThread, QTimer, QIODevice, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
import psutil

from engine import InputSpec, convert_input, inspect_input, rank_input

MIB = 1024**2
PROFILES = {
    "mixed": ("General purpose", (1 / 6,) * 6),
    "display": ("Spatial viewing", (.4, .3, .1, .15, .04, .01)),
    "spectral": ("Spectral extraction", (.02, .03, .1, .1, .65, .1)),
    "analysis": ("Spectral angle mapping", (.01, .01, .01, .02, .05, .9)),
}
TASKS = ("Overview", "Region", "Band image", "Band scroll", "Spectra", "SAM")
INPUT_FILTER = (
    "Hyperspectral images (*.npy *.mat *.h5 *.hdf5 *.tif *.tiff *.hdr "
    "*.img *.dat *.raw *.bil *.bip *.bsq);;All files (*)"
)


def mib(count):
    return f"{count / MIB:,.2f} MiB"


def duration(seconds):
    return f"{seconds * 1000:,.1f} ms" if seconds < 1 else f"{seconds:,.2f} s"


def label(text=""):
    item = QLabel(text)
    item.setWordWrap(True)
    item.setTextFormat(Qt.TextFormat.PlainText)
    return item


def integer(minimum, maximum, value, suffix=""):
    item = QSpinBox()
    item.setRange(minimum, maximum)
    item.setValue(value)
    item.setSuffix(suffix)
    item.setGroupSeparatorShown(True)
    item.setKeyboardTracking(False)
    return item


class Job(QThread):
    progress = Signal(int, str)

    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.cancel_event = Event()
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.operation(self._progress, self.cancel_event.is_set)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__

    def _progress(self, percent, message):
        update = (percent, message)
        if getattr(self, "_last_update", None) != update:
            self._last_update = update
            self.progress.emit(*update)


class ConverterWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("hOME-Zarr Converter")
        self.resize(1190, 850)
        self.setMinimumSize(690, 640)
        self.job = None
        self.info = self.ranking = self.report = None
        self.smoke = None

        shell = QWidget()
        vertical = QVBoxLayout(shell)
        vertical.setContentsMargins(0, 0, 0, 0)
        vertical.setSpacing(0)
        self.setCentralWidget(shell)

        banner = QWidget()
        banner.setStyleSheet("background: #153344;")
        header = QVBoxLayout(banner)
        header.setContentsMargins(24, 15, 24, 16)
        header.setSpacing(4)
        title = label("hOME-Zarr Converter")
        title.setStyleSheet("color: #ffffff; font-size: 23pt; font-weight: 600;")
        subtitle = label("Workload-aware hyperspectral storage · OME-NGFF 0.5 / Zarr v3")
        subtitle.setStyleSheet("color: #d1e9ee; font-size: 11pt;")
        header.addWidget(title)
        header.addWidget(subtitle)
        vertical.addWidget(banner)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        page = QWidget()
        self.columns = QHBoxLayout(page)
        self.columns.setContentsMargins(18, 16, 18, 16)
        self.columns.setSpacing(16)

        left = QWidget()
        right = QWidget()
        left_layout = QVBoxLayout(left)
        right_layout = QVBoxLayout(right)
        for column in (left_layout, right_layout):
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(12)
        self._make_input(left_layout)
        self._make_planning(left_layout)
        self._make_ranking(right_layout)
        self._make_conversion(right_layout)
        left_layout.addStretch()
        right_layout.addStretch()
        self.columns.addWidget(left, 1, Qt.AlignmentFlag.AlignTop)
        self.columns.addWidget(right, 1, Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(page)
        vertical.addWidget(scroll, 1)

        footer = QWidget()
        footer_box = QHBoxLayout(footer)
        footer_box.setContentsMargins(18, 8, 18, 10)
        status_box = QVBoxLayout()
        self.status = label("Choose a hyperspectral image to begin.")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 100)
        self.progress.setFixedHeight(8)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self._cancel)
        status_box.addWidget(self.status)
        status_box.addWidget(self.progress)
        footer_box.addLayout(status_box, 1)
        footer_box.addWidget(self.cancel)
        vertical.addWidget(footer)

        open_action = QAction("Open Image…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._browse_input)
        self.menuBar().addMenu("File").addAction(open_action)
        self._profile_changed()
        self._refresh()

    def _path_row(self, edit, action):
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        button = QPushButton("Browse…")
        button.clicked.connect(action)
        row.addWidget(button)
        return row

    def _make_input(self, layout):
        self.input_group = QGroupBox("Input image")
        form = QFormLayout(self.input_group)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.input_path = QLineEdit()
        self.input_path.setPlaceholderText("NumPy, MATLAB, HDF5, TIFF or ENVI")
        self.axis_order = QComboBox()
        self.axis_order.addItem("Automatic", "auto")
        for order in ("CYX", "YXC", "XYC", "CXY", "YCX", "XCY"):
            self.axis_order.addItem(order, order)
        self.axis_order.setToolTip("C is wavelength or channel. Y and X are spatial axes.")
        self.dataset = QComboBox()
        self.dataset.setEditable(True)
        self.dataset.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.dataset.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.dataset.lineEdit().setPlaceholderText("Automatic selection")
        self.metadata = QLineEdit()
        self.metadata.setPlaceholderText("Optional wavelength or band JSON")
        self.inspect_button = QPushButton("Inspect Input")
        self.inspect_button.clicked.connect(self._inspect)
        self.input_info = label("Choose the axis order if the image format doesn’t specify it.")
        form.addRow("Image", self._path_row(self.input_path, self._browse_input))
        form.addRow("Axis order", self.axis_order)
        form.addRow("Variable", self.dataset)
        form.addRow("Spectral metadata", self._path_row(self.metadata, self._browse_metadata))
        form.addRow(self.inspect_button)
        form.addRow(self.input_info)
        layout.addWidget(self.input_group)

        self.input_path.textChanged.connect(self._path_changed)
        self.axis_order.currentIndexChanged.connect(self._invalidate_input)
        self.dataset.currentTextChanged.connect(self._invalidate_input)
        self.metadata.textChanged.connect(self._invalidate_input)

    def _make_planning(self, layout):
        self.plan_group = QGroupBox("Workload and planning limits")
        form = QFormLayout(self.plan_group)
        self.profile = QComboBox()
        for key, (name, _) in PROFILES.items():
            self.profile.addItem(name, key)
        self.weights = label()
        self.operations = integer(1, 1_000_000_000, 10_000)
        ram_mib = psutil.virtual_memory().available // MIB
        self.memory = integer(1, 4_194_304, max(1, min(8192, int(ram_mib * .7))), " MiB")
        self.storage = QDoubleSpinBox()
        self.storage.setRange(.01, 4_194_304)
        self.storage.setValue(1024)
        self.storage.setSuffix(" MiB")
        self.storage.setDecimals(2)
        self.storage.setGroupSeparatorShown(True)
        self.storage.setKeyboardTracking(False)
        self.resize_budget = QPushButton("Use 150% of Logical Input Size")
        self.resize_budget.clicked.connect(self._set_storage_budget)
        self.exploratory = QCheckBox("Allow exploratory predictions outside study scope")
        self.manual = QCheckBox("Set chunk dimensions and resolutions manually")
        self.manual_settings = QWidget()
        manual = QGridLayout(self.manual_settings)
        manual.setContentsMargins(0, 4, 0, 2)
        self.chunks = [integer(1, 16384, n) for n in (32, 64, 64)]
        self.levels = integer(1, 5, 3)
        for column, (name, edit) in enumerate(zip(
            ("Channels", "Rows", "Columns", "Resolutions"), [*self.chunks, self.levels],
            strict=True,
        )):
            manual.addWidget(label(name), 0, column)
            manual.addWidget(edit, 1, column)
        self.rank_button = QPushButton("Find Recommended Configuration")
        self.rank_button.clicked.connect(self._rank)
        form.addRow("Workload", self.profile)
        form.addRow(self.weights)
        form.addRow("Expected operations", self.operations)
        form.addRow("Memory planning limit", self.memory)
        form.addRow("Storage planning limit", self.storage)
        form.addRow(self.resize_budget)
        form.addRow(label(f"Available RAM at launch: {ram_mib:,} MiB. Planning limits are estimates."))
        form.addRow(self.exploratory)
        form.addRow(self.manual)
        form.addRow(self.manual_settings)
        form.addRow(self.rank_button)
        layout.addWidget(self.plan_group)

        self.profile.currentIndexChanged.connect(self._profile_changed)
        self.operations.valueChanged.connect(self._invalidate_ranking)
        self.memory.valueChanged.connect(self._invalidate_ranking)
        self.storage.valueChanged.connect(self._invalidate_ranking)
        self.exploratory.toggled.connect(self._invalidate_ranking)
        self.manual.toggled.connect(self._refresh)

    def _make_ranking(self, layout):
        group = QGroupBox("Recommendation")
        vertical = QVBoxLayout(group)
        self.choice = label("Inspect an image and rank the candidate layouts.")
        font = self.choice.font()
        font.setPointSize(font.pointSize() + 1)
        font.setBold(True)
        self.choice.setFont(font)
        self.estimate = label()
        self.scope = label()
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Chunks (C × Y × X)", "Levels", "Total time", "MiB stored", "MiB RAM", "Fits"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setMinimumHeight(244)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.save_rank = QPushButton("Save Recommendation JSON…")
        self.save_rank.clicked.connect(self._save_ranking)
        for widget in (self.choice, self.estimate, self.scope, self.table, self.save_rank):
            vertical.addWidget(widget)
        layout.addWidget(group)

    def _make_conversion(self, layout):
        self.convert_group = QGroupBox("Convert and verify")
        form = QFormLayout(self.convert_group)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.output = QLineEdit()
        self.output.setPlaceholderText("New .ome.zarr folder")
        self.verify = QCheckBox("Verify every chunk against the source samples")
        self.verify.setChecked(True)
        self.convert_button = QPushButton("Convert to OME-Zarr")
        self.convert_button.clicked.connect(self._convert)
        self.conversion_info = label()
        self.reveal = QPushButton("Show Output Folder")
        self.reveal.clicked.connect(self._show_output)
        form.addRow("Output", self._path_row(self.output, self._browse_output))
        form.addRow(self.verify)
        form.addRow(self.convert_button)
        form.addRow(self.conversion_info)
        form.addRow(self.reveal)
        self.output.textChanged.connect(self._refresh)
        layout.addWidget(self.convert_group)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "columns"):
            direction = (
                QHBoxLayout.Direction.TopToBottom if self.width() < 960
                else QHBoxLayout.Direction.LeftToRight
            )
            self.columns.setDirection(direction)

    def _browse_input(self):
        if self.job is None:
            path, _ = QFileDialog.getOpenFileName(self, "Choose Hyperspectral Image", "", INPUT_FILTER)
            if path:
                self.input_path.setText(path)

    def _browse_metadata(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose Spectral Metadata", "", "JSON (*.json)")
        if path:
            self.metadata.setText(path)

    def _browse_output(self):
        path, _ = QFileDialog.getSaveFileName(self, "Choose New OME-Zarr Store", self.output.text())
        if path:
            self.output.setText(path if path.lower().endswith(".ome.zarr") else f"{path}.ome.zarr")

    def _path_changed(self):
        self.dataset.blockSignals(True)
        self.dataset.clear()
        self.dataset.setEditText("")
        self.dataset.blockSignals(False)
        self.output.clear()
        self._invalidate_input()

    def _invalidate_input(self):
        self.info = self.report = None
        self.input_info.setText("Inspect this input to confirm dimensions and axis order.")
        self.conversion_info.clear()
        self._invalidate_ranking()

    def _invalidate_ranking(self):
        self.ranking = None
        self.choice.setText("Inspect an image and rank the candidate layouts.")
        self.estimate.clear()
        self.scope.clear()
        self.table.setRowCount(0)
        self._refresh()

    def _profile_changed(self):
        _, weights = PROFILES[self.profile.currentData()]
        if self.profile.currentData() == "mixed":
            self.weights.setText("Equal frequency for all six study operations.")
        else:
            self.weights.setText(" · ".join(
                f"{name} {value:.0%}" for name, value in zip(TASKS, weights, strict=True)
            ))
        self._invalidate_ranking()

    def _spec(self):
        return InputSpec(
            path=self.input_path.text().strip(),
            axes=self.axis_order.currentData(),
            dataset=self.dataset.currentText().strip(),
            metadata_path=self.metadata.text().strip(),
        )

    def _set_storage_budget(self):
        if self.info:
            self.storage.setValue(1.5 * self.info["logical_bytes"] / MIB)

    def _refresh(self):
        if not hasattr(self, "cancel"):
            return
        busy = self.job is not None
        for group in (self.input_group, self.plan_group, self.convert_group):
            group.setEnabled(not busy)
        manual = self.manual.isChecked()
        result = self.ranking and self.ranking["recommended"]
        self.manual_settings.setVisible(manual)
        self.inspect_button.setEnabled(not busy and bool(self.input_path.text().strip()))
        self.resize_budget.setEnabled(not busy and self.info is not None)
        self.rank_button.setEnabled(not busy and not manual and self.info is not None)
        self.save_rank.setEnabled(not busy and self.ranking is not None)
        self.convert_button.setEnabled(
            not busy and self.info is not None and (manual or bool(result))
            and bool(self.output.text().strip())
        )
        self.reveal.setVisible(self.report is not None)
        self.cancel.setEnabled(busy and not self.job.cancel_event.is_set())

    def _start(self, name, operation, success):
        if self.job is not None:
            return
        self.job = Job(operation)
        self.job.progress.connect(self._progress)
        self.job.finished.connect(lambda: self._finished(name, success))
        self._refresh()
        self._progress(-1, name)
        self.job.start()

    def _progress(self, percent, message):
        self.status.setText(message)
        self.progress.setRange(0, 0 if percent < 0 else 100)
        if percent >= 0:
            self.progress.setValue(percent)

    def _finished(self, name, success):
        worker = self.job
        self.job = None
        worker.deleteLater()
        if worker.error is not None:
            self._progress(0, worker.error)
            self._refresh()
            if self.smoke is not None:
                print(worker.error, file=sys.stderr, flush=True)
                QApplication.exit(1)
            elif not worker.cancel_event.is_set():
                QMessageBox.warning(self, name, worker.error)
            return
        try:
            success(worker.result)
        except Exception as exc:
            self._progress(0, str(exc))
            if self.smoke is not None:
                print(str(exc), file=sys.stderr, flush=True)
                QApplication.exit(1)
            else:
                QMessageBox.warning(self, name, str(exc))
        finally:
            self._refresh()

    def _cancel(self):
        if self.job:
            self.job.cancel_event.set()
            self.status.setText("Cancellation requested. Waiting for the current operation.")
            self._refresh()

    def closeEvent(self, event):
        if self.job:
            self.status.setText("Wait for the current operation or click Cancel before closing.")
            event.ignore()
        else:
            super().closeEvent(event)

    def _inspect(self):
        self._invalidate_input()
        spec = self._spec()
        self._start("Inspecting input…", lambda *_: inspect_input(spec), self._inspected)

    def _inspected(self, info):
        self.info = info
        self.dataset.blockSignals(True)
        self.dataset.clear()
        self.dataset.addItems(info.get("datasets", []))
        self.dataset.setEditText(info.get("dataset") or "")
        self.dataset.blockSignals(False)
        channels, height, width = info["shape"]
        lines = [
            f"{channels:,} channels × {height:,} rows × {width:,} columns · {info['dtype']}",
            f"Logical size {mib(info['logical_bytes'])} · Input axis order {info['axes']}",
        ]
        if info.get("dataset"):
            lines.append(f"Selected variable or series: {info['dataset']}")
        metadata = info.get("metadata", {})
        wavelengths = metadata.get("wavelengths", [])
        if wavelengths:
            units = metadata.get("wavelength_units", "(units unspecified)")
            lines.append(f"{len(wavelengths)} wavelengths · {min(wavelengths):g}–{max(wavelengths):g} {units}")
        elif metadata:
            lines.append("Spectral metadata available.")
        notes = info.get("notes", [])
        lines.extend(notes)
        self.input_info.setText("\n".join(lines))
        self._set_storage_budget()
        if not self.output.text().strip():
            source = Path(self.input_path.text().strip())
            self.output.setText(str(source.with_name(f"{source.stem}.ome.zarr")))
        self._progress(100, "Input inspected.")
        if self.smoke is not None:
            self.output.setText(str(self.smoke[1]))
            QTimer.singleShot(0, self._rank)

    def _rank(self):
        if self.info is None:
            return
        if not self.info["study_scope"] and not self.exploratory.isChecked():
            QMessageBox.information(self, "Study scope", "Enable exploratory predictions or choose a manual layout.")
            return
        spec = self._spec()
        profile = self.profile.currentData()
        operations = self.operations.value()
        memory = self.memory.value() * MIB
        storage = round(self.storage.value() * MIB)
        exploratory = self.exploratory.isChecked()
        self._start(
            "Estimating candidate layouts…",
            lambda progress, canceled: rank_input(
                spec, profile, operations, memory, storage, exploratory, progress, canceled
            ),
            self._ranked,
        )

    def _ranked(self, ranking):
        self.ranking = ranking
        chosen = ranking["recommended"]
        if chosen:
            config = chosen["configuration"]
            chunks = " × ".join(map(str, config["chunks"]))
            self.choice.setText(f"{chunks} chunks · {config['depth'] + 1} stored resolutions")
            self.estimate.setText(
                f"Predicted preparation {duration(chosen['predicted_preparation_s'])} · "
                f"Predicted preparation and workload {duration(chosen['predicted_total_s'])}"
            )
        else:
            self.choice.setText("No candidate fits the current planning limits.")
            self.estimate.clear()
        self.scope.setText(
            "Estimates reuse study-machine calibration. Conversion write time is measured separately."
            + (" Predictions for this input are exploratory." if not self.info["study_scope"] else "")
        )
        candidates = ranking["ranking"]
        self.table.setRowCount(len(candidates))
        for index, item in enumerate(candidates):
            config = item["configuration"]
            entries = [
                " × ".join(map(str, config["chunks"])), str(config["depth"] + 1),
                duration(item["predicted_total_s"]),
                f"{item['estimated_storage_bytes'] / MIB:,.2f}",
                f"{item['estimated_memory_bytes'] / MIB:,.0f}",
                "Yes" if item.get("fits", True) else "No",
            ]
            for column, entry in enumerate(entries):
                cell = QTableWidgetItem(entry)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(index, column, cell)
        self._progress(100, "Ranking complete." if chosen else "No configuration fits the planning limits.")
        if self.smoke is not None:
            if chosen is None or chosen["configuration"]["id"] != "c5_d4":
                raise RuntimeError("Unexpected recommendation for the Indian Pine smoke test.")
            QTimer.singleShot(0, self._convert)

    def _save_ranking(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Recommendation", "recommendation.json", "JSON (*.json)")
        if not path:
            return
        document = QSaveFile(path)
        data = (json.dumps(self.ranking, indent=2, allow_nan=False) + "\n").encode()
        if not document.open(QIODevice.OpenModeFlag.WriteOnly) or document.write(data) != len(data) or not document.commit():
            QMessageBox.warning(self, "Save Recommendation", document.errorString())
        else:
            self.status.setText(f"Recommendation saved to {path}")

    def _convert(self):
        spec = self._spec()
        output = self.output.text().strip()
        verify = self.verify.isChecked()
        if self.manual.isChecked():
            chunks = tuple(edit.value() for edit in self.chunks)
            levels = self.levels.value()
        else:
            config = self.ranking["recommended"]["configuration"]
            chunks = tuple(config["chunks"])
            levels = config["depth"] + 1
        self.report = None
        self.conversion_info.clear()
        self._start(
            "Converting image…",
            lambda progress, canceled: convert_input(
                spec, output, chunks, levels, verify, progress, canceled
            ),
            self._converted,
        )

    def _converted(self, report):
        self.report = report
        lines = [f"{mib(report['stored_bytes'])} stored · write time {duration(report['write_s'])}"]
        if report["verified_chunks"]:
            lines.append(
                f"Verified {report['verified_chunks']:,} chunks and {report['verified_values']:,} values."
            )
        lines.append(f"Sampled process peak RSS {mib(report['peak_rss_bytes'])}.")
        lines.append(f"Conversion report: {report['report_path']}")
        self.conversion_info.setText("\n".join(lines))
        self._progress(100, "Conversion complete.")
        if self.smoke is not None:
            if report["verified_chunks"] <= 0:
                raise RuntimeError("Smoke test did not verify converted chunks.")
            print(json.dumps(report, allow_nan=False), flush=True)
            if self.smoke[2]:
                self._refresh()
                self.grab().save(str(self.smoke[2]))
            QApplication.exit(0)

    def _show_output(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.report["report_path"]).parent)))

    def run_smoke(self, input_path, output_path, screenshot):
        self.smoke = (input_path, output_path, screenshot)
        self.input_path.setText(str(input_path))
        self.axis_order.setCurrentIndex(self.axis_order.findData("CYX"))
        self.memory.setValue(512)
        QTimer.singleShot(0, self._inspect)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", nargs=2, type=Path, metavar=("INDIAN_PINE_NPY", "OUTPUT_OME_ZARR"))
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    application = QApplication([sys.argv[0]])
    application.setApplicationName("hOME-Zarr Converter")
    application.setApplicationDisplayName("hOME-Zarr Converter")
    window = ConverterWindow()
    window.show()
    if args.smoke_test:
        window.run_smoke(*args.smoke_test, args.screenshot)
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
