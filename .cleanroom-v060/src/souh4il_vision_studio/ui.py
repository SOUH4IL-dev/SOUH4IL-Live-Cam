"""Professional desktop presentation layer (Vision-Studio v0.6.0 — F8)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .camera import CameraSession
from .domain import CaptureProfile, ReferencePose, WorkspaceState
from .engine import InsightFaceImageEngine, ProcessingEngine, ProcessingRequest
from .jobs import ProcessingJob
from .model_hub_ui import ModelHubWidget
from .models import AdapterNotFoundError, ModelRegistry, ModelRuntime
from .restore_engine import ChainedEnhanceEngine, OnnxFaceRestoreEngine
from .services import CameraCatalog
from .settings import SettingsStore, UserSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BRAND_LOGO = PROJECT_ROOT / "assets" / "souh4il-dev-horizontal-dark.png"
APP_ICON = PROJECT_ROOT / "assets" / "vision-studio.ico"

APP_STYLE = """
QMainWindow, QWidget { background:#08111b; color:#eaf7ff; font-family:'Segoe UI'; font-size:13px; }
QScrollArea { border:0; background:transparent; }
QScrollBar:vertical { background:#0b1724; width:8px; margin:0; border-radius:4px; }
QScrollBar::handle:vertical { background:#2b4b63; min-height:24px; border-radius:4px; }
QScrollBar::handle:vertical:hover { background:#43c0e8; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QGroupBox { background:#0f1d2a; border:1px solid #223e54; border-radius:10px;
            margin-top:12px; padding:16px 12px 12px 12px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:12px; top:0; color:#67d6ff; padding:0 6px; font-size:12px; }
QPushButton { background:#182735; color:#eaf7ff; border:1px solid #31536a; border-radius:8px;
              padding:8px 14px; font-weight:600; min-height:20px; }
QPushButton:hover { background:#21374a; border-color:#43c0e8; }
QPushButton:focus { border:2px solid #82e0ff; }
QPushButton:disabled { background:#15212c; color:#5e7789; border-color:#1e3140; }
QPushButton#primary { background:#43c0e8; color:#061018; border:0; font-weight:700; }
QPushButton#primary:hover { background:#77dcf7; }
QPushButton#primary:disabled { background:#1e3140; color:#5e7789; }
QPushButton#danger { background:transparent; color:#ff8b7d; border:1px solid #7d362d; }
QPushButton#danger:hover { background:#d84a36; color:#ffffff; border-color:#d84a36; }
QComboBox { background:#152433; border:1px solid #2f4f66; border-radius:7px;
            padding:6px 10px; min-height:22px; color:#eaf7ff; }
QComboBox:hover { border-color:#43c0e8; }
QComboBox:disabled { background:#111c27; color:#5e7789; border-color:#1e3140; }
QCheckBox { spacing:8px; color:#d7ecf8; }
QCheckBox:disabled { color:#5e7789; }
QLabel#product { color:#82e0ff; font-size:20px; font-weight:800; letter-spacing:1.8px; }
QLabel#badge { background:#15293a; color:#82e0ff; border:1px solid #2b5470; border-radius:9px;
               padding:3px 10px; font-size:11px; font-weight:600; }
QLabel#statePill { background:#162936; color:#c8e3f4; border:1px solid #2c4c63; border-radius:9px;
                   padding:3px 10px; font-size:11px; font-weight:600; }
QLabel#muted { color:#8da7b9; font-size:12px; }
QLabel#mediaMeta { color:#7f9fb3; font-size:11px; }
QFrame#dropZone { background:#0c1722; border:1px dashed #34566c; border-radius:10px; }
QFrame#headerBar { background:#0b1724; border:1px solid #1e374b; border-radius:10px; }
QProgressBar { background:#132331; border:1px solid #24445a; border-radius:6px; height:10px; text-align:center; }
QProgressBar::chunk { background:#43c0e8; border-radius:5px; }
QTableWidget { background:#0c1722; border:1px solid #223e54; gridline-color:#1c3244; color:#eaf7ff; }
QHeaderView::section { background:#132435; color:#67d6ff; border:0; border-bottom:1px solid #223e54; padding:6px; font-weight:600; }
"""


class MainWindow(QMainWindow):
    def __init__(
        self,
        cameras: CameraCatalog,
        engine: ProcessingEngine,
        settings_store: SettingsStore,
    ) -> None:
        super().__init__()
        self._cameras = cameras
        self._engine = engine
        self._enhance_engine: OnnxFaceRestoreEngine | None = None
        self._settings_store = settings_store
        saved_settings, settings_warning = settings_store.load()
        self._saved_settings = saved_settings
        self._state = WorkspaceState(capture_profile=saved_settings.capture_profile)
        self._camera_session: CameraSession | None = None
        self._processing_job: ProcessingJob | None = None
        self._last_output_path: Path | None = None
        self.setWindowTitle("Vision-Studio")
        if APP_ICON.is_file():
            self.setWindowIcon(QIcon(str(APP_ICON)))
        self.setMinimumSize(1120, 680)
        self._build()
        self._apply_saved_profile()
        self._load_cameras()
        self._refresh_readiness()
        if settings_warning:
            self._set_status(settings_warning)

    def _build(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.setCentralWidget(splitter)

        # ---- Left / Main Studio Workspace ----
        workspace = QWidget()
        left = QVBoxLayout(workspace)
        left.setContentsMargins(14, 14, 10, 12)
        left.setSpacing(10)

        header = QFrame()
        header.setObjectName("headerBar")
        brand_row = QHBoxLayout(header)
        brand_row.setContentsMargins(12, 8, 12, 8)
        brand = QLabel()
        if BRAND_LOGO.is_file():
            brand.setPixmap(
                QPixmap(str(BRAND_LOGO)).scaledToHeight(
                    36, Qt.TransformationMode.SmoothTransformation
                )
            )
        brand_row.addWidget(brand)
        title_col = QVBoxLayout()
        title_col.setSpacing(0)
        title = QLabel("VISION-STUDIO")
        title.setObjectName("product")
        subtitle = QLabel("SOUH4IL-DEV  •  CONSENT-BASED VISUAL WORKSPACE")
        subtitle.setObjectName("muted")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        brand_row.addLayout(title_col)
        brand_row.addStretch(1)
        version_badge = QLabel(f"v{__version__}")
        version_badge.setObjectName("badge")
        self._state_pill = QLabel("No Model")
        self._state_pill.setObjectName("statePill")
        brand_row.addWidget(self._state_pill)
        brand_row.addWidget(version_badge)
        left.addWidget(header)

        media_row = QHBoxLayout()
        media_row.setSpacing(10)
        self._source = self._media_card(
            "Source identity",
            self._choose_source,
            self._clear_source,
            "Accepted formats: PNG, JPG, JPEG, WEBP",
        )
        self._target = self._media_card(
            "Target media",
            self._choose_target,
            self._clear_target,
            "Accepted: PNG, JPG, JPEG, WEBP, MP4, MKV, MOV, AVI",
        )
        media_row.addWidget(self._source[0], 1)
        media_row.addWidget(self._target[0], 1)
        left.addLayout(media_row)

        preview = QGroupBox("Live workspace & output")
        preview_layout = QVBoxLayout(preview)
        self._live_preview = QLabel(
            "Select a camera to preview the raw local feed,\n"
            "or configure a licensed engine in Model Hub to enable processing."
        )
        self._live_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._live_preview.setObjectName("muted")
        self._live_preview.setMinimumHeight(210)
        preview_layout.addWidget(self._live_preview, 1)
        left.addWidget(preview, 1)

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)  # indeterminate while worker runs
        self._progress.setVisible(False)
        left.addWidget(self._progress)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self._process = QPushButton("Process media")
        self._process.setObjectName("primary")
        self._process.setEnabled(False)
        self._process.setToolTip("Requires valid source media, target media, and a validated engine")
        self._process.clicked.connect(self._process_media)
        self._open_output_btn = QPushButton("Open output folder")
        self._open_output_btn.setEnabled(False)
        self._open_output_btn.setToolTip("Opens the folder containing the last processed output")
        self._open_output_btn.clicked.connect(self._open_output_folder)
        exit_button = QPushButton("Exit")
        exit_button.setObjectName("danger")
        exit_button.setToolTip("Stops preview safely and closes Vision-Studio")
        exit_button.clicked.connect(self.close)
        actions.addWidget(self._process, 2)
        actions.addWidget(self._open_output_btn, 1)
        actions.addStretch(1)
        actions.addWidget(exit_button)
        left.addLayout(actions)

        self._status = QLabel("Ready")
        self._status.setObjectName("muted")
        self._status.setWordWrap(True)
        left.addWidget(self._status)

        # ---- Right Scrollable Control Panel (never clips on 1280x720 / 150% DPI) ----
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(336)
        scroll.setMaximumWidth(390)
        settings = QWidget()
        right = QVBoxLayout(settings)
        right.setContentsMargins(6, 10, 14, 12)
        right.setSpacing(8)
        right.addWidget(self._camera_group())
        right.addWidget(self._quality_group())
        right.addWidget(self._engine_group())
        right.addWidget(self._options_group())
        right.addWidget(self._reference_group())
        right.addStretch(1)
        scroll.setWidget(settings)

        splitter.addWidget(workspace)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([1000, 360])

    def _media_card(self, title: str, select_cb, clear_cb, hint: str):
        frame = QFrame()
        frame.setObjectName("dropZone")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        preview = QLabel(title)
        preview.setMinimumSize(220, 170)
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setObjectName("muted")
        preview.setWordWrap(True)
        meta = QLabel(hint)
        meta.setObjectName("mediaMeta")
        meta.setWordWrap(True)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        select_btn = QPushButton(f"Select {title.lower()}")
        select_btn.setToolTip(hint)
        select_btn.clicked.connect(select_cb)
        clear_btn = QPushButton("Clear")
        clear_btn.setEnabled(False)
        clear_btn.setToolTip(f"Clear selected {title.lower()}")
        clear_btn.clicked.connect(clear_cb)
        btn_row.addWidget(select_btn, 1)
        btn_row.addWidget(clear_btn)
        layout.addWidget(preview, 1)
        layout.addWidget(meta)
        layout.addLayout(btn_row)
        return frame, preview, meta, clear_btn

    def _camera_group(self) -> QGroupBox:
        group = QGroupBox("Camera")
        layout = QVBoxLayout(group)
        layout.setSpacing(6)
        self._camera_combo = QComboBox()
        self._camera_combo.setToolTip("Select an available DirectShow camera device")
        self._camera_combo.currentIndexChanged.connect(self._select_camera)
        layout.addWidget(self._camera_combo)
        self._live = QPushButton("Start camera preview")
        self._live.setEnabled(False)
        self._live.setToolTip("Shows the raw local feed; no AI processing unless live swap is enabled")
        self._live.clicked.connect(self._toggle_camera)
        layout.addWidget(self._live)
        return group

    def _quality_group(self) -> QGroupBox:
        group = QGroupBox("Capture quality")
        grid = QGridLayout(group)
        grid.addWidget(QLabel("Resolution"), 0, 0)
        self._resolution = QComboBox()
        self._resolution.addItems(["1280 × 720", "1920 × 1080"])
        self._resolution.setToolTip("Higher resolution increases CPU/GPU memory and reduces FPS")
        self._resolution.currentIndexChanged.connect(self._update_capture_profile)
        grid.addWidget(self._resolution, 0, 1)
        grid.addWidget(QLabel("Detection"), 1, 0)
        self._detector = QComboBox()
        self._detector.addItems(["320", "640", "768", "960"])
        self._detector.setCurrentText("640")
        self._detector.setToolTip("320 = fastest; 640 = balanced; 960 = highest detail, slowest")
        self._detector.currentIndexChanged.connect(self._update_capture_profile)
        grid.addWidget(self._detector, 1, 1)
        return group

    def _engine_group(self) -> QGroupBox:
        group = QGroupBox("Processing engine")
        engine_layout = QVBoxLayout(group)
        engine_layout.setSpacing(6)
        self._engine_layout = engine_layout
        self._engine_state = QLabel(self._engine.descriptor.display_name)
        self._engine_state.setObjectName("muted")
        self._engine_state.setWordWrap(True)
        engine_layout.addWidget(self._engine_state)
        self._engine_issue_labels: list[QLabel] = []
        self._refresh_engine_issues(self._engine.validate())
        self._prefer_cuda = QCheckBox("Prefer CUDA")
        self._prefer_cuda.setChecked(self._saved_settings.prefer_cuda)
        self._prefer_cuda.setToolTip(
            "Saves GPU preference; re-select or re-activate the model in v0.6.0 to apply"
        )
        self._prefer_cuda.toggled.connect(self._update_prefer_cuda)
        engine_layout.addWidget(self._prefer_cuda)
        open_hub = QPushButton("Open Model Hub")
        open_hub.setToolTip("Import, inspect license/compatibility, verify SHA-256, and activate models")
        open_hub.clicked.connect(self._open_model_hub)
        engine_layout.addWidget(open_hub)
        configure_engine = QPushButton("Select face-swap model")
        configure_engine.setToolTip("Directly select a separately licensed .onnx face-swap model")
        configure_engine.clicked.connect(self._configure_engine)
        engine_layout.addWidget(configure_engine)
        self._enhance_state = QLabel("Enhancer: None (INTERNAL TESTING ONLY)")
        self._enhance_state.setObjectName("mediaMeta")
        self._enhance_state.setWordWrap(True)
        engine_layout.addWidget(self._enhance_state)
        enh_row = QHBoxLayout()
        enh_row.setSpacing(6)
        configure_enhance = QPushButton("Select enhance model")
        configure_enhance.setToolTip(
            "Optional GFPGAN-1024 or GPEN-BFR-512/256 .onnx model (INTERNAL TESTING ONLY)"
        )
        configure_enhance.clicked.connect(self._configure_enhance_engine)
        self._clear_enhance_btn = QPushButton("Clear")
        self._clear_enhance_btn.setEnabled(False)
        self._clear_enhance_btn.setToolTip("Clear optional face-enhancement model")
        self._clear_enhance_btn.clicked.connect(self._clear_enhance_engine)
        enh_row.addWidget(configure_enhance, 1)
        enh_row.addWidget(self._clear_enhance_btn)
        engine_layout.addLayout(enh_row)
        return group

    def _options_group(self) -> QGroupBox:
        group = QGroupBox("Processing options")
        layout = QVBoxLayout(group)
        layout.setSpacing(6)
        self._processed_live = QCheckBox("Apply face swap to live preview")
        self._processed_live.setEnabled(False)
        self._processed_live.setToolTip(
            "Requires a valid source identity and a configured face-swap engine"
        )
        layout.addWidget(self._processed_live)
        self._many_faces = QCheckBox("Process every detected target face")
        self._many_faces.setToolTip("Off = largest face only; On = all detected faces in frame")
        layout.addWidget(self._many_faces)
        self._keep_audio = QCheckBox("Preserve video audio with FFmpeg")
        self._keep_audio.setChecked(True)
        self._keep_audio.setToolTip("Requires external FFmpeg installed on PATH for video outputs")
        layout.addWidget(self._keep_audio)
        return group

    def _reference_group(self) -> QGroupBox:
        group = QGroupBox("Reference set (collection only)")
        outer = QVBoxLayout(group)
        outer.setSpacing(6)
        note = QLabel("Note: Current engine uses Front / Source identity only; extra poses are stored for future multi-pose adapters.")
        note.setObjectName("mediaMeta")
        note.setWordWrap(True)
        outer.addWidget(note)
        grid = QGridLayout()
        self._reference_labels: dict[ReferencePose, QLabel] = {}
        rows = [
            (ReferencePose.FRONT, "Front"),
            (ReferencePose.LEFT_45, "Left 45°"),
            (ReferencePose.RIGHT_45, "Right 45°"),
            (ReferencePose.LEFT_PROFILE, "Left profile"),
            (ReferencePose.RIGHT_PROFILE, "Right profile"),
        ]
        for row, (pose, label) in enumerate(rows):
            button = QPushButton(label)
            button.setToolTip(
                "Sets Front & Source identity" if pose is ReferencePose.FRONT else "Collected only (not yet consumed by engine)"
            )
            button.clicked.connect(
                lambda _checked=False, selected_pose=pose: self._choose_reference(selected_pose)
            )
            state = QLabel("Not set")
            state.setObjectName("muted")
            grid.addWidget(button, row, 0)
            grid.addWidget(state, row, 1)
            self._reference_labels[pose] = state
        outer.addLayout(grid)
        return group

    def _choose_reference(self, pose: ReferencePose) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select consented {pose.value.replace('_', ' ')} reference",
            "",
            "Images (*.png *.jpg *.jpeg *.webp)",
        )
        if not path:
            return
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self._reference_labels[pose].setText("Invalid")
            self._set_status("Reference rejected: unreadable image")
            return
        try:
            self._state.set_reference(pose, Path(path))
        except ValueError as error:
            self._set_status(str(error))
            return
        if pose is ReferencePose.FRONT:
            self._reference_labels[pose].setText("Ready (source)")
            self._show_image(self._source[1], path)
            self._source[2].setText(f"{Path(path).name} ({pixmap.width()}×{pixmap.height()})")
            self._source[3].setEnabled(True)
        else:
            self._reference_labels[pose].setText("Captured")
        self._set_status(f"{pose.value.replace('_', ' ').title()} reference updated")
        self._refresh_readiness()

    def _load_cameras(self) -> None:
        devices = self._cameras.list_devices()
        if not devices:
            self._camera_combo.addItem("No camera detected", None)
            self._camera_combo.setEnabled(False)
            self._live.setEnabled(False)
            return
        for device in devices:
            self._camera_combo.addItem(device.display_name, device.identifier)
        self._camera_combo.setEnabled(True)
        self._live.setEnabled(True)
        self._select_camera(self._camera_combo.currentIndex())

    def _select_camera(self, index: int) -> None:
        if index < 0:
            self._state.selected_camera_id = None
            return
        value = self._camera_combo.itemData(index)
        self._state.selected_camera_id = str(value) if value is not None else None

    def _toggle_camera(self) -> None:
        if self._camera_session is not None:
            self._stop_camera()
            return
        if self._state.selected_camera_id is None:
            self._set_status("Select an available camera")
            return
        frame_transform = None
        if self._processed_live.isChecked():
            if not isinstance(self._engine, InsightFaceImageEngine):
                self._set_status("Processed live preview requires the configured engine")
                return
            if self._state.source_path is None:
                self._set_status("Select a source identity before processed live preview")
                return
            try:
                self._set_status("Preparing source identity for live preview...")
                self._engine.prepare_source(
                    self._state.source_path,
                    self._state.capture_profile.detector_size,
                )
            except Exception as error:
                self._set_status(f"Live preparation failed: {error}")
                return
            frame_transform = lambda frame: self._engine.process_frame(
                frame, self._many_faces.isChecked()
            )
        self._camera_session = CameraSession(
            self._state.selected_camera_id,
            self._state.capture_profile,
            frame_transform,
        )
        self._camera_session.frame_ready.connect(self._render_camera_frame)
        self._camera_session.status_changed.connect(self._set_status)
        self._camera_session.failed.connect(self._camera_failed)
        self._camera_session.finished.connect(self._camera_finished)
        self._live.setText("Stop camera preview")
        self._resolution.setEnabled(False)
        self._detector.setEnabled(False)
        self._camera_combo.setEnabled(False)
        self._processed_live.setEnabled(False)
        self._camera_session.start()

    def _stop_camera(self) -> None:
        session = self._camera_session
        if session is None:
            return
        self._live.setEnabled(False)
        if not session.stop():
            self._set_status("Camera did not stop within 3 seconds")
            return
        self._camera_finished()

    def _camera_finished(self) -> None:
        session = self._camera_session
        if session is not None:
            session.deleteLater()
        self._camera_session = None
        self._live.setText("Start camera preview")
        self._live.setEnabled(self._state.selected_camera_id is not None)
        self._resolution.setEnabled(True)
        self._detector.setEnabled(True)
        self._camera_combo.setEnabled(self._camera_combo.count() > 0 and self._camera_combo.itemData(0) is not None)
        self._refresh_readiness()

    def _camera_failed(self, message: str) -> None:
        self._set_status(message)

    def _render_camera_frame(self, frame) -> None:
        if frame is None or getattr(frame, "ndim", 0) < 2:
            self._set_status("Camera returned an unsupported frame format")
            return
        if frame.ndim == 2:
            height, width = frame.shape
            contiguous = frame.copy()
            image = QImage(
                contiguous.data,
                width,
                height,
                width,
                QImage.Format.Format_Grayscale8,
            ).copy()
        elif frame.ndim == 3 and frame.shape[2] >= 3:
            rgb = frame[:, :, 2::-1].copy()
            height, width, channels = rgb.shape
            image = QImage(
                rgb.data,
                width,
                height,
                channels * width,
                QImage.Format.Format_RGB888,
            ).copy()
        else:
            self._set_status("Camera returned an unsupported frame format")
            return
        self._live_preview.setPixmap(
            QPixmap.fromImage(image).scaled(
                self._live_preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _set_status(self, message: str) -> None:
        self._status.setText(message)

    def _choose_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select a consented source image", "", "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if not path:
            return
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self._set_status("Source rejected: unreadable image")
            return
        self._state.source_path = Path(path)
        self._show_image(self._source[1], path)
        self._source[2].setText(f"{Path(path).name} ({pixmap.width()}×{pixmap.height()})")
        self._source[3].setEnabled(True)
        self._refresh_readiness()

    def _clear_source(self) -> None:
        self._state.source_path = None
        self._source[1].clear()
        self._source[1].setText("Source identity")
        self._source[2].setText("Accepted formats: PNG, JPG, JPEG, WEBP")
        self._source[3].setEnabled(False)
        self._refresh_readiness()

    def _choose_target(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select target media",
            "",
            "Media (*.png *.jpg *.jpeg *.webp *.mp4 *.mkv *.mov *.avi)",
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            pixmap = QPixmap(path)
            if pixmap.isNull():
                self._set_status("Target rejected: unreadable image")
                return
            self._state.target_path = p
            self._show_image(self._target[1], path)
            self._target[2].setText(f"{p.name} ({pixmap.width()}×{pixmap.height()})")
        else:
            size_mb = p.stat().st_size / (1024 * 1024) if p.is_file() else 0.0
            self._state.target_path = p
            self._target[1].clear()
            self._target[1].setText(f"Video: {p.name}")
            self._target[2].setText(f"{p.name} ({size_mb:.1f} MB)")
        self._target[3].setEnabled(True)
        self._refresh_readiness()

    def _clear_target(self) -> None:
        self._state.target_path = None
        self._target[1].clear()
        self._target[1].setText("Target media")
        self._target[2].setText("Accepted: PNG, JPG, JPEG, WEBP, MP4, MKV, MOV, AVI")
        self._target[3].setEnabled(False)
        self._refresh_readiness()

    def _refresh_engine_issues(self, issues: list[str]) -> None:
        for label in self._engine_issue_labels:
            self._engine_layout.removeWidget(label)
            label.deleteLater()
        self._engine_issue_labels.clear()
        insert_index = 1
        for issue in issues:
            issue_label = QLabel(f"• {issue}")
            issue_label.setWordWrap(True)
            issue_label.setObjectName("muted")
            self._engine_layout.insertWidget(insert_index, issue_label)
            self._engine_issue_labels.append(issue_label)
            insert_index += 1

    def _update_prefer_cuda(self, checked: bool) -> None:
        current_settings, _warning = self._settings_store.load()
        self._settings_store.save(
            UserSettings(
                self._state.capture_profile,
                model_path=current_settings.model_path,
                prefer_cuda=checked,
            )
        )
        if isinstance(self._engine, InsightFaceImageEngine):
            self._set_status("CUDA preference saved; re-select the model to apply")

    def _configure_engine(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select separately licensed face-swap model",
            "",
            "ONNX models (*.onnx)",
        )
        if not path:
            return
        candidate = InsightFaceImageEngine(Path(path), self._prefer_cuda.isChecked())
        issues = candidate.validate()
        if issues:
            self._refresh_engine_issues(issues)
            self._set_status("Engine rejected: " + "; ".join(issues))
            return
        self._engine = candidate
        self._engine_state.setText(candidate.descriptor.display_name)
        self._refresh_engine_issues([])
        self._settings_store.save(
            UserSettings(
                self._state.capture_profile,
                model_path=path,
                prefer_cuda=self._prefer_cuda.isChecked(),
            )
        )
        self._set_status("Engine configured; model rights remain separate")
        self._refresh_readiness()

    def _configure_enhance_engine(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select face-enhance/restore model (INTERNAL TESTING ONLY)",
            "",
            "ONNX models (*.onnx)",
        )
        if not path:
            return
        candidate = OnnxFaceRestoreEngine(Path(path), self._prefer_cuda.isChecked())
        issues = candidate.validate()
        if issues:
            self._set_status("Enhancer rejected: " + "; ".join(issues))
            return
        self._enhance_engine = candidate
        self._enhance_state.setText(f"Enhancer: {Path(path).name} (INTERNAL TESTING)")
        self._clear_enhance_btn.setEnabled(True)
        self._set_status(
            f"Face enhancer configured: {Path(path).name} (INTERNAL TESTING ONLY; non-commercial/unverified)"
        )

    def _clear_enhance_engine(self) -> None:
        if self._enhance_engine is not None:
            self._enhance_engine.release()
        self._enhance_engine = None
        self._enhance_state.setText("Enhancer: None (INTERNAL TESTING ONLY)")
        self._clear_enhance_btn.setEnabled(False)
        self._set_status("Optional face enhancer cleared")

    def _open_model_hub(self) -> None:
        registry = ModelRegistry.for_current_user()
        try:
            registry.load()
        except Exception as error:
            self._set_status(f"Model registry could not be loaded: {error}")
            return
        managed_dir = registry.path.parent / "models"
        runtime = ModelRuntime()
        dialog = QDialog(self)
        dialog.setWindowTitle("Vision-Studio — Model Hub")
        dialog.setMinimumSize(780, 480)
        layout = QVBoxLayout(dialog)
        hub = ModelHubWidget(registry, managed_dir, runtime=runtime, parent=dialog)
        hub.model_activated.connect(
            lambda manifest, model_path: self._activate_registered_model(
                manifest, model_path, runtime
            )
        )
        layout.addWidget(hub)
        dialog.exec()

    def _activate_registered_model(self, manifest, model_path: Path, runtime: ModelRuntime) -> None:
        try:
            activation = runtime.activate(
                manifest, model_path, prefer_cuda=self._prefer_cuda.isChecked()
            )
        except AdapterNotFoundError as error:
            self._set_status(str(error))
            return
        issues = activation.engine.validate()
        if issues:
            self._refresh_engine_issues(issues)
            self._set_status("Engine rejected: " + "; ".join(issues))
            return
        self._engine = activation.engine
        self._engine_state.setText(f"{manifest.display_name} ({activation.adapter_id})")
        self._refresh_engine_issues([])
        self._settings_store.save(
            UserSettings(
                self._state.capture_profile,
                model_path=str(model_path),
                prefer_cuda=self._prefer_cuda.isChecked(),
            )
        )
        msg = f"Model activated: {manifest.display_name}"
        if activation.fallback_warning:
            msg = f"{msg} — {activation.fallback_warning}"
        self._set_status(msg)
        self._refresh_readiness()

    def _process_media(self) -> None:
        if not self._state.file_processing_ready:
            self._set_status("Select valid source and target files")
            return
        is_video = self._state.target_path.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi"}
        suggested = self._state.target_path.with_name(
            f"{self._state.target_path.stem}-vision.mp4"
            if is_video
            else f"{self._state.target_path.stem}-vision.png"
        )
        output, _ = QFileDialog.getSaveFileName(
            self,
            "Save processed media",
            str(suggested),
            "MP4 video (*.mp4)" if is_video else "PNG image (*.png);;JPEG image (*.jpg *.jpeg)",
        )
        if not output:
            return
        request = ProcessingRequest(
            source=self._state.source_path,
            target=self._state.target_path,
            output=Path(output),
            references=dict(self._state.reference_paths),
            detector_size=self._state.capture_profile.detector_size,
            many_faces=self._many_faces.isChecked(),
            keep_audio=self._keep_audio.isChecked(),
        )
        active_engine: ProcessingEngine = self._engine
        if (
            not is_video
            and self._enhance_engine is not None
            and not isinstance(self._engine, OnnxFaceRestoreEngine)
        ):
            active_engine = ChainedEnhanceEngine(self._engine, self._enhance_engine)
        self._processing_job = ProcessingJob(active_engine, request)
        self._processing_job.succeeded.connect(self._processing_succeeded)
        self._processing_job.failed.connect(self._processing_failed)
        self._processing_job.finished.connect(self._processing_finished)
        self._process.setEnabled(False)
        self._progress.setVisible(True)
        self._state_pill.setText("Processing")
        self._set_status("Processing video..." if is_video else "Processing image...")
        self._processing_job.start()

    def _processing_succeeded(self, output: str) -> None:
        self._last_output_path = Path(output)
        self._open_output_btn.setEnabled(self._last_output_path.parent.is_dir())
        self._state_pill.setText("Completed")
        self._set_status(f"Media saved: {output}")

    def _processing_failed(self, error: str) -> None:
        self._state_pill.setText("Failed")
        self._set_status(f"Processing failed: {error}")

    def _processing_finished(self) -> None:
        if self._processing_job is not None:
            self._processing_job.deleteLater()
        self._processing_job = None
        self._progress.setVisible(False)
        self._refresh_readiness()

    def _open_output_folder(self) -> None:
        if self._last_output_path is None or not self._last_output_path.parent.is_dir():
            self._set_status("No output folder available yet")
            return
        folder = str(self._last_output_path.parent)
        if sys.platform == "win32":
            os.startfile(folder)  # type: ignore[attr-defined]
        else:
            self._set_status(f"Output folder: {folder}")

    @staticmethod
    def _show_image(label: QLabel, path: str) -> None:
        pixmap = QPixmap(path)
        if pixmap.isNull():
            label.setText("Unsupported or unreadable image")
            return
        label.setPixmap(
            pixmap.scaled(
                220,
                170,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _update_capture_profile(self) -> None:
        width, height = ((1280, 720), (1920, 1080))[self._resolution.currentIndex()]
        self._state.capture_profile = CaptureProfile(
            width=width,
            height=height,
            detector_size=int(self._detector.currentText()),
        )
        current_settings, _warning = self._settings_store.load()
        self._settings_store.save(
            UserSettings(
                self._state.capture_profile,
                model_path=current_settings.model_path,
                prefer_cuda=current_settings.prefer_cuda,
            )
        )

    def _apply_saved_profile(self) -> None:
        profile = self._state.capture_profile
        resolution = f"{profile.width} × {profile.height}"
        if self._resolution.findText(resolution) >= 0:
            self._resolution.setCurrentText(resolution)
        detector = str(profile.detector_size)
        if self._detector.findText(detector) >= 0:
            self._detector.setCurrentText(detector)

    def _refresh_readiness(self) -> None:
        engine_ready = not self._engine.validate()
        supported_target = bool(
            self._state.target_path
            and self._state.target_path.suffix.lower()
            in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mkv", ".mov", ".avi"}
        )
        ready = (
            self._state.file_processing_ready
            and supported_target
            and engine_ready
            and self._processing_job is None
        )
        self._process.setEnabled(ready)
        live_ready = bool(
            self._camera_session is None
            and self._state.source_path
            and engine_ready
            and isinstance(self._engine, InsightFaceImageEngine)
        )
        self._processed_live.setEnabled(live_ready)
        if self._processing_job is None:
            if not engine_ready:
                self._state_pill.setText("No Model")
            elif ready:
                self._state_pill.setText("Ready")
            else:
                self._state_pill.setText("Model Ready")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._processing_job is not None and self._processing_job.isRunning():
            event.ignore()
            self._set_status("Processing is still active; wait for completion")
            return
        if self._camera_session is not None and not self._camera_session.stop():
            event.ignore()
            self._set_status("Camera is still stopping; try again")
            return
        event.accept()
