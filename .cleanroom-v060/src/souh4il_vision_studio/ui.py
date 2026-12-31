"""Professional desktop presentation layer."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .domain import CaptureProfile, ReferencePose, WorkspaceState
from .camera import CameraSession
from .engine import InsightFaceImageEngine, ProcessingEngine, ProcessingRequest
from .jobs import ProcessingJob
from .services import CameraCatalog
from .settings import SettingsStore, UserSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BRAND_LOGO = PROJECT_ROOT / "assets" / "souh4il-dev-horizontal-dark.png"
APP_ICON = PROJECT_ROOT / "assets" / "vision-studio.ico"


APP_STYLE = """
QMainWindow, QWidget { background:#08111b; color:#eaf7ff; font-family:'Segoe UI'; }
QGroupBox { background:#101e2b; border:1px solid #24445a; border-radius:12px;
            margin-top:14px; padding-top:18px; font-weight:600; }
QGroupBox::title { color:#67d6ff; padding:0 8px; }
QPushButton { background:#43c0e8; color:#061018; border:0; border-radius:8px;
              padding:10px 16px; font-weight:700; }
QPushButton:hover { background:#77dcf7; }
QPushButton:disabled { background:#263746; color:#7790a2; }
QPushButton#danger { background:#d84a36; color:white; }
QComboBox { background:#182735; border:1px solid #31536a; border-radius:7px;
            padding:8px; min-height:24px; }
QLabel#product { color:#82e0ff; font-size:24px; font-weight:800; letter-spacing:2px; }
QLabel#muted { color:#8da7b9; }
QFrame#dropZone { background:#0c1722; border:2px dashed #34566c; border-radius:12px; }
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
        self._settings_store = settings_store
        saved_settings, settings_warning = settings_store.load()
        self._saved_settings = saved_settings
        self._state = WorkspaceState(capture_profile=saved_settings.capture_profile)
        self._camera_session: CameraSession | None = None
        self._processing_job: ProcessingJob | None = None
        self.setWindowTitle("Vision-Studio")
        if APP_ICON.is_file():
            self.setWindowIcon(QIcon(str(APP_ICON)))
        self.setMinimumSize(1180, 760)
        self._build()
        self._apply_saved_profile()
        self._load_cameras()
        if settings_warning:
            self._set_status(settings_warning)

    def _build(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        workspace = QWidget()
        left = QVBoxLayout(workspace)
        brand_row = QHBoxLayout()
        brand = QLabel()
        if BRAND_LOGO.is_file():
            brand.setPixmap(
                QPixmap(str(BRAND_LOGO)).scaledToHeight(
                    48, Qt.TransformationMode.SmoothTransformation
                )
            )
        brand_row.addWidget(brand)
        title = QLabel("VISION STUDIO")
        title.setObjectName("product")
        brand_row.addWidget(title)
        brand_row.addStretch(1)
        left.addLayout(brand_row)
        subtitle = QLabel("CONSENT-BASED VISUAL PROCESSING WORKSPACE")
        subtitle.setObjectName("muted")
        left.addWidget(subtitle)

        media_row = QHBoxLayout()
        self._source = self._media_card("Source identity", self._choose_source)
        self._target = self._media_card("Target media", self._choose_target)
        media_row.addWidget(self._source[0])
        media_row.addWidget(self._target[0])
        left.addLayout(media_row)

        preview = QGroupBox("Live workspace")
        preview_layout = QVBoxLayout(preview)
        self._live_preview = QLabel(
            "Open the camera to preview the raw consented feed.\n"
            "AI processing remains disabled until a verified engine is installed."
        )
        self._live_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._live_preview.setObjectName("muted")
        self._live_preview.setMinimumHeight(240)
        preview_layout.addWidget(self._live_preview)
        left.addWidget(preview, 1)

        actions = QHBoxLayout()
        self._process = QPushButton("Process media")
        self._process.setEnabled(False)
        self._process.setToolTip("Requires valid image media and a verified processing engine")
        self._process.clicked.connect(self._process_media)
        exit_button = QPushButton("Exit")
        exit_button.setObjectName("danger")
        exit_button.clicked.connect(self.close)
        actions.addWidget(self._process)
        actions.addWidget(exit_button)
        left.addLayout(actions)
        self._status = QLabel("Ready")
        self._status.setObjectName("muted")
        left.addWidget(self._status)

        settings = QWidget()
        right = QVBoxLayout(settings)
        right.addWidget(self._camera_group())
        right.addWidget(self._quality_group())
        right.addWidget(self._reference_group())
        engine = QGroupBox("Processing engine")
        engine_layout = QVBoxLayout(engine)
        engine_state = QLabel(self._engine.descriptor.display_name)
        self._engine_state = engine_state
        engine_state.setObjectName("muted")
        engine_layout.addWidget(engine_state)
        self._engine_layout = engine_layout
        self._engine_issue_labels: list[QLabel] = []
        self._refresh_engine_issues(self._engine.validate())
        self._prefer_cuda = QCheckBox("Prefer CUDA")
        self._prefer_cuda.setChecked(self._saved_settings.prefer_cuda)
        self._prefer_cuda.toggled.connect(self._update_prefer_cuda)
        engine_layout.addWidget(self._prefer_cuda)
        configure_engine = QPushButton("Select face-swap model")
        configure_engine.clicked.connect(self._configure_engine)
        engine_layout.addWidget(configure_engine)
        self._many_faces = QCheckBox("Process every detected target face")
        engine_layout.addWidget(self._many_faces)
        self._keep_audio = QCheckBox("Preserve video audio with FFmpeg")
        self._keep_audio.setChecked(True)
        engine_layout.addWidget(self._keep_audio)
        right.addWidget(engine)
        right.addStretch(1)

        splitter.addWidget(workspace)
        splitter.addWidget(settings)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)

    def _media_card(self, title: str, callback):
        frame = QFrame()
        frame.setObjectName("dropZone")
        layout = QVBoxLayout(frame)
        preview = QLabel(title)
        preview.setMinimumSize(260, 230)
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setObjectName("muted")
        button = QPushButton(f"Select {title.lower()}")
        button.clicked.connect(callback)
        layout.addWidget(preview)
        layout.addWidget(button)
        return frame, preview

    def _camera_group(self) -> QGroupBox:
        group = QGroupBox("Camera")
        layout = QVBoxLayout(group)
        self._camera_combo = QComboBox()
        self._camera_combo.currentIndexChanged.connect(self._select_camera)
        layout.addWidget(self._camera_combo)
        self._live = QPushButton("Start camera preview")
        self._live.setEnabled(False)
        self._live.setToolTip("Shows the raw local feed; no AI processing is applied")
        self._live.clicked.connect(self._toggle_camera)
        layout.addWidget(self._live)
        self._processed_live = QCheckBox("Apply face swap to live preview")
        self._processed_live.setEnabled(False)
        self._processed_live.setToolTip(
            "Requires a valid source identity and configured processing engine"
        )
        layout.addWidget(self._processed_live)
        return group

    def _quality_group(self) -> QGroupBox:
        group = QGroupBox("Capture quality")
        grid = QGridLayout(group)
        grid.addWidget(QLabel("Resolution"), 0, 0)
        self._resolution = QComboBox()
        self._resolution.addItems(["1280 × 720", "1920 × 1080"])
        self._resolution.currentIndexChanged.connect(self._update_capture_profile)
        grid.addWidget(self._resolution, 0, 1)
        grid.addWidget(QLabel("Detection"), 1, 0)
        self._detector = QComboBox()
        self._detector.addItems(["320", "640", "768", "960"])
        self._detector.setCurrentText("640")
        self._detector.currentIndexChanged.connect(self._update_capture_profile)
        grid.addWidget(self._detector, 1, 1)
        return group

    def _reference_group(self) -> QGroupBox:
        group = QGroupBox("Reference set")
        grid = QGridLayout(group)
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
            button.clicked.connect(
                lambda _checked=False, selected_pose=pose: self._choose_reference(
                    selected_pose
                )
            )
            state = QLabel("Not set")
            state.setObjectName("muted")
            grid.addWidget(button, row, 0)
            grid.addWidget(state, row, 1)
            self._reference_labels[pose] = state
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
            self._set_status("Reference rejected: unreadable image")
            return
        try:
            self._state.set_reference(pose, Path(path))
        except ValueError as error:
            self._set_status(str(error))
            return
        self._reference_labels[pose].setText(Path(path).name)
        if pose is ReferencePose.FRONT:
            self._show_image(self._source[1], path)
        self._set_status(f"{pose.value.replace('_', ' ').title()} reference ready")

    def _load_cameras(self) -> None:
        devices = self._cameras.list_devices()
        if not devices:
            self._camera_combo.addItem("No camera detected", None)
            self._camera_combo.setEnabled(False)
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
        self._camera_combo.setEnabled(True)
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
        if QPixmap(path).isNull():
            self._set_status("Source rejected: unreadable image")
            return
        self._state.source_path = Path(path)
        self._show_image(self._source[1], path)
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
        if Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            if QPixmap(path).isNull():
                self._set_status("Target rejected: unreadable image")
                return
            self._state.target_path = Path(path)
            self._show_image(self._target[1], path)
        else:
            self._state.target_path = Path(path)
            self._target[1].setText(Path(path).name)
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
        self._processing_job = ProcessingJob(self._engine, request)
        self._processing_job.succeeded.connect(self._processing_succeeded)
        self._processing_job.failed.connect(self._processing_failed)
        self._processing_job.finished.connect(self._processing_finished)
        self._process.setEnabled(False)
        self._set_status("Processing video..." if is_video else "Processing image...")
        self._processing_job.start()

    def _processing_succeeded(self, output: str) -> None:
        self._set_status(f"Media saved: {output}")

    def _processing_failed(self, error: str) -> None:
        self._set_status(f"Processing failed: {error}")

    def _processing_finished(self) -> None:
        if self._processing_job is not None:
            self._processing_job.deleteLater()
        self._processing_job = None
        self._refresh_readiness()

    @staticmethod
    def _show_image(label: QLabel, path: str) -> None:
        pixmap = QPixmap(path)
        if pixmap.isNull():
            label.setText("Unsupported or unreadable image")
            return
        label.setPixmap(
            pixmap.scaled(
                260,
                230,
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
        self._process.setEnabled(
            self._state.file_processing_ready
            and supported_target
            and engine_ready
            and self._processing_job is None
        )
        live_ready = bool(
            self._camera_session is None
            and self._state.source_path
            and engine_ready
            and isinstance(self._engine, InsightFaceImageEngine)
        )
        self._processed_live.setEnabled(live_ready)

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
