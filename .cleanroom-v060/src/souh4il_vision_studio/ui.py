"""Professional desktop presentation layer (Vision-Studio v0.6.0 — F8)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QColor, QIcon, QImage, QPainter, QPixmap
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
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .camera import CameraSession
from .domain import CaptureProfile, ReferencePose, WorkspaceState
from .engine import InsightFaceImageEngine, NoEngine, ProcessingEngine, ProcessingRequest
from .jobs import ProcessingJob
from .logging_utils import get_logger
from .mask_editor import MaskEditorDialog
from .model_hub_ui import ModelHubWidget
from .models import (
    AdapterNotFoundError,
    ModelCompatibilityAnalyzer,
    ModelRegistry,
    ModelRuntime,
    ModelTask,
    ModelValidator,
)
from .refinement import (
    REFINEMENT_PRESETS,
    RefinedProcessingEngine,
    RefinementSettings,
    inspect_mask,
)
from .restore_engine import (
    ChainedEnhanceEngine,
    OnnxFaceRestoreEngine,
    ProcessingMode,
    resolve_processing_mode,
)
from .services import CameraCatalog
from .settings import SettingsStore, UserSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = PROJECT_ROOT.parent / "models"
DEEP_LIVE_CAM_MODELS_DIR = Path.home() / "Desktop" / "Deep-Live-Cam" / "models"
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
        enhance_engine: OnnxFaceRestoreEngine | None = None,
    ) -> None:
        super().__init__()
        self._cameras = cameras
        self._engine = engine
        self._enhance_engine: OnnxFaceRestoreEngine | None = enhance_engine
        self._settings_store = settings_store
        saved_settings, settings_warning = settings_store.load()
        self._saved_settings = saved_settings
        self._state = WorkspaceState(capture_profile=saved_settings.capture_profile)
        self._camera_session: CameraSession | None = None
        self._processing_job: ProcessingJob | None = None
        self._last_output_path: Path | None = None
        self._suppress_selector_events = False
        self._manual_mouth_mask = None
        self._mask_feather_px: int = 12
        self._mask_inverted: bool = False
        self._before_pixmap: QPixmap | None = None
        self._after_pixmap: QPixmap | None = None
        self.setWindowTitle("Vision-Studio")
        if APP_ICON.is_file():
            self.setWindowIcon(QIcon(str(APP_ICON)))
        self.setMinimumSize(1120, 680)
        self._build()
        self._apply_saved_profile()
        self._load_cameras()
        self._refresh_model_selectors()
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
        cmp_row = QHBoxLayout()
        cmp_row.setSpacing(6)
        cmp_row.addWidget(QLabel("Compare"))
        self._compare_combo = QComboBox()
        self._compare_combo.addItems(["After", "Before", "Split"])
        self._compare_combo.setEnabled(False)
        self._compare_combo.currentIndexChanged.connect(self._render_comparison_preview)
        cmp_row.addWidget(self._compare_combo)
        self._compare_slider = QSlider(Qt.Orientation.Horizontal)
        self._compare_slider.setRange(0, 100)
        self._compare_slider.setValue(50)
        self._compare_slider.setEnabled(False)
        self._compare_slider.valueChanged.connect(self._render_comparison_preview)
        cmp_row.addWidget(self._compare_slider, 1)
        preview_layout.addLayout(cmp_row)
        left.addWidget(preview, 1)

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)  # indeterminate while worker runs
        self._progress.setVisible(False)
        left.addWidget(self._progress)

        self._mode_label = QLabel("Mode: None — No processing model selected")
        self._mode_label.setObjectName("badge")
        self._mode_label.setWordWrap(True)
        left.addWidget(self._mode_label)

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
        right.addWidget(self._refinement_group())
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
        group = QGroupBox("AI Models (Independent)")
        engine_layout = QVBoxLayout(group)
        engine_layout.setSpacing(6)
        self._engine_layout = engine_layout

        # --- Face Swap Model (independent) ---
        swap_title = QLabel("Face Swap Model")
        swap_title.setStyleSheet("color:#67d6ff; font-weight:700;")
        engine_layout.addWidget(swap_title)
        self._swap_combo = QComboBox()
        self._swap_combo.setToolTip(
            "Select a compatible Face Swap model or None to disable Face Swap completely"
        )
        self._swap_combo.currentIndexChanged.connect(self._on_swap_combo_changed)
        engine_layout.addWidget(self._swap_combo)
        self._engine_state = QLabel(self._engine.descriptor.display_name)
        self._engine_state.setObjectName("muted")
        self._engine_state.setWordWrap(True)
        engine_layout.addWidget(self._engine_state)
        self._engine_issue_labels: list[QLabel] = []
        self._refresh_engine_issues(self._engine.validate())
        swap_row = QHBoxLayout()
        swap_row.setSpacing(6)
        configure_engine = QPushButton("Browse...")
        configure_engine.setToolTip("Select a compatible Face Swap .onnx model")
        configure_engine.clicked.connect(self._configure_engine)
        self._clear_swap_btn = QPushButton("Clear")
        self._clear_swap_btn.setEnabled(isinstance(self._engine, InsightFaceImageEngine))
        self._clear_swap_btn.setToolTip("Set Face Swap Model to None")
        self._clear_swap_btn.clicked.connect(self._clear_swap_engine)
        swap_row.addWidget(configure_engine, 1)
        swap_row.addWidget(self._clear_swap_btn)
        engine_layout.addLayout(swap_row)

        # --- Face Enhancement Model (independent, default None) ---
        enh_title = QLabel("Face Enhancement Model (Optional)")
        enh_title.setStyleSheet("color:#67d6ff; font-weight:700; margin-top:6px;")
        engine_layout.addWidget(enh_title)
        self._enhance_combo = QComboBox()
        self._enhance_combo.setToolTip(
            "Select GFPGAN/GPEN to enhance faces, or None to skip enhancement completely"
        )
        self._enhance_combo.currentIndexChanged.connect(self._on_enhance_combo_changed)
        engine_layout.addWidget(self._enhance_combo)
        self._enhance_state = QLabel(
            f"Enhancer: {self._enhance_engine._model_path.name} (INTERNAL TESTING)"
            if self._enhance_engine is not None
            else "Enhancer: None (INTERNAL TESTING ONLY)"
        )
        self._enhance_state.setObjectName("mediaMeta")
        self._enhance_state.setWordWrap(True)
        engine_layout.addWidget(self._enhance_state)
        enh_row = QHBoxLayout()
        enh_row.setSpacing(6)
        configure_enhance = QPushButton("Browse...")
        configure_enhance.setToolTip(
            "Select a compatible GFPGAN-1024 or GPEN-BFR-512/256 .onnx model (INTERNAL TESTING ONLY)"
        )
        configure_enhance.clicked.connect(self._configure_enhance_engine)
        self._clear_enhance_btn = QPushButton("Clear")
        self._clear_enhance_btn.setEnabled(self._enhance_engine is not None)
        self._clear_enhance_btn.setToolTip("Set Face Enhancement Model to None")
        self._clear_enhance_btn.clicked.connect(self._clear_enhance_engine)
        enh_row.addWidget(configure_enhance, 1)
        enh_row.addWidget(self._clear_enhance_btn)
        engine_layout.addLayout(enh_row)

        self._prefer_cuda = QCheckBox("Prefer CUDA")
        self._prefer_cuda.setChecked(self._saved_settings.prefer_cuda)
        self._prefer_cuda.setToolTip(
            "Saves GPU preference; re-select or re-activate the model to apply"
        )
        self._prefer_cuda.toggled.connect(self._update_prefer_cuda)
        engine_layout.addWidget(self._prefer_cuda)
        open_hub = QPushButton("Open Model Hub")
        open_hub.setToolTip("Discover, import, inspect license/compatibility, verify SHA-256, and activate models")
        open_hub.clicked.connect(self._open_model_hub)
        engine_layout.addWidget(open_hub)
        return group

    def _refinement_group(self) -> QGroupBox:
        group = QGroupBox("Face refinement & mouth mask")
        layout = QVBoxLayout(group)
        layout.setSpacing(5)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset"))
        self._preset_combo = QComboBox()
        self._preset_combo.addItems(["Custom", "Natural", "Balanced", "Detailed"])
        self._preset_combo.currentTextChanged.connect(self._apply_refinement_preset)
        preset_row.addWidget(self._preset_combo, 1)
        reset_btn = QPushButton("Reset")
        reset_btn.setToolTip("Reset all refinement sliders to neutral defaults")
        reset_btn.clicked.connect(self._reset_refinement)
        preset_row.addWidget(reset_btn)
        layout.addLayout(preset_row)

        def add_slider(label_text: str, default: int, tip: str) -> tuple[QSlider, QLabel]:
            row = QHBoxLayout()
            lbl = QLabel(label_text)
            val_lbl = QLabel(f"{default}%")
            val_lbl.setMinimumWidth(36)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(default)
            slider.setToolTip(tip)
            slider.valueChanged.connect(lambda v, vl=val_lbl: vl.setText(f"{v}%"))
            row.addWidget(lbl)
            row.addWidget(slider, 1)
            row.addWidget(val_lbl)
            layout.addLayout(row)
            return slider, val_lbl

        self._blend_slider, _ = add_slider(
            "Swap blend", 100, "Alpha blend between original (0%) and swapped face (100%)"
        )
        self._sharpness_slider, _ = add_slider(
            "Sharpness", 0, "Controlled unsharp masking (0% = neutral, no sharpening)"
        )
        self._restore_strength_slider, _ = add_slider(
            "Restore", 100, "Blend strength of Face Enhancement result (0–100%)"
        )
        self._denoise_slider, _ = add_slider(
            "Denoise", 0, "Edge-preserving bilateral denoise (0% = off)"
        )
        self._color_match_slider, _ = add_slider(
            "Color match", 0, "Conservative local lighting/color match inside swapped region"
        )

        self._preserve_mouth_chk = QCheckBox("Preserve original mouth (manual mask)")
        self._preserve_mouth_chk.setToolTip(
            "Keeps original mouth pixels using the mask you paint in Manual Mask Editor"
        )
        layout.addWidget(self._preserve_mouth_chk)

        self._mask_state = QLabel("Mask: none (0.0%)")
        self._mask_state.setObjectName("mediaMeta")
        layout.addWidget(self._mask_state)

        mask_row = QHBoxLayout()
        mask_btn = QPushButton("Open Mask Editor")
        mask_btn.setToolTip("Paint or erase a manual mouth mask (ADVANCED)")
        mask_btn.clicked.connect(self._open_mask_editor)
        self._clear_mask_btn = QPushButton("Clear")
        self._clear_mask_btn.setEnabled(False)
        self._clear_mask_btn.clicked.connect(self._clear_manual_mask)
        mask_row.addWidget(mask_btn, 1)
        mask_row.addWidget(self._clear_mask_btn)
        layout.addLayout(mask_row)
        return group

    def _apply_refinement_preset(self, name: str) -> None:
        preset = REFINEMENT_PRESETS.get(name.lower())
        if not preset:
            return
        self._blend_slider.setValue(int(preset["swap_blend_strength"]))
        self._sharpness_slider.setValue(int(preset["sharpness"]))
        self._restore_strength_slider.setValue(int(preset["restore_strength"]))
        self._denoise_slider.setValue(int(preset["denoise"]))
        self._color_match_slider.setValue(int(preset["color_match_strength"]))

    def _reset_refinement(self) -> None:
        self._preset_combo.setCurrentText("Custom")
        self._blend_slider.setValue(100)
        self._sharpness_slider.setValue(0)
        self._restore_strength_slider.setValue(100)
        self._denoise_slider.setValue(0)
        self._color_match_slider.setValue(0)
        self._preserve_mouth_chk.setChecked(False)
        self._set_status("Refinement controls reset to defaults")

    def _current_refinement_settings(self) -> RefinementSettings:
        return RefinementSettings(
            swap_blend_strength=int(self._blend_slider.value()),
            sharpness=int(self._sharpness_slider.value()),
            restore_strength=int(self._restore_strength_slider.value()),
            denoise=int(self._denoise_slider.value()),
            color_match_strength=int(self._color_match_slider.value()),
            preserve_original_mouth=self._preserve_mouth_chk.isChecked(),
            mask_feather_px=self._mask_feather_px,
            mask_invert=self._mask_inverted,
            preset=self._preset_combo.currentText().lower(),
        )

    def _open_mask_editor(self) -> None:
        if self._state.target_path is None or not self._state.target_path.is_file():
            self._set_status("Select a target image before opening the Manual Mask Editor")
            return
        if self._state.target_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            self._set_status("Manual Mask Editor supports images only (PNG/JPG/WEBP)")
            return
        import cv2

        img = cv2.imread(str(self._state.target_path), cv2.IMREAD_COLOR)
        if img is None:
            self._set_status("Target image could not be loaded for mask editing")
            return
        dlg = MaskEditorDialog(
            img,
            initial_mask=self._manual_mouth_mask,
            feather_px=self._mask_feather_px,
            inverted=self._mask_inverted,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._manual_mouth_mask = dlg.result_mask
            self._mask_feather_px = dlg.result_feather_px
            self._mask_inverted = dlg.result_inverted
            st = inspect_mask(self._manual_mouth_mask)
            self._mask_state.setText(
                f"Mask: {st.coverage_ratio * 100.0:.1f}% (feather {self._mask_feather_px}px)"
            )
            self._clear_mask_btn.setEnabled(not st.is_empty)
            self._set_status("Manual mouth mask updated")

    def _clear_manual_mask(self) -> None:
        self._manual_mouth_mask = None
        self._mask_state.setText("Mask: none (0.0%)")
        self._clear_mask_btn.setEnabled(False)
        self._preserve_mouth_chk.setChecked(False)
        self._set_status("Manual mouth mask cleared")

    def _render_comparison_preview(self) -> None:
        if self._after_pixmap is None:
            return
        mode = self._compare_combo.currentText()
        if mode == "Before" and self._before_pixmap is not None:
            chosen = self._before_pixmap
        elif mode == "Split" and self._before_pixmap is not None:
            size = self._after_pixmap.size()
            before_s = self._before_pixmap.scaled(size, Qt.AspectRatioMode.IgnoreAspectRatio)
            composite = QPixmap(self._after_pixmap)
            split_x = int(composite.width() * (self._compare_slider.value() / 100.0))
            painter = QPainter(composite)
            painter.drawPixmap(0, 0, before_s, 0, 0, split_x, composite.height())
            painter.setPen(QColor("#43c0e8"))
            painter.drawLine(split_x, 0, split_x, composite.height())
            painter.end()
            chosen = composite
        else:
            chosen = self._after_pixmap
        self._live_preview.setPixmap(
            chosen.scaled(
                self._live_preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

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

    def _persist_settings(
        self,
        *,
        model_path: object = ...,
        enhance_model_path: object = ...,
        prefer_cuda: bool | None = None,
        output_dir: object = ...,
    ) -> None:
        current, _warning = self._settings_store.load()
        self._settings_store.save(
            UserSettings(
                self._state.capture_profile,
                model_path=current.model_path if model_path is ... else model_path,  # type: ignore[arg-type]
                prefer_cuda=current.prefer_cuda if prefer_cuda is None else prefer_cuda,
                enhance_model_path=(
                    current.enhance_model_path
                    if enhance_model_path is ...
                    else enhance_model_path  # type: ignore[arg-type]
                ),
                output_dir=current.output_dir if output_dir is ... else output_dir,  # type: ignore[arg-type]
            )
        )

    def _refresh_model_selectors(self) -> None:
        """Populate independent Swap and Enhancement selectors without changing active choice."""
        registry = ModelRegistry.for_current_user()
        managed_dir = registry.path.parent / "models"
        swap_items: list[tuple[str, str]] = []
        enh_items: list[tuple[str, str]] = []
        try:
            registry.load()
            for manifest in registry.list_models():
                if not manifest.enabled:
                    continue
                path = managed_dir / manifest.filename
                if not path.is_file():
                    ext = manifest.extra.get("external_path")
                    path = Path(ext) if isinstance(ext, str) and ext.strip() else path
                if not path.is_file():
                    continue
                if manifest.task is ModelTask.FACE_SWAP:
                    swap_items.append((f"{manifest.display_name} ({manifest.license.status.value})", str(path)))
                elif manifest.task in {ModelTask.FACE_ENHANCE, ModelTask.FACE_RESTORE}:
                    enh_items.append((f"{manifest.display_name} ({manifest.license.status.value})", str(path)))
        except Exception as error:
            get_logger().warning("Could not refresh model selectors from registry: %s", error)

        current_swap = str(self._engine._model_path) if isinstance(self._engine, InsightFaceImageEngine) else None
        current_enh = str(self._enhance_engine._model_path) if self._enhance_engine is not None else None

        self._suppress_selector_events = True
        try:
            self._swap_combo.clear()
            self._swap_combo.addItem("None", None)
            for label, path_str in swap_items:
                self._swap_combo.addItem(label, path_str)
            if current_swap is not None:
                idx = self._swap_combo.findData(current_swap)
                if idx >= 0:
                    self._swap_combo.setCurrentIndex(idx)
                else:
                    self._swap_combo.addItem(Path(current_swap).stem, current_swap)
                    self._swap_combo.setCurrentIndex(self._swap_combo.count() - 1)

            self._enhance_combo.clear()
            self._enhance_combo.addItem("None", None)
            for label, path_str in enh_items:
                self._enhance_combo.addItem(label, path_str)
            if current_enh is not None:
                idx = self._enhance_combo.findData(current_enh)
                if idx >= 0:
                    self._enhance_combo.setCurrentIndex(idx)
                else:
                    self._enhance_combo.addItem(Path(current_enh).stem, current_enh)
                    self._enhance_combo.setCurrentIndex(self._enhance_combo.count() - 1)
        finally:
            self._suppress_selector_events = False

    def _on_swap_combo_changed(self, index: int) -> None:
        if self._suppress_selector_events or index < 0:
            return
        data = self._swap_combo.itemData(index)
        if data is None:
            self._clear_swap_engine()
            return
        self._apply_swap_model_path(Path(str(data)))

    def _on_enhance_combo_changed(self, index: int) -> None:
        if self._suppress_selector_events or index < 0:
            return
        data = self._enhance_combo.itemData(index)
        if data is None:
            self._clear_enhance_engine()
            return
        self._apply_enhance_model_path(Path(str(data)))

    def _validate_model_task(self, path: Path, allowed_tasks: set[ModelTask]) -> tuple[bool, str]:
        report = ModelValidator().validate(path)
        if not report.format_valid or not report.metadata_valid:
            return False, report.notes or "Invalid or corrupted ONNX model"
        compat = ModelCompatibilityAnalyzer().analyze(report)
        if compat.task not in allowed_tasks:
            expected = ", ".join(sorted(t.value for t in allowed_tasks))
            return (
                False,
                f"Incompatible model task '{compat.task.value}' (expected: {expected})",
            )
        return True, compat.notes

    def _apply_swap_model_path(self, model_path: Path) -> None:
        ok, detail = self._validate_model_task(model_path, {ModelTask.FACE_SWAP})
        if not ok:
            self._set_status(f"Face Swap model rejected: {detail}")
            self._refresh_model_selectors()
            return
        candidate = InsightFaceImageEngine(model_path, self._prefer_cuda.isChecked())
        issues = candidate.validate()
        if issues:
            self._refresh_engine_issues(issues)
            self._set_status("Face Swap model rejected: " + "; ".join(issues))
            self._refresh_model_selectors()
            return
        self._engine = candidate
        self._engine_state.setText(f"{model_path.stem} (insightface-image-v1, INTERNAL TESTING)")
        self._clear_swap_btn.setEnabled(True)
        self._refresh_engine_issues([])
        self._persist_settings(model_path=str(model_path))
        self._refresh_model_selectors()
        self._set_status(f"Face Swap model selected: {model_path.name}")
        self._refresh_readiness()

    def _clear_swap_engine(self) -> None:
        self._engine = NoEngine()
        self._engine_state.setText("None (Face Swap disabled)")
        self._clear_swap_btn.setEnabled(False)
        self._refresh_engine_issues([])
        self._persist_settings(model_path=None)
        self._suppress_selector_events = True
        try:
            self._swap_combo.setCurrentIndex(0)
        finally:
            self._suppress_selector_events = False
        self._set_status("Face Swap model cleared (set to None)")
        self._refresh_readiness()

    def _apply_enhance_model_path(self, model_path: Path) -> None:
        ok, detail = self._validate_model_task(
            model_path, {ModelTask.FACE_ENHANCE, ModelTask.FACE_RESTORE}
        )
        if not ok:
            self._set_status(f"Face Enhancement model rejected: {detail}")
            self._refresh_model_selectors()
            return
        candidate = OnnxFaceRestoreEngine(model_path, self._prefer_cuda.isChecked())
        issues = candidate.validate()
        if issues:
            self._set_status("Enhancer rejected: " + "; ".join(issues))
            self._refresh_model_selectors()
            return
        if self._enhance_engine is not None:
            self._enhance_engine.release()
        self._enhance_engine = candidate
        self._enhance_state.setText(
            f"Enhancer: {model_path.stem} (onnx-face-restore-v1, INTERNAL TESTING)"
        )
        self._clear_enhance_btn.setEnabled(True)
        self._persist_settings(enhance_model_path=str(model_path))
        self._refresh_model_selectors()
        self._set_status(
            f"Face Enhancement model selected: {model_path.name} (INTERNAL TESTING ONLY)"
        )
        self._refresh_readiness()

    def _update_prefer_cuda(self, checked: bool) -> None:
        self._persist_settings(prefer_cuda=checked)
        if isinstance(self._engine, InsightFaceImageEngine) or self._enhance_engine is not None:
            self._set_status("CUDA preference saved; re-select models to apply")

    def _configure_engine(self) -> None:
        start_dir = str(DEFAULT_MODELS_DIR) if DEFAULT_MODELS_DIR.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Face Swap ONNX model",
            start_dir,
            "ONNX models (*.onnx)",
        )
        if not path:
            return
        self._apply_swap_model_path(Path(path))

    def _configure_enhance_engine(self) -> None:
        start_dir = str(DEFAULT_MODELS_DIR) if DEFAULT_MODELS_DIR.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Face Enhancement ONNX model (INTERNAL TESTING ONLY)",
            start_dir,
            "ONNX models (*.onnx)",
        )
        if not path:
            return
        self._apply_enhance_model_path(Path(path))

    def _clear_enhance_engine(self) -> None:
        if self._enhance_engine is not None:
            self._enhance_engine.release()
        self._enhance_engine = None
        self._enhance_state.setText("Enhancer: None (INTERNAL TESTING ONLY)")
        self._clear_enhance_btn.setEnabled(False)
        self._persist_settings(enhance_model_path=None)
        self._suppress_selector_events = True
        try:
            self._enhance_combo.setCurrentIndex(0)
        finally:
            self._suppress_selector_events = False
        self._set_status("Face Enhancement model cleared (set to None)")
        self._refresh_readiness()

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
        extra_dirs = tuple(
            folder
            for folder in (DEFAULT_MODELS_DIR, DEEP_LIVE_CAM_MODELS_DIR)
            if folder.is_dir()
        )
        hub = ModelHubWidget(
            registry,
            managed_dir,
            runtime=runtime,
            extra_model_dirs=extra_dirs,
            parent=dialog,
        )
        hub.model_activated.connect(
            lambda manifest, model_path: self._activate_registered_model(
                manifest, model_path, runtime
            )
        )
        layout.addWidget(hub)
        dialog.exec()
        self._refresh_model_selectors()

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
        if isinstance(activation.engine, OnnxFaceRestoreEngine):
            if self._enhance_engine is not None:
                self._enhance_engine.release()
            self._enhance_engine = activation.engine
            self._enhance_state.setText(
                f"Enhancer: {manifest.display_name} ({activation.adapter_id}, INTERNAL TESTING)"
            )
            self._clear_enhance_btn.setEnabled(True)
            self._persist_settings(enhance_model_path=str(model_path))
            msg = f"Face Enhancement model activated: {manifest.display_name}"
        else:
            self._engine = activation.engine
            self._engine_state.setText(f"{manifest.display_name} ({activation.adapter_id})")
            self._clear_swap_btn.setEnabled(True)
            self._refresh_engine_issues([])
            self._persist_settings(model_path=str(model_path))
            msg = f"Face Swap model activated: {manifest.display_name}"
        if activation.fallback_warning:
            msg = f"{msg} — {activation.fallback_warning}"
        self._refresh_model_selectors()
        self._set_status(msg)
        self._refresh_readiness()

    @staticmethod
    def _suggest_unique_output(target: Path, is_video: bool) -> Path:
        ext = ".mp4" if is_video else ".png"
        base = target.with_name(f"{target.stem}-vision{ext}")
        if not base.exists():
            return base
        counter = 2
        while True:
            candidate = target.with_name(f"{target.stem}-vision-{counter}{ext}")
            if not candidate.exists():
                return candidate
            counter += 1

    def _current_mode(self) -> ProcessingMode:
        return resolve_processing_mode(self._engine, self._enhance_engine)

    def _process_media(self) -> None:
        mode = self._current_mode()
        if mode is ProcessingMode.NONE:
            self._set_status("No processing model selected; choose a Face Swap or Face Enhancement model")
            return
        if self._state.target_path is None or not self._state.target_path.is_file():
            self._set_status("Select a valid target media file")
            return
        if mode in {ProcessingMode.SWAP_ONLY, ProcessingMode.SWAP_THEN_ENHANCE} and (
            self._state.source_path is None or not self._state.source_path.is_file()
        ):
            self._set_status("Select a valid source identity image for Face Swap")
            return

        is_video = self._state.target_path.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi"}
        if is_video and mode in {ProcessingMode.ENHANCE_ONLY, ProcessingMode.SWAP_THEN_ENHANCE}:
            self._set_status(
                "Video Face Enhancement is not enabled in v0.6.0 (set Enhancement to None for video swap)"
            )
            return

        suggested = self._suggest_unique_output(self._state.target_path, is_video)
        output, _ = QFileDialog.getSaveFileName(
            self,
            "Save processed media",
            str(suggested),
            "MP4 video (*.mp4)" if is_video else "PNG image (*.png);;JPEG image (*.jpg *.jpeg)",
        )
        if not output:
            return
        source_for_req = (
            self._state.source_path
            if self._state.source_path is not None
            else self._state.target_path
        )
        request = ProcessingRequest(
            source=source_for_req,
            target=self._state.target_path,
            output=Path(output),
            references=dict(self._state.reference_paths),
            detector_size=self._state.capture_profile.detector_size,
            many_faces=self._many_faces.isChecked(),
            keep_audio=self._keep_audio.isChecked(),
        )
        if mode is ProcessingMode.SWAP_ONLY and is_video:
            active_engine: ProcessingEngine = self._engine
            stage_text = "Processing video Face Swap..."
        else:
            refinement = self._current_refinement_settings()
            if refinement.preserve_original_mouth and (
                self._manual_mouth_mask is None or inspect_mask(self._manual_mouth_mask).is_empty
            ):
                self._set_status(
                    "Preserve Original Mouth requires a non-empty manual mask (open Mask Editor first)"
                )
                return
            active_engine = RefinedProcessingEngine(
                self._engine if mode in {ProcessingMode.SWAP_ONLY, ProcessingMode.SWAP_THEN_ENHANCE} else None,
                self._enhance_engine if mode in {ProcessingMode.ENHANCE_ONLY, ProcessingMode.SWAP_THEN_ENHANCE} else None,
                refinement,
                manual_mouth_mask=self._manual_mouth_mask,
            )
            if mode is ProcessingMode.SWAP_ONLY:
                stage_text = "Processing Face Swap + Refinement..."
            elif mode is ProcessingMode.ENHANCE_ONLY:
                stage_text = "Processing Face Enhancement + Refinement..."
            else:
                stage_text = "Processing Face Swap → Face Enhancement + Refinement..."

        if not is_video and self._state.target_path.is_file():
            before_pm = QPixmap(str(self._state.target_path))
            self._before_pixmap = before_pm if not before_pm.isNull() else None

        self._processing_job = ProcessingJob(active_engine, request)
        self._processing_job.succeeded.connect(self._processing_succeeded)
        self._processing_job.failed.connect(self._processing_failed)
        self._processing_job.finished.connect(self._processing_finished)
        self._process.setEnabled(False)
        self._swap_combo.setEnabled(False)
        self._enhance_combo.setEnabled(False)
        self._progress.setVisible(True)
        self._state_pill.setText("Processing")
        self._set_status(stage_text)
        self._processing_job.start()

    def _processing_succeeded(self, output: str) -> None:
        self._last_output_path = Path(output)
        self._open_output_btn.setEnabled(self._last_output_path.parent.is_dir())
        if self._last_output_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            pixmap = QPixmap(output)
            if not pixmap.isNull():
                self._after_pixmap = pixmap
                self._compare_combo.setEnabled(True)
                self._compare_slider.setEnabled(True)
                self._render_comparison_preview()
        self._state_pill.setText("Completed")
        self._set_status(f"Media saved: {output}")

    def _processing_failed(self, error: str) -> None:
        self._state_pill.setText("Failed")
        self._set_status(f"Processing failed: {error}")

    def _processing_finished(self) -> None:
        if self._processing_job is not None:
            self._processing_job.deleteLater()
        self._processing_job = None
        self._swap_combo.setEnabled(True)
        self._enhance_combo.setEnabled(True)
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
        mode = self._current_mode()
        swap_ready = isinstance(self._engine, InsightFaceImageEngine) and not self._engine.validate()
        enh_ready = self._enhance_engine is not None and not self._enhance_engine.validate()
        supported_target = bool(
            self._state.target_path
            and self._state.target_path.is_file()
            and self._state.target_path.suffix.lower()
            in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mkv", ".mov", ".avi"}
        )
        has_source = bool(self._state.source_path and self._state.source_path.is_file())
        is_video = bool(
            self._state.target_path
            and self._state.target_path.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi"}
        )

        if mode is ProcessingMode.NONE:
            self._mode_label.setText("Mode: None — No processing model selected")
            ready = False
        elif mode is ProcessingMode.SWAP_ONLY:
            name = Path(self._engine._model_path).stem if isinstance(self._engine, InsightFaceImageEngine) else "swap"
            self._mode_label.setText(f"Mode: Face Swap only — {name}")
            ready = swap_ready and supported_target and has_source
        elif mode is ProcessingMode.ENHANCE_ONLY:
            assert self._enhance_engine is not None
            self._mode_label.setText(
                f"Mode: Face Enhancement only — {self._enhance_engine._model_path.stem}"
            )
            ready = enh_ready and supported_target and not is_video
        else:
            assert self._enhance_engine is not None
            name = Path(self._engine._model_path).stem if isinstance(self._engine, InsightFaceImageEngine) else "swap"
            self._mode_label.setText(
                f"Mode: Face Swap → Face Enhancement — {name} → {self._enhance_engine._model_path.stem}"
            )
            ready = swap_ready and enh_ready and supported_target and has_source and not is_video

        self._process.setEnabled(ready and self._processing_job is None)
        live_ready = bool(
            self._camera_session is None
            and has_source
            and swap_ready
            and isinstance(self._engine, InsightFaceImageEngine)
        )
        self._processed_live.setEnabled(live_ready)
        if self._processing_job is None:
            if mode is ProcessingMode.NONE or (
                (mode is ProcessingMode.SWAP_ONLY and not swap_ready)
                or (mode is ProcessingMode.ENHANCE_ONLY and not enh_ready)
                or (mode is ProcessingMode.SWAP_THEN_ENHANCE and not (swap_ready and enh_ready))
            ):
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
