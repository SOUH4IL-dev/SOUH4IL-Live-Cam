"""Advanced Manual Mouth Mask Editor (Phase F12).

Features:
- Brush & Eraser painting directly over image coordinates
- Brush Size, Brush Hardness, Feather / Edge Softness
- Zoom (buttons + wheel), Pan (middle-drag or Shift+drag), Fit to Image
- Bounded Undo / Redo history stack
- Clear, Invert, Overlay Toggle, Overlay Opacity, Show Original, Mask-Only Preview
- Save / Load sidecar PNG mask with strict dimension validation
- Never modifies the source image
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .refinement import inspect_mask, load_mask_png, refine_mask, save_mask_png

_MAX_HISTORY = 20


class MaskCanvasWidget(QWidget):
    """Interactive zoom/pan canvas for painting a single-channel float32 mask."""

    mask_changed = Signal()

    def __init__(
        self,
        image_bgr: np.ndarray,
        initial_mask: np.ndarray | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(480, 360)
        self._image_bgr = image_bgr.copy()
        self._h, self._w = self._image_bgr.shape[:2]
        rgb = cv2.cvtColor(self._image_bgr, cv2.COLOR_BGR2RGB).copy()
        self._qimage = QImage(
            rgb.data, self._w, self._h, 3 * self._w, QImage.Format.Format_RGB888
        ).copy()

        if initial_mask is not None and initial_mask.shape[:2] == (self._h, self._w):
            self._mask = np.clip(initial_mask.astype(np.float32), 0.0, 1.0).copy()
        else:
            self._mask = np.zeros((self._h, self._w), dtype=np.float32)

        self._undo: deque[np.ndarray] = deque(maxlen=_MAX_HISTORY)
        self._redo: deque[np.ndarray] = deque(maxlen=_MAX_HISTORY)

        self.tool: str = "brush"  # "brush" | "eraser"
        self.brush_size: int = 28
        self.brush_hardness: float = 0.75  # 0.0..1.0
        self.overlay_opacity: float = 0.55  # 0.0..1.0
        self.show_overlay: bool = True
        self.show_original_only: bool = False
        self.mask_preview_only: bool = False
        self.feather_px: int = 12
        self.invert_display: bool = False

        self._zoom: float = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._fit_pending: bool = True
        self._painting: bool = False
        self._panning: bool = False
        self._last_pan_pos = QPointF()
        self._last_img_pt: tuple[float, float] | None = None
        self._cursor_pos = QPointF(-1000.0, -1000.0)

    @property
    def mask(self) -> np.ndarray:
        return self._mask.copy()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def _push_history(self) -> None:
        self._undo.append(self._mask.copy())
        self._redo.clear()

    def undo(self) -> None:
        if not self._undo:
            return
        self._redo.append(self._mask.copy())
        self._mask = self._undo.pop()
        self.update()
        self.mask_changed.emit()

    def redo(self) -> None:
        if not self._redo:
            return
        self._undo.append(self._mask.copy())
        self._mask = self._redo.pop()
        self.update()
        self.mask_changed.emit()

    def clear_mask(self) -> None:
        self._push_history()
        self._mask.fill(0.0)
        self.update()
        self.mask_changed.emit()

    def invert_mask(self) -> None:
        self._push_history()
        self._mask = np.clip(1.0 - self._mask, 0.0, 1.0)
        self.update()
        self.mask_changed.emit()

    def set_mask(self, mask: np.ndarray) -> None:
        if mask.shape[:2] != (self._h, self._w):
            raise ValueError("Mask dimensions do not match image dimensions")
        self._push_history()
        self._mask = np.clip(mask.astype(np.float32), 0.0, 1.0).copy()
        self.update()
        self.mask_changed.emit()

    def fit_to_view(self) -> None:
        vw, vh = max(1, self.width()), max(1, self.height())
        scale = min(vw / max(1, self._w), vh / max(1, self._h)) * 0.96
        self._zoom = max(0.05, min(16.0, scale))
        self._pan = QPointF(0.0, 0.0)
        self._fit_pending = False
        self.update()

    def zoom_by(self, factor: float) -> None:
        self._zoom = max(0.05, min(16.0, self._zoom * factor))
        self.update()

    def _image_rect(self) -> QRectF:
        dw = self._w * self._zoom
        dh = self._h * self._zoom
        x = (self.width() - dw) * 0.5 + self._pan.x()
        y = (self.height() - dh) * 0.5 + self._pan.y()
        return QRectF(x, y, dw, dh)

    def widget_to_image(self, pos: QPointF) -> tuple[float, float]:
        rect = self._image_rect()
        ix = (pos.x() - rect.left()) / max(self._zoom, 1e-6)
        iy = (pos.y() - rect.top()) / max(self._zoom, 1e-6)
        return ix, iy

    def paint_dab(self, cx: float, cy: float, radius: float | None = None, is_eraser: bool | None = None) -> None:
        r = max(1.0, float(self.brush_size if radius is None else radius) * 0.5)
        erase = (self.tool == "eraser") if is_eraser is None else is_eraser
        x0 = max(0, int(np.floor(cx - r)))
        x1 = min(self._w, int(np.ceil(cx + r)) + 1)
        y0 = max(0, int(np.floor(cy - r)))
        y1 = min(self._h, int(np.ceil(cy + r)) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        inner = r * float(np.clip(self.brush_hardness, 0.0, 0.99))
        falloff = np.clip((r - dist) / max(r - inner, 1e-4), 0.0, 1.0).astype(np.float32)
        region = self._mask[y0:y1, x0:x1]
        if erase:
            region *= (1.0 - falloff)
        else:
            np.maximum(region, falloff, out=region)

    def _paint_stroke(self, p0: tuple[float, float], p1: tuple[float, float]) -> None:
        dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        step = max(1.0, self.brush_size * 0.2)
        steps = max(1, int(np.ceil(dist / step)))
        for i in range(steps + 1):
            t = i / steps
            self.paint_dab(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_pending:
            self.fit_to_view()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._cursor_pos = pos
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self._panning = True
            self._last_pan_pos = pos
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._push_history()
            self._painting = True
            pt = self.widget_to_image(pos)
            self.paint_dab(pt[0], pt[1])
            self._last_img_pt = pt
            self.update()
            self.mask_changed.emit()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._cursor_pos = pos
        if self._panning:
            delta = pos - self._last_pan_pos
            self._pan += delta
            self._last_pan_pos = pos
            self.update()
            return
        if self._painting:
            pt = self.widget_to_image(pos)
            if self._last_img_pt is not None:
                self._paint_stroke(self._last_img_pt, pt)
            else:
                self.paint_dab(pt[0], pt[1])
            self._last_img_pt = pt
            self.update()
            self.mask_changed.emit()
        else:
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._painting = False
        self._panning = False
        self._last_img_pt = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_by(1.15)
        elif delta < 0:
            self.zoom_by(1.0 / 1.15)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#08111b"))
        if self._fit_pending:
            self.fit_to_view()
        rect = self._image_rect()

        if self.mask_preview_only:
            disp = refine_mask(self._mask, feather_px=self.feather_px, invert=self.invert_display)
            u8 = np.clip(np.round(disp * 255.0), 0, 255).astype(np.uint8)
            qmask = QImage(u8.data, self._w, self._h, self._w, QImage.Format.Format_Grayscale8).copy()
            painter.drawImage(rect, qmask)
        else:
            painter.drawImage(rect, self._qimage)
            if self.show_overlay and not self.show_original_only:
                disp = refine_mask(self._mask, feather_px=0, invert=self.invert_display)
                rgba = np.zeros((self._h, self._w, 4), dtype=np.uint8)
                # Cyan overlay for manually included mouth region
                rgba[..., 0] = 67
                rgba[..., 1] = 192
                rgba[..., 2] = 232
                rgba[..., 3] = np.clip(np.round(disp * 255.0 * self.overlay_opacity), 0, 255).astype(
                    np.uint8
                )
                qov = QImage(
                    rgba.data, self._w, self._h, 4 * self._w, QImage.Format.Format_RGBA8888
                ).copy()
                painter.drawImage(rect, qov)

        # Crisp brush cursor preview
        if self.underMouse() and not self._panning:
            pen = QPen(QColor("#82e0ff") if self.tool == "brush" else QColor("#ff8b7d"), 1.5)
            painter.setPen(pen)
            r = self.brush_size * 0.5 * self._zoom
            painter.drawEllipse(self._cursor_pos, r, r)
        painter.end()


class MaskEditorDialog(QDialog):
    """Modal advanced manual mouth mask editor dialog."""

    def __init__(
        self,
        image_bgr: np.ndarray,
        initial_mask: np.ndarray | None = None,
        feather_px: int = 12,
        inverted: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Vision-Studio — Manual Mouth Mask Editor (ADVANCED)")
        self.setMinimumSize(940, 620)
        self._canvas = MaskCanvasWidget(image_bgr, initial_mask=initial_mask, parent=self)
        self._canvas.feather_px = feather_px
        self._canvas.invert_display = inverted
        self._build(feather_px, inverted)
        self._update_stats()

    @property
    def result_mask(self) -> np.ndarray:
        return self._canvas.mask

    @property
    def result_feather_px(self) -> int:
        return int(self._feather_slider.value())

    @property
    def result_inverted(self) -> bool:
        return self._invert_chk.isChecked()

    def _build(self, feather_px: int, inverted: bool) -> None:
        root = QVBoxLayout(self)

        # Toolbar row
        bar = QHBoxLayout()
        self._brush_btn = QPushButton("Brush")
        self._brush_btn.setCheckable(True)
        self._brush_btn.setChecked(True)
        self._brush_btn.clicked.connect(lambda: self._set_tool("brush"))
        self._eraser_btn = QPushButton("Eraser")
        self._eraser_btn.setCheckable(True)
        self._eraser_btn.clicked.connect(lambda: self._set_tool("eraser"))
        undo_btn = QPushButton("Undo")
        undo_btn.clicked.connect(self._canvas.undo)
        redo_btn = QPushButton("Redo")
        redo_btn.clicked.connect(self._canvas.redo)
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self._canvas.clear_mask)
        invert_btn = QPushButton("Invert")
        invert_btn.clicked.connect(self._canvas.invert_mask)
        zoom_in = QPushButton("Zoom +")
        zoom_in.clicked.connect(lambda: self._canvas.zoom_by(1.25))
        zoom_out = QPushButton("Zoom -")
        zoom_out.clicked.connect(lambda: self._canvas.zoom_by(0.8))
        fit_btn = QPushButton("Fit")
        fit_btn.clicked.connect(self._canvas.fit_to_view)
        for w in (self._brush_btn, self._eraser_btn, undo_btn, redo_btn, clear_btn, invert_btn, zoom_in, zoom_out, fit_btn):
            bar.addWidget(w)
        bar.addStretch(1)
        root.addLayout(bar)

        # Canvas
        root.addWidget(self._canvas, 1)
        self._canvas.mask_changed.connect(self._update_stats)

        # Sliders row
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Size"))
        self._size_slider = QSlider(Qt.Orientation.Horizontal)
        self._size_slider.setRange(2, 160)
        self._size_slider.setValue(28)
        self._size_slider.valueChanged.connect(lambda v: setattr(self._canvas, "brush_size", v))
        controls.addWidget(self._size_slider)

        controls.addWidget(QLabel("Hardness"))
        self._hard_slider = QSlider(Qt.Orientation.Horizontal)
        self._hard_slider.setRange(0, 100)
        self._hard_slider.setValue(75)
        self._hard_slider.valueChanged.connect(lambda v: setattr(self._canvas, "brush_hardness", v / 100.0))
        controls.addWidget(self._hard_slider)

        controls.addWidget(QLabel("Feather"))
        self._feather_slider = QSlider(Qt.Orientation.Horizontal)
        self._feather_slider.setRange(0, 50)
        self._feather_slider.setValue(feather_px)
        self._feather_slider.valueChanged.connect(self._on_feather_changed)
        controls.addWidget(self._feather_slider)

        controls.addWidget(QLabel("Opacity"))
        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(10, 100)
        self._opacity_slider.setValue(55)
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)
        controls.addWidget(self._opacity_slider)
        root.addLayout(controls)

        # View toggles & I/O
        toggles = QHBoxLayout()
        self._overlay_chk = QCheckBox("Overlay")
        self._overlay_chk.setChecked(True)
        self._overlay_chk.toggled.connect(self._on_overlay_toggled)
        self._orig_chk = QCheckBox("Show Original")
        self._orig_chk.toggled.connect(self._on_orig_toggled)
        self._preview_chk = QCheckBox("Mask Preview")
        self._preview_chk.toggled.connect(self._on_preview_toggled)
        self._invert_chk = QCheckBox("Invert Export")
        self._invert_chk.setChecked(inverted)
        self._invert_chk.toggled.connect(self._on_invert_toggled)
        load_btn = QPushButton("Load Mask...")
        load_btn.clicked.connect(self._load_mask)
        save_btn = QPushButton("Save Mask...")
        save_btn.clicked.connect(self._save_mask)
        for w in (self._overlay_chk, self._orig_chk, self._preview_chk, self._invert_chk):
            toggles.addWidget(w)
        toggles.addStretch(1)
        toggles.addWidget(load_btn)
        toggles.addWidget(save_btn)
        root.addLayout(toggles)

        # Status & Apply/Cancel
        bottom = QHBoxLayout()
        self._stats = QLabel("Mask: empty (0.0%)")
        self._stats.setObjectName("muted")
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        apply_btn = QPushButton("Apply Mask")
        apply_btn.setObjectName("primary")
        apply_btn.clicked.connect(self.accept)
        bottom.addWidget(self._stats, 1)
        bottom.addWidget(cancel_btn)
        bottom.addWidget(apply_btn)
        root.addLayout(bottom)

    def _set_tool(self, tool: str) -> None:
        self._canvas.tool = tool
        self._brush_btn.setChecked(tool == "brush")
        self._eraser_btn.setChecked(tool == "eraser")

    def _on_feather_changed(self, value: int) -> None:
        self._canvas.feather_px = value
        self._canvas.update()

    def _on_opacity_changed(self, value: int) -> None:
        self._canvas.overlay_opacity = value / 100.0
        self._canvas.update()

    def _on_overlay_toggled(self, checked: bool) -> None:
        self._canvas.show_overlay = checked
        self._canvas.update()

    def _on_orig_toggled(self, checked: bool) -> None:
        self._canvas.show_original_only = checked
        self._canvas.update()

    def _on_preview_toggled(self, checked: bool) -> None:
        self._canvas.mask_preview_only = checked
        self._canvas.update()

    def _on_invert_toggled(self, checked: bool) -> None:
        self._canvas.invert_display = checked
        self._canvas.update()

    def _update_stats(self) -> None:
        st = inspect_mask(self._canvas.mask)
        if st.is_empty:
            self._stats.setText(f"Mask: empty (0.0%) • {st.width}×{st.height} • Shift+drag or middle-drag to pan")
        elif st.is_full:
            self._stats.setText(f"Mask: full (100.0%) • {st.width}×{st.height}")
        else:
            self._stats.setText(
                f"Mask coverage: {st.coverage_ratio * 100.0:.1f}% • {st.width}×{st.height} • Shift+drag to pan"
            )

    def _save_mask(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save manual mask PNG", "", "PNG image (*.png)")
        if not path:
            return
        try:
            save_mask_png(self._canvas.mask, Path(path))
            self._stats.setText(f"Mask saved: {Path(path).name}")
        except Exception as error:
            self._stats.setText(f"Save failed: {error}")

    def _load_mask(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load manual mask PNG", "", "PNG image (*.png)")
        if not path:
            return
        try:
            loaded = load_mask_png(Path(path), expected_shape=self._canvas.mask.shape[:2])
            self._canvas.set_mask(loaded)
        except Exception as error:
            self._stats.setText(f"Mask rejected: {error}")
