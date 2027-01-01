"""Model Hub UI (Phase F4) aligned with the Phase F1 Design System."""

from __future__ import annotations

from pathlib import Path
import re

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .models import (
    DuplicateModelError,
    ImportRequest,
    LicenseStatus,
    ModelCompatibilityAnalyzer,
    ModelImportError,
    ModelImporter,
    ModelLicenseMetadata,
    ModelManifest,
    ModelRegistry,
    ModelRuntime,
    ModelSource,
    ModelValidator,
    compute_sha256,
    is_commercial_eligible,
)

_ID_SANITIZE_RE = re.compile(r"[^a-z0-9._-]+")
_KNOWN_NON_COMMERCIAL_STEMS = ("inswapper", "gpen")


class _ModelImportWorker(QThread):
    """Runs ModelImporter off the Qt main thread so large copies never freeze the UI."""

    succeeded = Signal(object)
    failed = Signal(str, str)  # (error_code, message)

    def __init__(self, importer: ModelImporter, request: ImportRequest) -> None:
        super().__init__()
        self._importer = importer
        self._request = request

    def run(self) -> None:
        try:
            result = self._importer.import_model(self._request)
            self.succeeded.emit(result)
        except ModelImportError as error:
            self.failed.emit(error.code.value, str(error))
        except Exception as error:
            self.failed.emit("UNEXPECTED_ERROR", f"{type(error).__name__}: {error}")


class ModelHubWidget(QWidget):
    """Dedicated management panel for registered and imported ONNX models."""

    model_activated = Signal(object, object)  # (ModelManifest, Path)

    def __init__(
        self,
        registry: ModelRegistry,
        managed_dir: Path,
        runtime: ModelRuntime | None = None,
        extra_model_dirs: tuple[Path, ...] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._registry = registry
        self._managed_dir = managed_dir
        self._runtime = runtime or ModelRuntime()
        self._extra_model_dirs = extra_model_dirs
        self._importer = ModelImporter(managed_dir, registry)
        self._import_worker: _ModelImportWorker | None = None
        self._build()
        self._discover_extra_models()
        self.refresh()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        title = QLabel("MODEL HUB")
        title.setObjectName("product")
        header.addWidget(title)
        header.addStretch(1)
        self._import_btn = QPushButton("+ Import Model")
        self._import_btn.clicked.connect(self._import_clicked)
        header.addWidget(self._import_btn)
        layout.addLayout(header)

        subtitle = QLabel(
            "Manage registered ONNX models. Removing a model only removes its registry entry; "
            "original backup files are NEVER deleted."
        )
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(
            ["Name", "Task", "Size", "Origin", "License", "Adapter"]
        )
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self._table, 1)

        actions = QHBoxLayout()
        self._activate_btn = QPushButton("Set Active")
        self._activate_btn.clicked.connect(self._activate_selected)
        self._toggle_btn = QPushButton("Enable / Disable")
        self._toggle_btn.clicked.connect(self._toggle_selected)
        self._remove_btn = QPushButton("Remove from Registry")
        self._remove_btn.setObjectName("danger")
        self._remove_btn.clicked.connect(self._remove_selected)
        actions.addWidget(self._activate_btn)
        actions.addWidget(self._toggle_btn)
        actions.addWidget(self._remove_btn)
        actions.addStretch(1)
        layout.addLayout(actions)

        self._status = QLabel("Ready")
        self._status.setObjectName("muted")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

    def refresh(self) -> None:
        models = self._registry.list_models()
        self._table.setRowCount(len(models))
        for row, manifest in enumerate(models):
            size_mb = f"{manifest.file_size / (1024 * 1024):.1f} MB"
            lic_label = (
                "COMMERCIAL OK"
                if is_commercial_eligible(manifest.license)
                else manifest.license.status.value
            )
            adapter = self._runtime.find_adapter(manifest)
            adapter_label = adapter.adapter_id if adapter else "Adapter Required"
            name_text = manifest.display_name if manifest.enabled else f"{manifest.display_name} (disabled)"

            values = [
                name_text,
                manifest.task.value,
                size_mb,
                manifest.source.value,
                lic_label,
                adapter_label,
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, manifest.model_id)
                self._table.setItem(row, col, item)
        self._status.setText(f"{len(models)} registered model(s)")

    def _selected_manifest(self) -> ModelManifest | None:
        row = self._table.currentRow()
        if row < 0:
            return None
        item = self._table.item(row, 0)
        if item is None:
            return None
        model_id = item.data(Qt.ItemDataRole.UserRole)
        return self._registry.get(str(model_id)) if model_id else None

    def _import_clicked(self) -> None:
        if self._import_worker is not None and self._import_worker.isRunning():
            self._status.setText("An import is already in progress")
            return
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Import ONNX model", "", "ONNX models (*.onnx)"
        )
        if not path_str:
            return
        src = Path(path_str)
        raw_id = _ID_SANITIZE_RE.sub("-", src.stem.lower()).strip("-") or "imported-model"
        model_id = raw_id[:128] if len(raw_id) >= 2 else f"{raw_id}-model"
        request = ImportRequest(
            source_path=src,
            model_id=model_id,
            display_name=src.stem,
        )
        self._import_btn.setEnabled(False)
        self._status.setText(f"Importing '{src.name}' in background...")
        worker = _ModelImportWorker(self._importer, request)
        worker.succeeded.connect(self._on_import_succeeded)
        worker.failed.connect(self._on_import_failed)
        worker.finished.connect(self._on_import_finished)
        self._import_worker = worker
        worker.start()

    def _on_import_succeeded(self, result) -> None:
        self.refresh()
        self._status.setText(
            f"Imported '{result.manifest.display_name}' "
            f"(task={result.manifest.task.value}, license={LicenseStatus.UNKNOWN.value})"
        )

    def _on_import_failed(self, code: str, message: str) -> None:
        self._status.setText(f"Import rejected ({code}): {message}")

    def _on_import_finished(self) -> None:
        if self._import_worker is not None:
            self._import_worker.deleteLater()
        self._import_worker = None
        self._import_btn.setEnabled(True)

    def _discover_extra_models(self) -> None:
        """Read-only discovery of existing local .onnx models (e.g. Live-Cam/models)."""
        if not self._extra_model_dirs:
            return
        existing = self._registry.list_models()
        existing_keys = {(m.filename.lower(), m.file_size) for m in existing}
        existing_ids = {m.model_id for m in existing}
        validator = ModelValidator()
        analyzer = ModelCompatibilityAnalyzer()
        added = 0
        for folder in self._extra_model_dirs:
            if not folder.is_dir():
                continue
            for model_file in sorted(folder.glob("*.onnx")):
                if model_file.is_symlink() or not model_file.is_file():
                    continue
                try:
                    size = model_file.stat().st_size
                except OSError:
                    continue
                if (model_file.name.lower(), size) in existing_keys:
                    continue
                report = validator.validate(model_file)
                if not report.format_valid or not report.metadata_valid or report.metadata is None:
                    continue
                compat = analyzer.analyze(report)
                raw_id = _ID_SANITIZE_RE.sub("-", model_file.stem.lower()).strip("-") or "local-model"
                model_id = raw_id[:128] if len(raw_id) >= 2 else f"{raw_id}-model"
                if model_id in existing_ids:
                    model_id = f"{model_id[:118]}-local"
                stem_lower = model_file.stem.lower()
                lic_status = (
                    LicenseStatus.NON_COMMERCIAL
                    if any(k in stem_lower for k in _KNOWN_NON_COMMERCIAL_STEMS)
                    else LicenseStatus.UNKNOWN
                )
                manifest = ModelManifest(
                    model_id=model_id,
                    display_name=model_file.stem,
                    task=compat.task,
                    filename=model_file.name,
                    sha256=report.sha256,
                    file_size=report.file_size,
                    inputs=report.metadata.inputs,
                    outputs=report.metadata.outputs,
                    opset_version=report.metadata.opset_version,
                    compatibility_notes=compat.notes,
                    source=ModelSource.ORIGINAL_PRESERVED,
                    license=ModelLicenseMetadata(
                        status=lic_status,
                        notes="Auto-discovered local model (INTERNAL_TESTING_ONLY)",
                    ),
                    extra={
                        "external_path": str(model_file.resolve()),
                        "internal_testing_only": True,
                    },
                )
                try:
                    self._registry.register(manifest)
                    existing_keys.add((model_file.name.lower(), size))
                    existing_ids.add(model_id)
                    added += 1
                except DuplicateModelError:
                    continue
        if added:
            self._registry.save()

    def _resolve_model_path(self, manifest: ModelManifest) -> Path | None:
        managed_path = self._managed_dir / manifest.filename
        if managed_path.is_file():
            return managed_path
        external = manifest.extra.get("external_path")
        if isinstance(external, str) and external.strip():
            ext_path = Path(external)
            if ext_path.is_file() and ext_path.suffix.lower() == ".onnx":
                return ext_path
        return None

    def _activate_selected(self) -> None:
        manifest = self._selected_manifest()
        if manifest is None:
            self._status.setText("Select a model first")
            return
        adapter = self._runtime.find_adapter(manifest)
        if adapter is None:
            self._status.setText(
                f"Cannot activate '{manifest.display_name}': no compatible adapter available"
            )
            return
        model_path = self._resolve_model_path(manifest)
        if model_path is None:
            self._status.setText(
                f"Cannot activate '{manifest.display_name}': file missing from managed or linked storage"
            )
            return
        try:
            actual_sha256 = compute_sha256(model_path)
        except OSError as error:
            self._status.setText(
                f"Cannot activate '{manifest.display_name}': unreadable file ({type(error).__name__})"
            )
            return
        if actual_sha256 != manifest.sha256:
            self._status.setText(
                f"Integrity check failed for '{manifest.display_name}': SHA-256 mismatch"
            )
            return
        self.model_activated.emit(manifest, model_path)
        self._status.setText(f"Activated '{manifest.display_name}' via {adapter.adapter_id}")

    def _toggle_selected(self) -> None:
        manifest = self._selected_manifest()
        if manifest is None:
            self._status.setText("Select a model first")
            return
        self._registry.update_metadata(manifest.model_id, enabled=not manifest.enabled)
        self._registry.save()
        self.refresh()

    def _remove_selected(self) -> None:
        manifest = self._selected_manifest()
        if manifest is None:
            self._status.setText("Select a model first")
            return
        reply = QMessageBox.question(
            self,
            "Remove from Model Registry",
            f"Remove '{manifest.display_name}' from Vision-Studio's registry?\n\n"
            "Original preserved backup files will NOT be deleted.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._registry.remove_entry(manifest.model_id)
        self._registry.save()
        self.refresh()
        self._status.setText(f"Removed '{manifest.display_name}' from registry")
