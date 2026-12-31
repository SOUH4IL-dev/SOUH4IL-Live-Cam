"""Unit and regression tests for Phase F2 model manifest, license, and registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from souh4il_vision_studio.models import (
    DuplicateModelError,
    LicenseStatus,
    MANIFEST_SCHEMA_VERSION,
    ModelLicenseMetadata,
    ModelManifest,
    ModelRegistry,
    ModelSource,
    ModelTask,
    REGISTRY_SCHEMA_VERSION,
    RegistryCorruptionError,
    RegistryError,
    TensorSpec,
    UnsupportedSchemaError,
)

_SHA_A = "a" * 64
_SHA_B = "b" * 64


def _make_manifest(
    model_id: str = "inswapper-128",
    filename: str = "inswapper_128.onnx",
    sha256: str = _SHA_A,
    task: ModelTask = ModelTask.FACE_SWAP,
    license_meta: ModelLicenseMetadata | None = None,
) -> ModelManifest:
    return ModelManifest(
        model_id=model_id,
        display_name="InSwapper 128",
        task=task,
        filename=filename,
        sha256=sha256,
        file_size=554253681,
        inputs=(
            TensorSpec("target", (1, 3, 128, 128), "float32"),
            TensorSpec("source", (1, 512), "float32"),
        ),
        outputs=(TensorSpec("output", (1, 3, 128, 128), "float32"),),
        opset_version=11,
        precision="fp32",
        source=ModelSource.ORIGINAL_PRESERVED,
        license=license_meta
        or ModelLicenseMetadata(
            status=LicenseStatus.NON_COMMERCIAL,
            license_name="InsightFace Non-Commercial",
            notes="Research only",
        ),
    )


class ModelLicenseMetadataTests(unittest.TestCase):
    def test_missing_license_defaults_to_unknown(self) -> None:
        meta = ModelLicenseMetadata.from_dict(None)
        self.assertEqual(meta.status, LicenseStatus.UNKNOWN)
        self.assertFalse(meta.commercial_use_allowed)
        self.assertFalse(meta.redistribution_allowed)

    def test_all_supported_states_round_trip(self) -> None:
        for status in LicenseStatus:
            evidence = "https://example.invalid/license" if status is LicenseStatus.APPROVED else None
            meta = ModelLicenseMetadata(
                status=status,
                evidence_reference=evidence,
                commercial_use_allowed=(status is LicenseStatus.APPROVED),
            )
            self.assertEqual(ModelLicenseMetadata.from_dict(meta.to_dict()), meta)

    def test_non_commercial_and_unknown_reject_commercial_flag(self) -> None:
        with self.assertRaises(ValueError):
            ModelLicenseMetadata(status=LicenseStatus.NON_COMMERCIAL, commercial_use_allowed=True)
        with self.assertRaises(ValueError):
            ModelLicenseMetadata(status=LicenseStatus.UNKNOWN, commercial_use_allowed=True)
        with self.assertRaises(ValueError):
            ModelLicenseMetadata(status=LicenseStatus.APPROVED)  # missing evidence_reference


class ModelManifestTests(unittest.TestCase):
    def test_round_trip_preserves_extra_fields(self) -> None:
        manifest = _make_manifest()
        payload = manifest.to_dict()
        payload["future_field"] = "keep-me"
        restored = ModelManifest.from_dict(payload)
        self.assertEqual(restored.model_id, manifest.model_id)
        self.assertEqual(restored.to_dict()["future_field"], "keep-me")

    def test_rejects_invalid_sha256_and_schema_and_tensors(self) -> None:
        with self.assertRaises(ValueError):
            _make_manifest(sha256="not-a-sha")
        with self.assertRaises(ValueError):
            TensorSpec("bad", (-1, 3))
        bad = _make_manifest().to_dict()
        bad["schema_version"] = MANIFEST_SCHEMA_VERSION + 1
        with self.assertRaises(ValueError):
            ModelManifest.from_dict(bad)
        with self.assertRaises(ValueError):
            _make_manifest(filename="sub/model.onnx")

    def test_rejects_unsafe_filenames(self) -> None:
        unsafe = [
            "",
            "   ",
            ".",
            "..",
            "../evil.onnx",
            "..\\evil.onnx",
            "nested/dir/model.onnx",
            "nested\\dir\\model.onnx",
            "/abs/model.onnx",
            "C:\\Windows\\model.onnx",
            "C:model.onnx",
            "\\\\server\\share\\model.onnx",
            "bad\x00.onnx",
        ]
        for bad_name in unsafe:
            with self.subTest(filename=bad_name):
                with self.assertRaises(ValueError):
                    _make_manifest(filename=bad_name)


class ModelRegistryTests(unittest.TestCase):
    def test_register_list_get_persist_and_update(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "models-registry.json"
            reg = ModelRegistry(path)
            reg.load()
            res = reg.register(_make_manifest())
            self.assertEqual(res.status, "registered")
            reg.update_metadata("inswapper-128", enabled=False, display_name="Renamed")
            reg.save()

            reloaded = ModelRegistry(path)
            reloaded.load()
            item = reloaded.get("inswapper-128")
            self.assertIsNotNone(item)
            self.assertEqual(item.display_name, "Renamed")
            self.assertFalse(item.enabled)
            self.assertEqual(len(reloaded.list_models()), 1)

    def test_duplicate_policy(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            reg = ModelRegistry(Path(d) / "models-registry.json")
            reg.register(_make_manifest(model_id="m1", filename="a.onnx", sha256=_SHA_A))
            # Same SHA-256 -> content duplicate (no overwrite)
            dup = reg.register(_make_manifest(model_id="m2", filename="b.onnx", sha256=_SHA_A))
            self.assertEqual(dup.status, "duplicate_content")
            self.assertEqual(dup.manifest.model_id, "m1")
            # Same ID, different SHA-256 -> reject
            with self.assertRaises(DuplicateModelError):
                reg.register(_make_manifest(model_id="m1", filename="a.onnx", sha256=_SHA_B))
            # Same filename, different SHA-256, different ID -> allowed as distinct
            other = reg.register(_make_manifest(model_id="m3", filename="a.onnx", sha256=_SHA_B))
            self.assertEqual(other.status, "registered")
            self.assertEqual(len(reg.list_models()), 2)

    def test_corrupt_registry_is_not_silently_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "models-registry.json"
            path.write_text("{corrupt-json", encoding="utf-8")
            reg = ModelRegistry(path)
            with self.assertRaises(RegistryCorruptionError):
                reg.load()
            self.assertEqual(path.read_text(encoding="utf-8"), "{corrupt-json")

    def test_migration_v0_to_v1_is_idempotent_and_creates_backup(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "models-registry.json"
            legacy_entry = _make_manifest().to_dict()
            legacy_entry.pop("schema_version")
            legacy_entry.pop("task")
            legacy_entry.pop("source")
            legacy_payload = {"schema_version": 0, "models": [legacy_entry], "custom_note": "ok"}
            path.write_text(json.dumps(legacy_payload), encoding="utf-8")

            reg = ModelRegistry(path)
            with self.assertRaises(UnsupportedSchemaError):
                reg.load()
            self.assertTrue(reg.migrate_if_needed())
            self.assertTrue(path.with_suffix(".json.bak").is_file())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["schema_version"], REGISTRY_SCHEMA_VERSION)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["custom_note"], "ok")
            # Second call is idempotent no-op
            self.assertFalse(reg.migrate_if_needed())

    def test_interrupted_save_leaves_previous_registry_intact(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "models-registry.json"
            reg = ModelRegistry(path)
            reg.register(_make_manifest())
            reg.save()
            before = path.read_text(encoding="utf-8")
            reg.register(_make_manifest(model_id="second", filename="second.onnx", sha256=_SHA_B))
            with patch("souh4il_vision_studio.models.registry.os.replace", side_effect=OSError("disk")):
                with self.assertRaises(OSError):
                    reg.save()
            self.assertEqual(path.read_text(encoding="utf-8"), before)
            self.assertEqual(list(Path(d).glob("*.tmp")), [])

    def test_save_calls_fsync_before_atomic_replace(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "models-registry.json"
            reg = ModelRegistry(path)
            reg.register(_make_manifest())
            events: list[str] = []

            real_fsync = __import__("os").fsync
            real_replace = __import__("os").replace

            def tracked_fsync(fd: int) -> None:
                events.append("fsync")
                real_fsync(fd)

            def tracked_replace(src: Path, dst: Path) -> None:
                events.append("replace")
                real_replace(src, dst)

            with (
                patch("souh4il_vision_studio.models.registry.os.fsync", side_effect=tracked_fsync),
                patch("souh4il_vision_studio.models.registry.os.replace", side_effect=tracked_replace),
            ):
                reg.save()

            self.assertEqual(events[:2], ["fsync", "replace"])

    def test_registry_refuses_backup_path_and_remove_never_deletes_model_file(self) -> None:
        with self.assertRaises(RegistryError):
            ModelRegistry(Path("BACKUPS/VISION_STUDIO/ORIGINAL_MODELS/models-registry.json"))

        with tempfile.TemporaryDirectory() as d:
            model_file = Path(d) / "preserved.onnx"
            model_file.write_bytes(b"synthetic-model")
            digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
            reg = ModelRegistry(Path(d) / "models-registry.json")
            reg.register(_make_manifest(model_id="pres", filename="preserved.onnx", sha256=digest))
            reg.remove_entry("pres")
            self.assertTrue(model_file.is_file())
            self.assertEqual(hashlib.sha256(model_file.read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
