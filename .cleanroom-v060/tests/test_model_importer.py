"""Comprehensive unit, security, and failure tests for Phase F3.0 (offline synthetic ONNX)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import onnx
from onnx import TensorProto, helper

from souh4il_vision_studio.models import (
    ImportErrorCode,
    ImportRequest,
    LicenseStatus,
    ModelCompatibilityAnalyzer,
    ModelImportError,
    ModelImporter,
    ModelLicenseMetadata,
    ModelRegistry,
    ModelTask,
    ModelValidator,
    compute_sha256,
    is_commercial_eligible,
)


def _write_synthetic_onnx(
    path: Path,
    inputs: list[tuple[str, list[int]]],
    outputs: list[tuple[str, list[int]]],
) -> Path:
    in_infos = [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in inputs]
    out_infos = [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in outputs]
    node = helper.make_node("Identity", [inputs[0][0]], [outputs[0][0]])
    graph = helper.make_graph([node], "synthetic-test", in_infos, out_infos)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


class PhaseF30Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.src_dir = self.root / "src"
        self.managed_dir = self.root / "managed"
        self.src_dir.mkdir()
        self.registry = ModelRegistry(self.root / "models-registry.json")
        self.registry.load()
        self.importer = ModelImporter(self.managed_dir, self.registry)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_successful_import_and_sha256_equality(self) -> None:
        src = _write_synthetic_onnx(
            self.src_dir / "swap.onnx",
            [("target", [1, 3, 128, 128]), ("source", [1, 512])],
            [("output", [1, 3, 128, 128])],
        )
        src_hash = compute_sha256(src)
        res = self.importer.import_model(ImportRequest(src, "swap-1", "Test Swap"))
        self.assertTrue(src.is_file())
        self.assertTrue(res.destination_path.is_file())
        self.assertEqual(compute_sha256(res.destination_path), src_hash)
        self.assertEqual(res.manifest.sha256, src_hash)
        self.assertEqual(res.manifest.task, ModelTask.FACE_SWAP)
        self.assertTrue(res.compatibility.adapter_available)
        self.assertFalse(res.compatibility.runtime_compatibility_verified)
        self.assertEqual(res.manifest.license.status, LicenseStatus.UNKNOWN)
        self.assertFalse(is_commercial_eligible(res.manifest.license))

    def test_existing_filename_collision_rejected(self) -> None:
        self.managed_dir.mkdir()
        (self.managed_dir / "collide.onnx").write_bytes(b"existing")
        src = _write_synthetic_onnx(
            self.src_dir / "collide.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        with self.assertRaises(ModelImportError) as ctx:
            self.importer.import_model(ImportRequest(src, "m-col", "Collide"))
        self.assertEqual(ctx.exception.code, ImportErrorCode.EXISTING_FILE_COLLISION)
        self.assertEqual((self.managed_dir / "collide.onnx").read_bytes(), b"existing")

    def test_duplicate_model_detection(self) -> None:
        src = _write_synthetic_onnx(
            self.src_dir / "dup1.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        self.importer.import_model(ImportRequest(src, "dup-id", "First"))
        with self.assertRaises(ModelImportError) as ctx:
            self.importer.import_model(
                ImportRequest(src, "dup-id-2", "Second", target_filename="dup2.onnx")
            )
        self.assertEqual(ctx.exception.code, ImportErrorCode.DUPLICATE_MODEL)

    def test_invalid_extension_empty_corrupted_missing(self) -> None:
        txt = self.src_dir / "bad.txt"
        txt.write_text("not onnx", encoding="utf-8")
        empty = self.src_dir / "empty.onnx"
        empty.write_bytes(b"")
        corrupt = self.src_dir / "corrupt.onnx"
        corrupt.write_bytes(b"corrupt-bytes")
        missing = self.src_dir / "missing.onnx"
        for p, mid in [(txt, "m1"), (empty, "m2"), (corrupt, "m3"), (missing, "m4")]:
            with self.subTest(path=p.name):
                with self.assertRaises(ModelImportError) as ctx:
                    self.importer.import_model(ImportRequest(p, mid, mid))
                self.assertEqual(ctx.exception.code, ImportErrorCode.VALIDATION_FAILED)

    def test_path_traversal_and_protected_destination_rejected(self) -> None:
        with self.assertRaises(ModelImportError) as ctx:
            ModelImporter(self.root / "ORIGINAL_MODELS" / "models", self.registry)
        self.assertEqual(ctx.exception.code, ImportErrorCode.PROTECTED_DESTINATION)

        src = _write_synthetic_onnx(
            self.src_dir / "ok.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        for bad in ("..", "../escape.onnx", "..\\escape.onnx", "C:\\abs.onnx"):
            with self.subTest(target_filename=bad):
                with self.assertRaises(ModelImportError) as ctx:
                    self.importer.import_model(
                        ImportRequest(src, "trav", "Trav", target_filename=bad)
                    )
                self.assertEqual(ctx.exception.code, ImportErrorCode.INVALID_FILENAME)

    def test_copy_failure_and_hash_mismatch_cleanup_temp_files(self) -> None:
        src = _write_synthetic_onnx(
            self.src_dir / "fail.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        with patch.object(
            ModelImporter,
            "_copy_to_temp",
            side_effect=OSError("disk full"),
        ):
            with self.assertRaises(ModelImportError) as ctx:
                self.importer.import_model(ImportRequest(src, "f1", "Fail Copy"))
            self.assertEqual(ctx.exception.code, ImportErrorCode.COPY_FAILED)
        self.assertEqual(list(self.managed_dir.glob("*.tmp")), [])

        fake_tmp = self.managed_dir / "mismatch.tmp"
        self.managed_dir.mkdir(exist_ok=True)
        fake_tmp.write_bytes(b"bad")
        with patch.object(ModelImporter, "_copy_to_temp", return_value=(fake_tmp, "0" * 64)):
            with self.assertRaises(ModelImportError) as ctx:
                self.importer.import_model(ImportRequest(src, "f2", "Mismatch"))
            self.assertEqual(ctx.exception.code, ImportErrorCode.HASH_MISMATCH)
        self.assertFalse(fake_tmp.exists())

    def test_registry_failure_rolls_back_copied_file(self) -> None:
        src = _write_synthetic_onnx(
            self.src_dir / "regfail.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        with patch.object(self.registry, "save", side_effect=OSError("readonly")):
            with self.assertRaises(ModelImportError) as ctx:
                self.importer.import_model(ImportRequest(src, "rf1", "Reg Fail"))
            self.assertEqual(ctx.exception.code, ImportErrorCode.REGISTRY_FAILED)
        self.assertFalse((self.managed_dir / "regfail.onnx").exists())
        self.assertIsNone(self.registry.get("rf1"))

    def test_compatibility_and_license_enforcement(self) -> None:
        validator = ModelValidator()
        analyzer = ModelCompatibilityAnalyzer()

        # Unknown valid ONNX architecture
        unk = _write_synthetic_onnx(
            self.src_dir / "unk.onnx", [("x", [1, 10])], [("y", [1, 10])]
        )
        c_unk = analyzer.analyze(validator.validate(unk))
        self.assertEqual(c_unk.task, ModelTask.UNKNOWN)
        self.assertFalse(c_unk.adapter_available)

        # GFPGAN-like 512 -> 1024
        gfp = _write_synthetic_onnx(
            self.src_dir / "gfp.onnx", [("input", [1, 3, 512, 512])], [("output", [1, 3, 1024, 1024])]
        )
        c_gfp = analyzer.analyze(validator.validate(gfp))
        self.assertEqual(c_gfp.task, ModelTask.FACE_ENHANCE)
        self.assertTrue(c_gfp.adapter_available)
        self.assertEqual(c_gfp.adapter_id, "onnx-face-restore-v1")

        # GPEN-like 256 -> 256
        g256 = _write_synthetic_onnx(
            self.src_dir / "g256.onnx", [("input", [1, 3, 256, 256])], [("output", [1, 3, 256, 256])]
        )
        c_256 = analyzer.analyze(validator.validate(g256))
        self.assertEqual(c_256.task, ModelTask.FACE_RESTORE)
        self.assertTrue(c_256.adapter_available)
        self.assertEqual(c_256.adapter_id, "onnx-face-restore-v1")

        # Commercial eligibility strictly requires APPROVED + commercial_use_allowed + evidence
        self.assertFalse(is_commercial_eligible(ModelLicenseMetadata(status=LicenseStatus.UNKNOWN)))
        self.assertFalse(is_commercial_eligible(ModelLicenseMetadata(status=LicenseStatus.NON_COMMERCIAL)))
        self.assertFalse(is_commercial_eligible(ModelLicenseMetadata(status=LicenseStatus.PENDING_REVIEW)))
        self.assertFalse(is_commercial_eligible(ModelLicenseMetadata(status=LicenseStatus.RESTRICTED)))
        self.assertTrue(
            is_commercial_eligible(
                ModelLicenseMetadata(
                    status=LicenseStatus.APPROVED,
                    evidence_reference="https://example.invalid/signed-license",
                    commercial_use_allowed=True,
                )
            )
        )

    def test_duplicate_model_error_does_not_evict_existing_entry(self) -> None:
        from souh4il_vision_studio.models import DuplicateModelError

        src1 = _write_synthetic_onnx(
            self.src_dir / "first.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        res1 = self.importer.import_model(ImportRequest(src1, "keep-me", "Original"))
        src2 = _write_synthetic_onnx(
            self.src_dir / "second.onnx",
            [("input", [1, 3, 256, 256])],
            [("output", [1, 3, 256, 256])],
        )
        # Simulate race where registry.get() misses prior entry, then register() raises DuplicateModelError
        with (
            patch.object(self.registry, "get", return_value=None),
            patch.object(
                self.registry,
                "register",
                side_effect=DuplicateModelError("concurrent conflict"),
            ),
        ):
            with self.assertRaises(ModelImportError) as ctx:
                self.importer.import_model(ImportRequest(src2, "keep-me", "Conflicting"))
            self.assertEqual(ctx.exception.code, ImportErrorCode.REGISTRY_FAILED)
        # Pre-existing valid entry MUST remain intact!
        self.assertEqual(self.registry.list_models()[0].model_id, res1.manifest.model_id)
        self.assertTrue(res1.destination_path.is_file())
        self.assertFalse((self.managed_dir / "second.onnx").exists())

    def test_atomic_link_collision_never_overwrites_destination(self) -> None:
        src = _write_synthetic_onnx(
            self.src_dir / "race.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        self.managed_dir.mkdir(exist_ok=True)
        dest = self.managed_dir / "race.onnx"
        real_copy = ModelImporter._copy_to_temp

        def racing_copy(source: Path, dest_dir: Path) -> tuple[Path, str]:
            out = real_copy(source, dest_dir)
            dest.write_bytes(b"created-by-concurrent-writer")
            return out

        with patch.object(ModelImporter, "_copy_to_temp", side_effect=racing_copy):
            with self.assertRaises(ModelImportError) as ctx:
                self.importer.import_model(ImportRequest(src, "race-1", "Race"))
            self.assertEqual(ctx.exception.code, ImportErrorCode.EXISTING_FILE_COLLISION)
        # Concurrent destination MUST remain untouched and no .tmp files left behind!
        self.assertEqual(dest.read_bytes(), b"created-by-concurrent-writer")
        self.assertEqual(list(self.managed_dir.glob("*.tmp")), [])

    def test_allowed_root_escape_and_symlink_resolution_rejected(self) -> None:
        allowed = self.root / "allowed"
        outside = self.root / "outside"
        allowed.mkdir()
        outside.mkdir()
        with self.assertRaises(ModelImportError) as ctx:
            ModelImporter(outside, self.registry, allowed_root=allowed)
        self.assertEqual(ctx.exception.code, ImportErrorCode.PROTECTED_DESTINATION)

        # Simulate resolve() pointing into ORIGINAL_MODELS even with benign raw path
        fake_dir = self.root / "benign_link"
        fake_dir.mkdir()
        with patch.object(
            Path, "resolve", return_value=self.root / "ORIGINAL_MODELS" / "models"
        ):
            with self.assertRaises(ModelImportError) as ctx:
                ModelImporter(fake_dir, self.registry)
            self.assertEqual(ctx.exception.code, ImportErrorCode.PROTECTED_DESTINATION)

    def test_validator_rejects_symlinks(self) -> None:
        target = _write_synthetic_onnx(
            self.src_dir / "real.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        validator = ModelValidator()
        with patch.object(Path, "is_symlink", return_value=True):
            report = validator.validate(target)
        self.assertFalse(report.format_valid)
        self.assertFalse(report.metadata_valid)
        self.assertTrue(any("symlink" in e.lower() for e in report.errors))

    def test_target_is_invisible_during_copy_and_lock_cleaned_up(self) -> None:
        src = _write_synthetic_onnx(
            self.src_dir / "atomic_pub.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        dest = self.managed_dir / "atomic_pub.onnx"
        lock = self.managed_dir / ".atomic_pub.onnx.lock"
        observed_during_copy: list[bool] = []
        real_copy = ModelImporter._copy_to_temp

        def spy_copy(source: Path, dest_dir: Path) -> tuple[Path, str]:
            observed_during_copy.append(dest.exists())
            observed_during_copy.append(lock.exists())
            return real_copy(source, dest_dir)

        with patch.object(ModelImporter, "_copy_to_temp", side_effect=spy_copy):
            res = self.importer.import_model(ImportRequest(src, "ap-1", "Atomic Pub"))
        # During copy: target MUST NOT exist yet (no partial read), lock MUST exist!
        self.assertEqual(observed_during_copy, [False, True])
        self.assertTrue(res.destination_path.is_file())
        self.assertFalse(lock.exists())
        self.assertEqual(list(self.managed_dir.glob("*.tmp")), [])

    def test_stale_lockfile_reclaimed_and_fresh_lock_blocks(self) -> None:
        import os
        import time

        src = _write_synthetic_onnx(
            self.src_dir / "locktest.onnx",
            [("input", [1, 3, 512, 512])],
            [("output", [1, 3, 512, 512])],
        )
        self.managed_dir.mkdir(exist_ok=True)
        lock = self.managed_dir / ".locktest.onnx.lock"

        # Fresh lock MUST block import
        lock.write_text("pid=999999\n", encoding="ascii")
        with self.assertRaises(ModelImportError) as ctx:
            self.importer.import_model(ImportRequest(src, "lt-1", "Fresh Lock"))
        self.assertEqual(ctx.exception.code, ImportErrorCode.EXISTING_FILE_COLLISION)
        self.assertTrue(lock.exists())

        # Stale lock (older than threshold) MUST be reclaimed safely
        old_ts = time.time() - 7200
        os.utime(lock, (old_ts, old_ts))
        res = self.importer.import_model(ImportRequest(src, "lt-2", "Stale Lock"))
        self.assertTrue(res.destination_path.is_file())
        self.assertFalse(lock.exists())


if __name__ == "__main__":
    unittest.main()
