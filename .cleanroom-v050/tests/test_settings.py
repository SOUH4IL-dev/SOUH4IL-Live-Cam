import json
from pathlib import Path
import tempfile
import unittest

from souh4il_vision_studio.domain import CaptureProfile
from souh4il_vision_studio.settings import SettingsStore, UserSettings


class SettingsStoreTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = SettingsStore(path)
            expected = UserSettings(CaptureProfile(1920, 1080, 768))
            store.save(expected)
            actual, warning = store.load()
            self.assertIsNone(warning)
            self.assertEqual(actual, expected)

    def test_invalid_json_restores_safe_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text("{not-json", encoding="utf-8")
            actual, warning = SettingsStore(path).load()
            self.assertEqual(actual, UserSettings())
            self.assertIsNotNone(warning)

    def test_unknown_schema_restores_safe_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"schema_version": 999}), encoding="utf-8")
            actual, warning = SettingsStore(path).load()
            self.assertEqual(actual, UserSettings())
            self.assertIn("Unsupported", warning or "")


if __name__ == "__main__":
    unittest.main()
