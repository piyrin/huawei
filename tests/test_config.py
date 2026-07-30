from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fall_detector.config import load_config, modality_profile


class ConfigTests(unittest.TestCase):
    def test_all_shipped_configs_are_valid(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        for path in sorted((project_root / "configs").glob("*.yaml")):
            with self.subTest(config=path.name):
                load_config(path)

    def test_modality_profiles_override_pose_preprocess_and_alarm(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                """
video:
  modality: nir
pose:
  confidence: 0.30
  profiles:
    nir:
      confidence: 0.18
infrared:
  profiles:
    nir:
      strategy: inverted_clahe
alarm:
  profiles:
    nir:
      low_reliability_confirm_frames: 3
""",
                encoding="utf-8",
            )
            config = load_config(path)

        self.assertEqual(
            modality_profile(config, "pose", "nir")["confidence"],
            0.18,
        )
        self.assertEqual(
            modality_profile(config, "infrared", "nir")["strategy"],
            "inverted_clahe",
        )
        self.assertEqual(
            modality_profile(
                config,
                "alarm",
                "nir",
            )["low_reliability_confirm_frames"],
            3,
        )


if __name__ == "__main__":
    unittest.main()
