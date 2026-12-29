"""Wave 3 unit tests: bar-level meter autocorrelation, Breeze-26 preset, MADLAD-400 translator."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from breeze_elf.asr_models import builtin_asr_models
from breeze_elf.audio import _meter_from_accents
from breeze_elf.config import get_settings
from breeze_elf.translate import MadladTranslator, build_translator, to_madlad_tag


class TestWave3(unittest.TestCase):
    def test_meter_bar_autocorrelation_distinguishes_4_4_with_backbeat(self) -> None:
        # Pop/rock 4/4 with strong beat 1 and secondary accent on beat 3.
        accents = np.tile(np.array([1.0, 0.15, 0.72, 0.15]), 6)
        meter = _meter_from_accents(accents)
        self.assertEqual(meter.beats_per_measure, 4)
        self.assertEqual(meter.downbeat_offset, 0)
        self.assertGreater(meter.confidence, 0.3)

    def test_meter_bar_autocorrelation_detects_3_4_waltz(self) -> None:
        accents = np.tile(np.array([1.0, 0.15, 0.15]), 6)
        meter = _meter_from_accents(accents)
        self.assertEqual(meter.beats_per_measure, 3)
        self.assertEqual(meter.downbeat_offset, 0)

    def test_breeze_26_preset_gated_on_disk(self) -> None:
        base = replace(
            get_settings(),
            asr_breeze_26_model="models/__no_such_breeze_26__",
            asr_breeze_nan_model="models/__no_such_nan__",
        )
        self.assertNotIn("breeze-26", [o.id for o in builtin_asr_models(base)])
        with tempfile.TemporaryDirectory() as d:
            with_dir = replace(base, asr_breeze_26_model=d)
            opts = builtin_asr_models(with_dir)
            self.assertEqual([o.id for o in opts], ["breeze", "breeze-26", "medium", "large-v3"])

    def test_madlad_tag_and_builder_contract(self) -> None:
        self.assertEqual(to_madlad_tag("zh"), "<2zh>")
        self.assertEqual(to_madlad_tag("zh-TW"), "<2zh>")
        self.assertEqual(to_madlad_tag("en"), "<2en>")
        self.assertEqual(to_madlad_tag("ja"), "<2ja>")
        self.assertEqual(to_madlad_tag("<2ko>"), "<2ko>")
        self.assertIsNone(to_madlad_tag("auto"))
        self.assertIsNone(to_madlad_tag(""))

        with tempfile.TemporaryDirectory() as d:
            settings = replace(
                get_settings(),
                translate_provider="madlad",
                translate_madlad_model=str(Path(d) / "missing-madlad"),
            )
            tr = build_translator(settings)
            self.assertIsInstance(tr, MadladTranslator)
            self.assertEqual(tr.name, "madlad")
            # Missing model dir degrades gracefully to empty translation, never raises.
            self.assertEqual(tr.translate("hello", "en", "zh"), "")


if __name__ == "__main__":
    unittest.main()
