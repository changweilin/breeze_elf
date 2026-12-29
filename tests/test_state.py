"""Unit tests for thread-safe job state trackers and DSP/stream helpers."""

from __future__ import annotations

import unittest

import numpy as np

from breeze_elf.audio import _highpass_filter, _highpass_filter_scalar
from breeze_elf.state import AnalyzeState, ASRSwitchState, VoiceLoadState


class TestStateAndHelpers(unittest.TestCase):
    def test_voice_load_state_lifecycle(self) -> None:
        state = VoiceLoadState()
        self.assertEqual(
            state.snapshot(), {"status": "idle", "progress": 0.0, "stage": "", "error": None}
        )
        self.assertTrue(state.begin())
        self.assertFalse(state.begin())  # already loading
        state.report(0.4567, "載入權重")
        self.assertEqual(state.snapshot()["progress"], 0.457)
        state.finish()
        self.assertEqual(
            state.snapshot(), {"status": "ready", "progress": 1.0, "stage": "完成", "error": None}
        )
        self.assertFalse(state.begin())  # one-shot once ready

    def test_voice_load_state_retry_after_error(self) -> None:
        state = VoiceLoadState()
        self.assertTrue(state.begin())
        state.fail("下載失敗")
        self.assertEqual(state.snapshot()["status"], "error")
        self.assertEqual(state.snapshot()["error"], "下載失敗")
        self.assertTrue(state.begin())
        self.assertIsNone(state.snapshot()["error"])

    def test_analyze_state_rerunnable_and_result_gating(self) -> None:
        state = AnalyzeState()
        self.assertTrue(state.begin())
        self.assertFalse(state.begin())
        state.report(1.5, "校正音高")
        self.assertEqual(state.snapshot()["progress"], 1.0)
        state.finish({"blocks": [{"text": "測試"}]})
        self.assertNotIn("result", state.snapshot(include_result=False))
        self.assertEqual(
            state.snapshot(include_result=True)["result"],
            {"blocks": [{"text": "測試"}]},
        )
        self.assertTrue(state.begin())  # re-runnable after done
        self.assertIsNone(state.result)

    def test_asr_switch_state_lifecycle(self) -> None:
        state = ASRSwitchState()
        self.assertFalse(state.is_loading)
        self.assertTrue(state.begin("breeze-26"))
        self.assertTrue(state.is_loading)
        self.assertFalse(state.begin("other"))
        state.report(0.5, "初始化模型")
        snap = state.snapshot()
        self.assertEqual(snap["targetId"], "breeze-26")
        self.assertEqual(snap["progress"], 0.5)
        state.finish()
        self.assertFalse(state.is_loading)
        self.assertTrue(state.begin("whisper-turbo"))
        self.assertEqual(state.snapshot()["targetId"], "whisper-turbo")

    def test_highpass_filter_vectorized_matches_scalar(self) -> None:
        rng = np.random.default_rng(42)
        samples = rng.standard_normal(2048).astype(np.float32) * 0.25
        vec = _highpass_filter(samples, 16000, cutoff_hz=80.0)
        ref = _highpass_filter_scalar(samples, 16000, cutoff_hz=80.0)
        self.assertEqual(vec.dtype, np.float32)
        self.assertEqual(vec.shape, samples.shape)
        self.assertTrue(np.allclose(vec, ref, atol=1e-4, rtol=1e-4))

    def test_stream_state_has_bounded_pitch_notes_field(self) -> None:
        from breeze_elf.main import StreamState

        stream = StreamState()
        self.assertEqual(stream.pitch_notes, [])


if __name__ == "__main__":
    unittest.main()
