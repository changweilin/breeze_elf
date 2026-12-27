from __future__ import annotations

import io
import json
import unittest

import numpy as np

from breeze_elf.colab_asr import ColabASRClient, ColabASRError, NullColabASR, build_colab_asr
from breeze_elf.config import Settings


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args) -> None:
        return None


class _FakeOpener:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.last_request = None

    def open(self, req, timeout=None):  # noqa: ANN001
        self.last_request = req
        return _FakeResponse(self.payload)


class TestColabASR(unittest.TestCase):
    def test_factory_defaults_to_null(self) -> None:
        engine = build_colab_asr(Settings())
        self.assertIsInstance(engine, NullColabASR)
        with self.assertRaises(ColabASRError):
            engine.transcribe(np.zeros(1600, dtype=np.float32), 16000, "zh")

    def test_transcribe_preserves_word_timestamps_and_bearer_auth(self) -> None:
        opener = _FakeOpener(
            {
                "model": "breeze-asr-26-ct2-fp16",
                "device": "Tesla T4",
                "language": "zh",
                "duration_ms": 145,
                "segments": [
                    {
                        "text": "你好台灣",
                        "start": 0.1,
                        "end": 1.2,
                        "no_speech_prob": 0.02,
                        "words": [
                            {"word": "你好", "start": 0.1, "end": 0.55},
                            {"word": "台灣", "start": 0.55, "end": 1.2},
                        ],
                    }
                ],
            }
        )
        client = ColabASRClient(
            "https://breeze-demo.trycloudflare.com",
            "secret-token-abc",
            opener=opener,
        )
        self.assertNotIn("secret-token-abc", repr(client))
        result = client.transcribe(np.zeros(1600, dtype=np.float32), 16000, "zh")
        self.assertEqual(result.text, "你好台灣")
        self.assertEqual(result.device, "Tesla T4")
        self.assertEqual(len(result.words), 2)
        self.assertEqual(result.words[0].word, "你好")
        self.assertAlmostEqual(result.words[0].start, 0.1)
        self.assertAlmostEqual(result.words[1].end, 1.2)
        self.assertEqual(opener.last_request.get_header("Authorization"), "Bearer secret-token-abc")

    def test_transcribe_file_preserves_segments_and_words(self) -> None:
        opener = _FakeOpener(
            {
                "device": "NVIDIA L4",
                "language": "zh",
                "duration_ms": 320,
                "segments": [
                    {
                        "text": "測試批次",
                        "start": 0.0,
                        "end": 2.0,
                        "words": [{"word": "測試", "start": 0.0, "end": 1.0}],
                    }
                ],
            }
        )
        client = ColabASRClient(
            "https://breeze-demo.trycloudflare.com",
            "tok-999",
            opener=opener,
        )
        res = client.transcribe_file(np.zeros(1600, dtype=np.float32), 16000, "zh", batch_size=8)
        self.assertEqual(len(res.segments), 1)
        self.assertEqual(res.segments[0].text, "測試批次")
        self.assertEqual(len(res.segments[0].words), 1)


if __name__ == "__main__":
    unittest.main()
