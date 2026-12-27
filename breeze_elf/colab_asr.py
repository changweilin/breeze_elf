"""Opt-in Google Colab GPU remote ASR engine for Breeze Elf.

Follows the `enhance.py` pattern (Protocol + Null implementation + `build_*` factory):
- Strictly opt-in (`BREEZE_ASR_PROVIDER=colab` + `BREEZE_COLAB_URL` + `BREEZE_COLAB_TOKEN`).
- Default remains local offline-first (`faster-whisper`); when unset, `NullColabASR`
  makes zero outbound network calls.
- Pure Python stdlib + `numpy` (100% torch-free for the local inference venv).
- Preserves per-word timestamps (`WordTiming`) verbatim so jianpu, lyric alignment,
  and intonation scoring keep working identically.
"""

from __future__ import annotations

import io
import json
import logging
import secrets
import urllib.error
import urllib.request
import wave
from collections.abc import Sequence

import numpy as np

from .asr import ASRResult, FileSegment, FileTranscription, WordTiming
from .config import Settings

LOGGER = logging.getLogger(__name__)


class ColabASRError(RuntimeError):
    """Raised when the remote Colab GPU ASR endpoint cannot be reached or fails."""


def _pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _encode_multipart(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
) -> tuple[bytes, str]:
    boundary = f"----BreezeElfColab{secrets.token_hex(12)}"
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _parse_words(raw_words: object) -> tuple[WordTiming, ...]:
    if not isinstance(raw_words, list):
        return ()
    out: list[WordTiming] = []
    for item in raw_words:
        if not isinstance(item, dict):
            continue
        word = str(item.get("word", ""))
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        out.append(WordTiming(word=word, start=start, end=end))
    return tuple(out)


class NullColabASR:
    """Offline no-op sentinel returned when Colab GPU ASR is not configured."""

    backend = "colab-disabled"
    device = "none"
    model_name = "none"
    compute_type = "none"

    def load(self) -> None:
        return None

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        language: str,
        *,
        languages: Sequence[str] | None = None,
        prompt_terms: Sequence[str] | None = None,
        context: str | None = None,
    ) -> ASRResult:
        del samples, sample_rate, language, languages, prompt_terms, context
        raise ColabASRError(
            "Colab GPU ASR is not configured. Set BREEZE_ASR_PROVIDER=colab, "
            "BREEZE_COLAB_URL, and BREEZE_COLAB_TOKEN."
        )

    def transcribe_file(
        self,
        samples: np.ndarray,
        sample_rate: int,
        language: str,
        *,
        languages: Sequence[str] | None = None,
        prompt_terms: Sequence[str] | None = None,
        context: str | None = None,
        batch_size: int = 16,
        beam_size: int = 5,
    ) -> FileTranscription:
        del samples, sample_rate, language, languages, prompt_terms, context, batch_size, beam_size
        raise ColabASRError(
            "Colab GPU ASR is not configured. Set BREEZE_ASR_PROVIDER=colab, "
            "BREEZE_COLAB_URL, and BREEZE_COLAB_TOKEN."
        )


class ColabASRClient:
    """Remote HTTPS client matching Breeze Elf's ASREngine protocol."""

    backend = "colab-gpu"

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        model_name: str = "breeze-asr-26-ct2-fp16",
        timeout_seconds: float = 120.0,
        opener: urllib.request.OpenerDirector | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned.startswith("https://"):
            raise ValueError("BREEZE_COLAB_URL must start with https://")
        if not token.strip():
            raise ValueError("BREEZE_COLAB_TOKEN must be non-empty")
        self._base_url = cleaned
        self._token = token.strip()
        self.model_name = model_name
        self.device = "colab-gpu"
        self.compute_type = "float16"
        self._timeout = float(timeout_seconds)
        self._opener = opener or urllib.request.build_opener()
        self._privacy_logged = False

    def __repr__(self) -> str:
        return f"ColabASRClient(base_url={self._base_url!r}, model_name={self.model_name!r})"

    def load(self) -> None:
        req = urllib.request.Request(
            f"{self._base_url}/health",
            headers={"Authorization": f"Bearer {self._token}"},
            method="GET",
        )
        try:
            with self._opener.open(req, timeout=min(self._timeout, 15.0)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise ColabASRError(f"Colab GPU health check failed: {type(exc).__name__}") from exc
        if isinstance(data, dict):
            self.device = str(data.get("gpu", self.device))
            self.compute_type = str(data.get("compute_type", self.compute_type))
            if data.get("model"):
                self.model_name = str(data["model"])

    def _call_transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        language: str,
        *,
        prompt_terms: Sequence[str] | None = None,
        context: str | None = None,
        beam_size: int = 1,
        batched_mode: bool = False,
        batch_size: int = 16,
    ) -> dict:
        if not self._privacy_logged:
            LOGGER.info(
                "Breeze Elf Colab GPU mode active: audio will be sent over HTTPS to %s",
                self._base_url,
            )
            self._privacy_logged = True

        prompt_parts: list[str] = []
        if prompt_terms:
            prompt_parts.append("、".join(str(t) for t in prompt_terms if str(t).strip()))
        if context:
            prompt_parts.append(context.strip())
        initial_prompt = " ".join(p for p in prompt_parts if p)

        wav_bytes = _pcm_to_wav_bytes(samples, sample_rate)
        body, content_type = _encode_multipart(
            fields={
                "language": language or "zh",
                "initial_prompt": initial_prompt,
                "beam_size": str(beam_size),
                "batched_mode": "true" if batched_mode else "false",
                "batch_size": str(batch_size),
            },
            file_field="audio",
            filename="utterance.wav",
            file_bytes=wav_bytes,
        )
        req = urllib.request.Request(
            f"{self._base_url}/v1/transcribe",
            data=body,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": content_type,
            },
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ColabASRError(f"Colab GPU ASR HTTP error ({exc.code})") from exc
        except Exception as exc:
            raise ColabASRError(f"Colab GPU ASR request failed: {type(exc).__name__}") from exc
        if not isinstance(data, dict):
            raise ColabASRError("Colab GPU ASR returned non-object JSON")
        return data

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        language: str,
        *,
        languages: Sequence[str] | None = None,
        prompt_terms: Sequence[str] | None = None,
        context: str | None = None,
    ) -> ASRResult:
        del languages
        data = self._call_transcribe(
            samples,
            sample_rate,
            language,
            prompt_terms=prompt_terms,
            context=context,
            beam_size=1,
            batched_mode=False,
        )
        raw_segments = data.get("segments") or []
        texts: list[str] = []
        words: list[WordTiming] = []
        no_speech_probs: list[float] = []
        for seg in raw_segments:
            if not isinstance(seg, dict):
                continue
            t = str(seg.get("text", "")).strip()
            if t:
                texts.append(t)
            words.extend(_parse_words(seg.get("words")))
            if "no_speech_prob" in seg and seg["no_speech_prob"] is not None:
                try:
                    no_speech_probs.append(float(seg["no_speech_prob"]))
                except (TypeError, ValueError):
                    pass
        return ASRResult(
            text=" ".join(texts).strip(),
            language=str(data.get("language", language or "zh")),
            duration_ms=int(data.get("duration_ms", 0)),
            backend=self.backend,
            device=str(data.get("device", self.device)),
            no_speech_prob=max(no_speech_probs) if no_speech_probs else None,
            words=tuple(words),
        )

    def transcribe_file(
        self,
        samples: np.ndarray,
        sample_rate: int,
        language: str,
        *,
        languages: Sequence[str] | None = None,
        prompt_terms: Sequence[str] | None = None,
        context: str | None = None,
        batch_size: int = 16,
        beam_size: int = 5,
    ) -> FileTranscription:
        del languages
        data = self._call_transcribe(
            samples,
            sample_rate,
            language,
            prompt_terms=prompt_terms,
            context=context,
            beam_size=beam_size,
            batched_mode=True,
            batch_size=batch_size,
        )
        segments: list[FileSegment] = []
        for seg in data.get("segments") or []:
            if not isinstance(seg, dict):
                continue
            segments.append(
                FileSegment(
                    text=str(seg.get("text", "")).strip(),
                    start=float(seg.get("start", 0.0)),
                    end=float(seg.get("end", 0.0)),
                    words=_parse_words(seg.get("words")),
                )
            )
        return FileTranscription(
            segments=tuple(segments),
            language=str(data.get("language", language or "zh")),
            duration_ms=int(data.get("duration_ms", 0)),
            backend=self.backend,
            device=str(data.get("device", self.device)),
        )


def build_colab_asr(settings: Settings) -> ColabASRClient | NullColabASR:
    if settings.asr_provider.strip().lower() != "colab":
        return NullColabASR()
    if not settings.colab_url.strip() or not settings.colab_token.strip():
        LOGGER.warning(
            "BREEZE_ASR_PROVIDER=colab requested but BREEZE_COLAB_URL or BREEZE_COLAB_TOKEN is empty; "
            "returning NullColabASR."
        )
        return NullColabASR()
    return ColabASRClient(
        base_url=settings.colab_url,
        token=settings.colab_token,
        model_name=settings.colab_model,
        timeout_seconds=settings.colab_timeout_seconds,
    )
