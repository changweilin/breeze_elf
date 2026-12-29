"""Any-language → Traditional-Chinese translation of the transcript.

Supports optional offline CTranslate2 translators (no torch):
- ``BREEZE_TRANSLATE=nllb``: NLLB-200 (CC-BY-NC-4.0, opt-in)
- ``BREEZE_TRANSLATE=madlad``: MADLAD-400 3B MT (Apache-2.0, opt-in)

Both lazy-load from a local directory and degrade to :class:`NullTranslator`
when the optional ``sentencepiece`` dependency or weights are absent.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from pathlib import Path

from .config import Settings, get_settings

LOGGER = logging.getLogger("breeze_elf.translate")

_EOS_TOKEN = "</s>"
_SPM_GLOBS = ("*sentencepiece*.model", "*flores*.model", "*.model", "*.spm")

_FLORES = {
    "zh": "zho_Hant",
    "zh-tw": "zho_Hant",
    "zh-hant": "zho_Hant",
    "zh-cn": "zho_Hans",
    "zh-hans": "zho_Hans",
    "yue": "yue_Hant",
    "en": "eng_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "th": "tha_Thai",
    "vi": "vie_Latn",
    "id": "ind_Latn",
    "ms": "zsm_Latn",
    "tl": "tgl_Latn",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "pt": "por_Latn",
    "it": "ita_Latn",
    "nl": "nld_Latn",
    "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl",
    "pl": "pol_Latn",
    "tr": "tur_Latn",
    "ar": "arb_Arab",
    "hi": "hin_Deva",
    "fa": "pes_Arab",
}


def to_flores(code: str | None) -> str | None:
    """A flores-200 code for ``code`` (an ISO-639-1 / picker code, or an already
    flores code), or ``None`` when it is empty / ``auto`` / unrecognised."""
    if not code:
        return None
    key = code.strip().lower().replace("_", "-")
    if not key or key == "auto":
        return None
    if key in _FLORES:
        return _FLORES[key]
    if "_" in code and len(code) >= 7:
        return code.strip()
    return None


def to_madlad_tag(code: str | None) -> str | None:
    """MADLAD-400 target-language tag (e.g. ``<2zh>``, ``<2en>``) or ``None``."""
    if not code:
        return None
    key = code.strip().lower().replace("_", "-")
    if not key or key == "auto":
        return None
    if key.startswith("<2") and key.endswith(">"):
        return key
    short = key.split("-")[0]
    if short == "zh":
        return "<2zh>"
    return f"<2{short}>"


class NullTranslator:
    """No-op translator — the default when ``BREEZE_TRANSLATE=off`` or the extra /
    model is absent. ``translate`` always returns ``""`` so callers add no line."""

    name = "off"
    device = "none"
    compute_type = "none"

    @property
    def available(self) -> bool:
        return False

    @property
    def ready(self) -> bool:
        return True

    def load(self) -> None:
        return None

    def translate(self, text: str, source_lang: str | None, target_lang: str | None) -> str:
        return ""


class NllbTranslator:
    """NLLB-200 translation over ``ctranslate2`` + ``sentencepiece``.

    Lazy-loaded and thread-safe: a single ``_lock`` serialises both load and
    inference so one CT2 model is safe to share across concurrent streams.
    """

    name = "nllb"

    def __init__(
        self,
        model_dir: Path,
        *,
        spm_path: Path | None = None,
        device: str = "auto",
        compute_type: str = "auto",
        beam_size: int = 1,
    ) -> None:
        self._model_dir = Path(model_dir)
        self._spm_path = Path(spm_path) if spm_path else None
        self._device_preference = device
        self._compute_preference = compute_type
        self.beam_size = max(1, int(beam_size))
        self.device = "unloaded"
        self.compute_type = "unloaded"
        self._translator = None
        self._sp = None
        self._lock = threading.Lock()
        self._failed = False

    @property
    def available(self) -> bool:
        """True when the deps import *and* a local model + sentencepiece file are
        present — decided without loading any weights, so ``/health`` is cheap."""
        if importlib.util.find_spec("ctranslate2") is None:
            return False
        if importlib.util.find_spec("sentencepiece") is None:
            return False
        return self._model_dir.is_dir() and self._resolve_spm() is not None

    @property
    def ready(self) -> bool:
        return self._translator is not None

    def _resolve_spm(self) -> Path | None:
        if self._spm_path is not None:
            return self._spm_path if self._spm_path.is_file() else None
        if not self._model_dir.is_dir():
            return None
        for pattern in _SPM_GLOBS:
            matches = sorted(self._model_dir.glob(pattern))
            if matches:
                return matches[0]
        return None

    def _resolve_ct2_device(self) -> tuple[str, str]:
        pref = (self._device_preference or "auto").strip().lower()
        if pref == "cpu":
            device = "cpu"
        elif pref == "cuda":
            device = "cuda"
        else:
            device = "cuda" if _cuda_available() else "cpu"
        compute = (self._compute_preference or "auto").strip().lower()
        if compute in {"", "auto"}:
            compute = "default"
        return device, compute

    def load(self) -> None:
        if self._translator is not None or self._failed:
            return
        with self._lock:
            if self._translator is not None or self._failed:
                return
            spm_path = self._resolve_spm()
            if spm_path is None:
                self._failed = True
                LOGGER.warning("Translator sentencepiece model not found under %s", self._model_dir)
                return
            try:
                import ctranslate2
                import sentencepiece as spm

                device, compute = self._resolve_ct2_device()
                self._translator = ctranslate2.Translator(
                    str(self._model_dir), device=device, compute_type=compute
                )
                processor = spm.SentencePieceProcessor()
                processor.Load(str(spm_path))
                self._sp = processor
                self.device = device
                self.compute_type = compute
            except Exception as exc:  # pragma: no cover - depends on optional extra
                self._failed = True
                LOGGER.warning("Translator load failed; translation disabled: %s", exc)

    def translate(self, text: str, source_lang: str | None, target_lang: str | None) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        src = to_flores(source_lang)
        tgt = to_flores(target_lang)
        if not src or not tgt or src == tgt:
            return ""
        self.load()
        if self._translator is None or self._sp is None:
            return ""
        try:
            with self._lock:
                return self._run(text, src, tgt)
        except Exception as exc:  # pragma: no cover - inference guard
            LOGGER.warning("NLLB translate failed; skipping line: %s", exc)
            return ""

    def _run(self, text: str, src_lang: str, tgt_lang: str) -> str:
        pieces = list(self._sp.encode(text, out_type=str))
        source = [src_lang, *pieces, _EOS_TOKEN]
        results = self._translator.translate_batch(
            [source],
            target_prefix=[[tgt_lang]],
            beam_size=self.beam_size,
            max_decoding_length=max(64, len(source) * 3),
        )
        hypotheses = results[0].hypotheses[0] if results and results[0].hypotheses else []
        tokens = [tok for tok in hypotheses if tok not in (tgt_lang, _EOS_TOKEN)]
        return self._sp.decode(tokens).strip()


class MadladTranslator(NllbTranslator):
    """Apache-2.0 MADLAD-400 3B MT translator on CTranslate2 + SentencePiece (no torch)."""

    name = "madlad"

    def translate(self, text: str, source_lang: str | None, target_lang: str | None) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        tgt_tag = to_madlad_tag(target_lang)
        src_tag = to_madlad_tag(source_lang)
        if not tgt_tag or (src_tag and src_tag == tgt_tag):
            return ""
        self.load()
        if self._translator is None or self._sp is None:
            return ""
        try:
            with self._lock:
                pieces = list(self._sp.encode(f"{tgt_tag} {text}", out_type=str))
                source = [*pieces, _EOS_TOKEN]
                results = self._translator.translate_batch(
                    [source],
                    beam_size=self.beam_size,
                    max_decoding_length=max(64, len(source) * 3),
                )
                hypotheses = results[0].hypotheses[0] if results and results[0].hypotheses else []
                tokens = [tok for tok in hypotheses if tok != _EOS_TOKEN]
                return self._sp.decode(tokens).strip()
        except Exception as exc:  # pragma: no cover - inference guard
            LOGGER.warning("MADLAD translate failed; skipping line: %s", exc)
            return ""


def _cuda_available() -> bool:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:  # pragma: no cover - ctranslate2 optional in dev
        return False


def build_translator(settings: Settings | None = None, *, base_dir: Path | None = None):
    """The post-recognition translator. :class:`NullTranslator` unless
    ``BREEZE_TRANSLATE=nllb`` or ``madlad`` (so the base install never touches sentencepiece)."""
    settings = settings or get_settings()
    if settings.translate_provider not in {"nllb", "madlad"}:
        return NullTranslator()
    raw_model = (
        settings.translate_madlad_model
        if settings.translate_provider == "madlad"
        else settings.translate_model
    )
    model_dir = Path(raw_model).expanduser()
    if not model_dir.is_absolute() and base_dir is not None:
        model_dir = Path(base_dir) / model_dir
    spm_path = Path(settings.translate_spm).expanduser() if settings.translate_spm else None
    if spm_path is not None and not spm_path.is_absolute() and base_dir is not None:
        spm_path = Path(base_dir) / spm_path
    cls = MadladTranslator if settings.translate_provider == "madlad" else NllbTranslator
    return cls(
        model_dir,
        spm_path=spm_path,
        device=settings.translate_device,
        compute_type=settings.translate_compute_type,
        beam_size=settings.translate_beam,
    )
