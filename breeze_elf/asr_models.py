"""Switchable ASR model presets for the 模型與演算法 model switcher.

``model`` is what faster-whisper's ``WhisperModel`` receives: a size string
(``medium``), a HF repo id, or a local CTranslate2 directory (Breeze). The active
model is always derived from the running engine's ``model_name`` — there is no
separate source of truth to drift out of sync.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .config import Settings
from .model_registry import load_registry, registry_path, resolve_path


@dataclass(frozen=True)
class ASRModelOption:
    id: str
    label: str
    model: str
    kind: str  # "breeze" | "whisper" | "custom"

    def to_public(self) -> dict[str, str]:
        return {"id": self.id, "label": self.label, "model": self.model, "kind": self.kind}


def builtin_asr_models(settings: Settings) -> list[ASRModelOption]:
    """The curated switchable presets, in display order. Breeze is a local CT2
    directory (offline-first); the Whisper sizes are fetched/cached by
    faster-whisper on first use."""
    options = [
        ASRModelOption("breeze", "Breeze ASR", settings.asr_breeze_model, "breeze"),
    ]
    # A/B: the LoRA-adapted nan/台語 + 歌唱 variant, only when its CT2 dir is present —
    # a preset pointing at a missing dir silently falls back to a HF fetch (see memory
    # asr-model-switcher), so gate it on disk.
    breeze26_model = settings.asr_breeze_26_model
    if breeze26_model and os.path.isdir(breeze26_model):
        options.append(ASRModelOption("breeze-26", "Breeze ASR 26", breeze26_model, "breeze"))
    nan_model = settings.asr_breeze_nan_model
    if nan_model and os.path.isdir(nan_model):
        options.append(ASRModelOption("breeze-nan", "Breeze ASR 台語強化", nan_model, "breeze"))
    options += [
        ASRModelOption("medium", "Whisper medium", "medium", "whisper"),
        ASRModelOption("large-v3", "Whisper large-v3", "large-v3", "whisper"),
    ]
    return options


def deployed_asr_models(settings: Settings) -> list[ASRModelOption]:
    """Presets registered by ``tools/deploy_model.py`` (models/presets.json).

    Local ``breeze`` dirs are gated on existence for the same reason as the builtin
    A/B preset: faster-whisper turns a missing dir into a HuggingFace fetch. Read
    per call so a deploy appears in the switcher without restarting the server."""
    options: list[ASRModelOption] = []
    for entry in load_registry(registry_path(settings)):
        if entry.kind == "breeze" and not resolve_path(entry.model).is_dir():
            continue
        options.append(ASRModelOption(entry.id, entry.label, entry.model, entry.kind))
    return options


def list_asr_models(settings: Settings, active_model: str) -> list[ASRModelOption]:
    """Builtin presets, then deployed ones, plus — when the running model matches
    none of them — a trailing ``current`` entry so the UI always shows what is
    actually loaded (e.g. a ``BREEZE_ASR_MODEL=small`` override)."""
    options = builtin_asr_models(settings)
    known_ids = {opt.id for opt in options}
    known_models = {opt.model for opt in options}
    for opt in deployed_asr_models(settings):
        # A deployed entry never shadows a builtin: same id or same dir → skip, so a
        # stale registry row can't hide (or rename) the stock model.
        if opt.id in known_ids or opt.model in known_models:
            continue
        known_ids.add(opt.id)
        known_models.add(opt.model)
        options.append(opt)
    active = (active_model or "").strip()
    if active and not any(opt.model == active for opt in options):
        options.append(ASRModelOption("current", f"目前:{active}", active, "custom"))
    return options


def active_model_id(settings: Settings, active_model: str) -> str:
    for opt in list_asr_models(settings, active_model):
        if opt.model == active_model:
            return opt.id
    return "current"


def find_asr_model(
    settings: Settings, active_model: str, option_id: str
) -> ASRModelOption | None:
    for opt in list_asr_models(settings, active_model):
        if opt.id == option_id:
            return opt
    return None
