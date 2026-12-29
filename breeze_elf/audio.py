from __future__ import annotations

import base64
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

# 簡譜 (jianpu) maps each scale degree, measured in semitones above the tonic,
# to a number 1-7. Chromatic degrees borrow the lower number with a sharp.
_JIANPU_DEGREES = {
    0: "1",
    1: "#1",
    2: "2",
    3: "#2",
    4: "3",
    5: "4",
    6: "#4",
    7: "5",
    8: "#5",
    9: "6",
    10: "#6",
    11: "7",
}
_JIANPU_DOT_ABOVE = "̇"  # combining dot above (higher octave)
_JIANPU_DOT_BELOW = "̣"  # combining dot below (lower octave)
_JIANPU_GLIDE_UP = "↗"  # rising portamento between two degrees
_JIANPU_GLIDE_DOWN = "↘"  # falling portamento between two degrees


@dataclass(frozen=True)
class AudioWindow:
    index: int
    start_seconds: float
    end_seconds: float
    samples: np.ndarray
    rms: float
    is_speech: bool
    kind: str = "window"


@dataclass(frozen=True)
class PitchPoint:
    offset_seconds: float
    hz: float
    confidence: float


@dataclass(frozen=True)
class PitchSummary:
    median_hz: float | None
    min_hz: float | None
    max_hz: float | None
    voiced_ratio: float
    points: tuple[PitchPoint, ...]


@dataclass(frozen=True)
class SegmentAnalysis:
    """Pitch and loudness behaviour measured over a single short segment.

    ``start_hz`` / ``end_hz`` are the median pitch of the leading and trailing
    edges of the segment so a portamento (slide) can be told apart from a
    steady note. ``intensity_start`` / ``intensity_end`` are the RMS of the two
    halves so a crescendo or decay is visible.
    """

    median_hz: float | None
    min_hz: float | None
    max_hz: float | None
    start_hz: float | None
    end_hz: float | None
    intensity: float
    intensity_start: float
    intensity_end: float
    # Where the slide happens, as a fraction (0–1) of the segment, found from the
    # pitch's rate of change; ``None`` for a steady (non-glide) note.
    glide_position: float | None = None


@dataclass(frozen=True)
class AudioPreprocessConfig:
    highpass_hz: float = 0.0
    noise_reduction_db: float = 0.0
    normalize_target_rms: float = 0.0
    normalize_max_gain_db: float = 0.0
    normalize_max_cut_db: float = 0.0
    peak_headroom: float = 0.98


_AUDIO_PREPROCESS_PROFILES = {
    "off": AudioPreprocessConfig(),
    "natural": AudioPreprocessConfig(
        highpass_hz=65.0,
        noise_reduction_db=4.5,
        normalize_target_rms=0.08,
        normalize_max_gain_db=6.0,
        normalize_max_cut_db=3.0,
    ),
    "speech": AudioPreprocessConfig(
        highpass_hz=80.0,
        noise_reduction_db=7.0,
        normalize_target_rms=0.1,
        normalize_max_gain_db=10.0,
        normalize_max_cut_db=6.0,
    ),
}


def calculate_rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    values = samples.astype(np.float64, copy=False)
    return float(np.sqrt(np.mean(values * values)))


def pcm16le_to_float32(payload: bytes) -> np.ndarray:
    if len(payload) < 2:
        return np.empty(0, dtype=np.float32)
    if len(payload) % 2:
        payload = payload[:-1]
    pcm = np.frombuffer(payload, dtype="<i2")
    return (pcm.astype(np.float32) / 32768.0).clip(-1.0, 1.0)


def prepare_asr_audio(
    samples: np.ndarray,
    sample_rate: int,
    *,
    profile: str = "natural",
) -> np.ndarray:
    if samples.size == 0:
        return np.empty(0, dtype=np.float32)

    profile_name = profile.strip().lower()
    config = _AUDIO_PREPROCESS_PROFILES.get(profile_name, _AUDIO_PREPROCESS_PROFILES["natural"])
    output = samples.astype(np.float32, copy=False)
    if config == _AUDIO_PREPROCESS_PROFILES["off"]:
        return output

    output = output.copy()
    if config.highpass_hz > 0:
        output = _highpass_filter(output, sample_rate, config.highpass_hz)
    if config.noise_reduction_db > 0:
        output = _soft_noise_floor_reduction(output, sample_rate, config.noise_reduction_db)
    if config.normalize_target_rms > 0:
        output = _normalize_rms(
            output,
            target_rms=config.normalize_target_rms,
            max_gain_db=config.normalize_max_gain_db,
            max_cut_db=config.normalize_max_cut_db,
            peak_headroom=config.peak_headroom,
        )
    return output.astype(np.float32, copy=False)


def _highpass_filter(samples: np.ndarray, sample_rate: int, cutoff_hz: float) -> np.ndarray:
    if sample_rate <= 0 or cutoff_hz <= 0 or samples.size < 2:
        return samples
    n = samples.size
    if n < 256:
        return _highpass_filter_scalar(samples, sample_rate, cutoff_hz)
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sample_rate
    alpha = rc / (rc + dt)
    x = samples.astype(np.float64, copy=False)
    diff = np.empty(n, dtype=np.float64)
    diff[0] = 0.0
    diff[1:] = alpha * (x[1:] - x[:-1])
    if alpha <= 0.0:
        return diff.astype(samples.dtype, copy=False)
    ir_len = min(n, max(2, int(math.ceil(math.log(1e-6) / math.log(alpha))) + 1))
    kernel = alpha ** np.arange(ir_len, dtype=np.float64)
    fft_size = 1 << (n + ir_len - 2).bit_length()
    filtered = np.fft.irfft(
        np.fft.rfft(diff, fft_size) * np.fft.rfft(kernel, fft_size),
        fft_size,
    )[:n]
    return filtered.astype(samples.dtype, copy=False)


def _highpass_filter_scalar(samples: np.ndarray, sample_rate: int, cutoff_hz: float) -> np.ndarray:
    if sample_rate <= 0 or cutoff_hz <= 0 or samples.size < 2:
        return samples

    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sample_rate
    alpha = rc / (rc + dt)
    output = np.empty_like(samples)
    previous_input = float(samples[0])
    previous_output = 0.0
    output[0] = 0.0
    for index in range(1, samples.size):
        current_input = float(samples[index])
        current_output = alpha * (previous_output + current_input - previous_input)
        output[index] = current_output
        previous_input = current_input
        previous_output = current_output
    return output


def _soft_noise_floor_reduction(
    samples: np.ndarray,
    sample_rate: int,
    reduction_db: float,
) -> np.ndarray:
    if sample_rate <= 0 or reduction_db <= 0 or samples.size == 0:
        return samples

    frame_samples = max(1, round(sample_rate * 0.02))
    hop_samples = max(1, round(sample_rate * 0.01))
    if samples.size < frame_samples * 2:
        return samples

    starts = np.arange(0, samples.size - frame_samples + 1, hop_samples)
    if starts.size < 3:
        return samples

    frame_rms = np.array(
        [calculate_rms(samples[start : start + frame_samples]) for start in starts],
        dtype=np.float32,
    )
    active_rms = frame_rms[frame_rms > 1e-5]
    if active_rms.size < 3:
        return samples

    noise_floor = float(np.percentile(active_rms, 20))
    voice_floor = float(np.percentile(active_rms, 70))
    if noise_floor <= 1e-5 or voice_floor <= noise_floor * 1.4:
        return samples

    threshold = max(noise_floor * 2.6, noise_floor + 1e-5)
    floor_gain = 10 ** (-reduction_db / 20.0)
    ratios = np.clip((frame_rms - noise_floor) / (threshold - noise_floor), 0.0, 1.0)
    smooth = ratios * ratios * (3.0 - 2.0 * ratios)
    frame_gains = floor_gain + smooth * (1.0 - floor_gain)
    centers = starts + frame_samples / 2
    sample_indices = np.arange(samples.size, dtype=np.float32)
    gain_curve = np.interp(sample_indices, centers, frame_gains).astype(np.float32)
    return samples * gain_curve


def _normalize_rms(
    samples: np.ndarray,
    *,
    target_rms: float,
    max_gain_db: float,
    max_cut_db: float,
    peak_headroom: float,
) -> np.ndarray:
    rms = calculate_rms(samples)
    if rms <= 1e-6:
        return samples

    desired_gain = target_rms / rms
    max_gain = 10 ** (max_gain_db / 20.0)
    min_gain = 10 ** (-max_cut_db / 20.0)
    gain = float(np.clip(desired_gain, min_gain, max_gain))
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 0:
        gain = min(gain, peak_headroom / peak)

    if abs(gain - 1.0) < 0.01:
        return samples
    return np.clip(samples * gain, -peak_headroom, peak_headroom).astype(np.float32)


def summarize_pitch(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: int = 40,
    hop_ms: int = 20,
    min_hz: float = 70.0,
    max_hz: float = 500.0,
    rms_threshold: float = 0.01,
    confidence_threshold: float = 0.35,
    yin_threshold: float = 0.15,
    max_points: int = 80,
) -> PitchSummary:
    """Per-frame f0 track via the YIN algorithm (cumulative mean normalized
    difference).

    YIN picks the *first* period dip rather than the largest correlation peak,
    so it avoids the octave / sub-harmonic errors plain autocorrelation makes —
    the main cause of the 逐字稿 音準 drifting by an octave on some syllables.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if frame_ms <= 0:
        raise ValueError("frame_ms must be positive")
    if hop_ms <= 0:
        raise ValueError("hop_ms must be positive")
    if min_hz <= 0 or max_hz <= min_hz:
        raise ValueError("max_hz must be greater than min_hz")

    frame_samples = max(1, round(sample_rate * frame_ms / 1000))
    hop_samples = max(1, round(sample_rate * hop_ms / 1000))
    min_lag = max(1, round(sample_rate / max_hz))
    max_lag = max(min_lag + 1, round(sample_rate / min_hz))
    if samples.size < frame_samples or frame_samples <= max_lag:
        return PitchSummary(None, None, None, 0.0, ())

    points: list[PitchPoint] = []
    hz_values: list[float] = []
    frame_count = 0

    for start in range(0, samples.size - frame_samples + 1, hop_samples):
        frame_count += 1
        frame = samples[start : start + frame_samples].astype(np.float64, copy=True)
        frame -= np.mean(frame)
        rms = calculate_rms(frame)
        if rms < rms_threshold:
            continue

        hz, confidence = _yin_pitch(frame, sample_rate, min_lag, max_lag, yin_threshold)
        if hz <= 0 or confidence < confidence_threshold:
            continue
        if hz < min_hz or hz > max_hz:
            continue

        hz_values.append(hz)
        points.append(
            PitchPoint(
                offset_seconds=(start + frame_samples / 2) / sample_rate,
                hz=hz,
                confidence=confidence,
            )
        )

    if not hz_values:
        return PitchSummary(None, None, None, 0.0, ())

    values = np.array(hz_values, dtype=np.float64)
    voiced_ratio = len(hz_values) / frame_count if frame_count else 0.0
    return PitchSummary(
        median_hz=float(np.median(values)),
        min_hz=float(np.percentile(values, 10)),
        max_hz=float(np.percentile(values, 90)),
        voiced_ratio=float(voiced_ratio),
        points=tuple(_thin_pitch_points(points, max_points)),
    )


def compute_spectrogram(
    samples: np.ndarray,
    sample_rate: int,
    *,
    max_hz: float = 2000.0,
    time_bins: int = 160,
    freq_bins: int = 64,
    n_fft: int = 1024,
    min_hz: float = 70.0,
    f0_max_hz: float = 500.0,
    rms_threshold: float = 0.01,
    yin_threshold: float = 0.15,
    confidence_threshold: float = 0.4,
    clean_f0: bool = True,
) -> dict | None:
    """STFT magnitude spectrogram + an aligned per-frame f0 track for 基頻分析.

    Returns a compact, JSON-friendly payload: the magnitudes are pooled to
    ``time_bins × freq_bins``, converted to dB, normalized to 0–1 and quantized
    to ``uint8`` (base64). ``f0`` holds one fundamental per time bin (``None``
    where the frame is non-voiced) sharing the spectrogram's time axis, so the
    frontend can overlay the continuous 基頻 curve directly on the image.
    """
    if sample_rate <= 0 or samples.size == 0 or n_fft <= 0:
        return None
    window = np.hanning(n_fft).astype(np.float64)
    if samples.size >= n_fft:
        usable = samples.size - n_fft
        hop = max(1, usable // max(1, time_bins - 1)) if time_bins > 1 else usable + 1
        starts = list(range(0, usable + 1, hop))[:time_bins]
    else:
        starts = [0]
    if not starts:
        starts = [0]

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    keep = freqs <= max_hz
    nkeep = int(np.count_nonzero(keep))
    if nkeep < 2:
        return None

    min_lag = max(1, round(sample_rate / f0_max_hz))
    max_lag = max(min_lag + 1, round(sample_rate / min_hz))
    can_track_f0 = n_fft > max_lag

    mags = np.empty((len(starts), nkeep), dtype=np.float64)
    f0: list[float | None] = []
    intensity: list[float] = []
    times: list[float] = []
    for index, start in enumerate(starts):
        raw = samples[start : start + n_fft]
        segment = raw
        if segment.size < n_fft:
            segment = np.pad(segment, (0, n_fft - segment.size))
        segment = segment.astype(np.float64)
        mags[index] = np.abs(np.fft.rfft(segment * window))[keep]
        intensity.append(round(calculate_rms(raw), 5))
        times.append(round((start + n_fft / 2) / sample_rate, 3))

        hz: float | None = None
        centered = segment - segment.mean()
        if can_track_f0 and calculate_rms(centered) >= rms_threshold:
            candidate, confidence = _yin_pitch(
                centered, sample_rate, min_lag, max_lag, yin_threshold
            )
            in_range = min_hz <= candidate <= f0_max_hz
            if candidate > 0 and confidence >= confidence_threshold and in_range:
                hz = round(float(candidate), 1)
        f0.append(hz)

    if clean_f0:
        f0 = clean_f0_track(f0, times)
        f0 = _extend_attack_release(f0, intensity)

    if nkeep > freq_bins:
        edges = np.linspace(0, nkeep, freq_bins + 1).astype(int)
        pooled = np.empty((mags.shape[0], freq_bins), dtype=np.float64)
        for band in range(freq_bins):
            low = edges[band]
            high = max(low + 1, edges[band + 1])
            pooled[:, band] = mags[:, low:high].mean(axis=1)
        mags = pooled
        out_freq_bins = freq_bins
    else:
        out_freq_bins = nkeep

    db = 20.0 * np.log10(np.maximum(mags, 1e-6))
    db -= float(db.max())
    db = np.clip(db, -80.0, 0.0)
    quant = np.clip((db + 80.0) / 80.0 * 255.0, 0.0, 255.0).astype(np.uint8)

    return {
        "timeBins": int(quant.shape[0]),
        "freqBins": int(out_freq_bins),
        "maxHz": round(float(freqs[keep][-1]), 1),
        "f0MaxHz": float(f0_max_hz),
        "magnitudes": base64.b64encode(np.ascontiguousarray(quant).tobytes()).decode("ascii"),
        "f0": f0,
        "intensity": intensity,
        "times": times,
    }


def clean_f0_track(
    f0: list[float | None],
    times: list[float] | None = None,
    *,
    stable_tol_semitones: float = 1.5,
    stable_min_seconds: float = 0.06,
    drastic_spread_semitones: float = 4.0,
    smooth_ratio: float = 0.6,
    spike_jump_semitones: float = 4.0,
) -> list[float | None]:
    """Replace 基頻 pitch-detection artifacts with pitch borrowed from the 平穩音高
    (stable pitch) around them — never a hard cut.

    First, YIN octave/harmonic errors are folded back onto the surrounding pitch
    (:func:`_snap_harmonic_octaves`) — these mis-tracked ×2/×3/×4 plateaus look
    stable and are the 劇烈變化 left standing between two consistent notes.

    Then only **unstable** bins are touched: a bin belongs to a stable note when it
    sits inside a window of consecutive bins whose pitch stays within
    ``stable_tol_semitones`` for at least ``stable_min_seconds``. A sustained pitch
    (even vibrato, whose steady portions still register as stable) is therefore left
    exactly as measured. What remains are maximal runs of consecutive voiced-but-
    unstable bins — the 音高劇烈變化 passages.

    Such a run is treated as an artifact and removed when it either clears every
    flanking stable anchor by ``spike_jump_semitones`` in one direction (a drastic
    up-then-down / down-then-up 反方向 spike) or swings across
    ``drastic_spread_semitones`` while zig-zagging (``smooth_ratio``). A one-way
    sweep is kept — that is a real 滑音 (glide). When a run is removed, its bins are
    **filled from the surrounding stable pitch** rather than deleted:

    * stable pitch on both sides → a straight line between them (依前後穩定音高替補);
    * stable pitch on one side only → that pitch is held across the run (接上鄰接的
      穩定音高);
    * silence on both sides (nothing to borrow) → the bins clear to ``None``.
    """
    n = len(f0)
    result = list(f0)
    if n < 3:
        return result

    bin_seconds = _bin_seconds(times)
    # A held note lasts at least ``stable_min_seconds``; translate that to a bin
    # count, falling back to a small constant when no times are supplied.
    min_stable_bins = max(2, round(stable_min_seconds / bin_seconds)) if bin_seconds > 0 else 4

    # Fold octave/harmonic mis-tracking back onto the surrounding pitch first, so the
    # fill pass reads true anchors (and isn't fooled by a wrong-octave "stable" note).
    result = _snap_harmonic_octaves(result, bin_seconds)

    # Semitone space; only differences matter so the reference (1 Hz) is arbitrary.
    st: list[float | None] = [
        12.0 * math.log2(hz) if (hz is not None and hz > 0) else None for hz in result
    ]
    stable = _mark_stable(st, min_stable_bins, stable_tol_semitones)

    i = 0
    while i < n:
        if st[i] is None or stable[i]:
            i += 1
            continue
        # [i, j) is a maximal run of consecutive voiced-but-unstable bins. Its
        # neighbours are, by construction, either stable pitch or silence/edge.
        j = i
        while j < n and st[j] is not None and not stable[j]:
            j += 1
        left = st[i - 1] if i > 0 and st[i - 1] is not None else None
        right = st[j] if j < n and st[j] is not None else None
        if _is_artifact_segment(
            st[i:j], left, right, drastic_spread_semitones, smooth_ratio, spike_jump_semitones
        ):
            _fill_from_anchors(result, i, j, left, right)
        i = j

    return result


def _bin_seconds(times: list[float] | None) -> float:
    """Median spacing of the (possibly non-uniform) time axis, or ``0.0``."""
    if times and len(times) >= 2:
        diffs = [b - a for a, b in zip(times, times[1:]) if b > a]
        if diffs:
            return float(np.median(diffs))
    return 0.0


# Harmonic ratios YIN latches onto by mistake (2nd/3rd/4th harmonic → ×2/×3/×4,
# period-doubling → ÷2/÷3/÷4), as semitone shifts.
_HARMONIC_SHIFTS = tuple(12.0 * math.log2(r) for r in (0.25, 1 / 3, 0.5, 2.0, 3.0, 4.0))


def _snap_harmonic_octaves(
    f0: list[float | None],
    bin_seconds: float,
    *,
    win_seconds: float = 0.8,
    near_st: float = 5.0,
    tol_st: float = 2.5,
    iters: int = 2,
) -> list[float | None]:
    """Fold YIN octave/harmonic errors back onto the surrounding pitch.

    A held note can be mis-tracked a whole octave (or ×3 / ×4) off for several bins,
    which registers as a *stable* plateau the run-based cleanup never touches — this
    is the residual 劇烈變化 left between two otherwise-consistent notes. Each voiced
    bin more than ``near_st`` semitones from the median of its ``win_seconds``
    neighbourhood is shifted by whichever harmonic ratio (½, ⅓, ¼, ×2, ×3, ×4) lands
    it within ``tol_st`` of that median. Because only integer harmonic ratios are
    tried and the result must fall within a narrow tolerance of the local pitch, a
    real melodic leap (a fourth, fifth, even a major sixth) is never moved — only a
    near-exact octave/harmonic error is. Two passes let the median clean up once the
    grossest errors are folded in."""
    n = len(f0)
    if n == 0 or bin_seconds <= 0:
        return list(f0)
    win = max(5, round(win_seconds / bin_seconds))
    out = list(f0)
    for _ in range(iters):
        st = [12.0 * math.log2(x) if (x is not None and x > 0) else None for x in out]
        nxt = list(out)
        for i in range(n):
            here = st[i]
            if here is None:
                continue
            lo, hi = max(0, i - win), min(n, i + win + 1)
            window = [st[k] for k in range(lo, hi) if st[k] is not None]
            # Only correct a bin embedded in continuous voice; a short blob floating
            # in silence has no reliable local pitch and is left for the fill pass.
            if len(window) < 4 or len(window) < 0.5 * (hi - lo):
                continue
            base = float(np.median(window))
            gap = abs(here - base)
            if gap <= near_st:
                continue  # within a fourth of the local pitch → real melody, leave it
            best_gap, best_val = gap, None
            for shift in _HARMONIC_SHIFTS:
                candidate_gap = abs(here + shift - base)
                if candidate_gap < best_gap:
                    best_gap, best_val = candidate_gap, here + shift
            if best_val is not None and best_gap <= tol_st:
                nxt[i] = round(2.0 ** (best_val / 12.0), 1)
        out = nxt
    return out


def _mark_stable(st: list[float | None], min_bins: int, tol: float) -> list[bool]:
    """Flag every bin that belongs to a stable note (see :func:`_mark_stable_run`)."""
    n = len(st)
    stable = [False] * n
    run_start: int | None = None
    for i in range(n + 1):
        voiced = i < n and st[i] is not None
        if voiced and run_start is None:
            run_start = i
        elif not voiced and run_start is not None:
            _mark_stable_run(st, stable, run_start, i, min_bins, tol)
            run_start = None
    return stable


def _mark_stable_run(
    st: list[float | None],
    stable: list[bool],
    start: int,
    end: int,
    min_bins: int,
    tol: float,
) -> None:
    """Flag every bin in ``[start, end)`` that sits inside a window of ``min_bins``
    consecutive voiced bins whose pitch spread stays within ``tol`` semitones."""
    vals = [float(st[k]) for k in range(start, end)]  # every bin here is voiced
    m = len(vals)
    if m < min_bins:
        return
    for a in range(0, m - min_bins + 1):
        window = vals[a : a + min_bins]
        if max(window) - min(window) <= tol:
            for b in range(a, a + min_bins):
                stable[start + b] = True


def _is_artifact_segment(
    seg_st: list[float | None],
    left: float | None,
    right: float | None,
    spread_threshold: float,
    smooth_ratio: float,
    jump: float,
) -> bool:
    """True when an unstable run is a detection artifact, not a sung 滑音/技巧.

    A run that clears every present stable anchor by ``jump`` in one direction is a
    drastic 變高又變低 / 變低又變高 spike — an artifact even when its own two bins
    rise together (a real glide never overshoots both the note before *and* after
    it). A one-directional sweep between the anchors is a 滑音 and is kept. Anything
    left that zig-zags across ``spread_threshold`` is erratic and removed."""
    vals = [float(v) for v in seg_st]
    if not vals:
        return False

    anchors = [a for a in (left, right) if a is not None]
    if anchors:
        peak = all(x - a >= jump for x in vals for a in anchors)
        valley = all(a - x >= jump for x in vals for a in anchors)
        if peak or valley:
            return True  # drastic spike vs the held note(s) → artifact

    total_variation = sum(abs(b - a) for a, b in zip(vals, vals[1:]))
    net = abs(vals[-1] - vals[0])
    if total_variation > 0 and net / total_variation >= smooth_ratio:
        return False  # smooth one-way sweep → 滑音, keep

    return (max(vals) - min(vals)) >= spread_threshold


def _fill_from_anchors(
    result: list[float | None],
    start: int,
    end: int,
    left: float | None,
    right: float | None,
) -> None:
    """Replace ``result[start:end]`` using the flanking stable pitch: interpolate
    between both anchors, hold the single available one, or clear to ``None`` when
    neither side has pitch to borrow. ``left`` / ``right`` are semitones."""
    length = end - start
    if left is not None and right is not None:
        for t in range(length):
            val = left + (right - left) * (t + 1) / (length + 1)
            result[start + t] = round(2.0 ** (val / 12.0), 1)
    elif left is not None:
        for t in range(length):
            result[start + t] = result[start - 1]  # hold the note before (exact Hz)
    elif right is not None:
        for t in range(length):
            result[start + t] = result[end]  # hold the note after (exact Hz)
    else:
        for t in range(length):
            result[start + t] = None


def _extend_attack_release(
    f0: list[float | None],
    intensity: list[float],
    *,
    floor_percentile: float = 15.0,
    gate_ratio: float = 1.8,
    max_bins: int = 3,
) -> list[float | None]:
    """Grow each voiced run into its 頭尾 (attack / release) where the loudness
    envelope shows the note is still sounding.

    The onset and tail of a note are quiet, so the pitch detector often drops them
    even though the 字 is clearly audible — leaving the 基頻 curve starting late and
    ending early. Each unvoiced bin adjacent to a run is filled with the run's edge
    pitch **only while its intensity stays above a noise-relative gate**
    (``gate_ratio`` × the ``floor_percentile`` intensity), and never more than
    ``max_bins`` bins out. That keeps a real attack/release but stops at the room
    noise floor, so a quiet breath or hiss is not mistaken for pitch (勿補太多抓到
    noise)."""
    n = len(f0)
    if n == 0 or len(intensity) != n:
        return f0
    floor = float(np.percentile(np.asarray(intensity, dtype=float), floor_percentile))
    gate = floor * gate_ratio
    if gate <= 0:
        return f0

    out = list(f0)
    i = 0
    while i < n:
        if f0[i] is None:
            i += 1
            continue
        j = i
        while j < n and f0[j] is not None:
            j += 1
        # attack: hold the onset pitch backward through the rising edge
        onset = f0[i]
        count, k = 0, i - 1
        while (
            k >= 0
            and f0[k] is None
            and out[k] is None
            and count < max_bins
            and intensity[k] >= gate
        ):
            out[k] = onset
            k -= 1
            count += 1
        # release: hold the offset pitch forward through the decaying tail
        offset = f0[j - 1]
        count, k = 0, j
        while (
            k < n
            and f0[k] is None
            and out[k] is None
            and count < max_bins
            and intensity[k] >= gate
        ):
            out[k] = offset
            k += 1
            count += 1
        i = j
    return out


def hz_to_jianpu(hz: float | None, tonic_hz: float | None) -> str:
    """Convert a pitch in Hz to a 簡譜 (jianpu) number relative to a tonic.

    The tonic maps to ``1`` (do). Pitches above the tonic octave gain a
    combining dot above, pitches below gain a dot below. Returns an empty
    string when the pitch or tonic is missing or non-positive.
    """
    if not hz or not tonic_hz or hz <= 0 or tonic_hz <= 0:
        return ""

    semitones = round(12.0 * math.log2(hz / tonic_hz))
    octave, degree = divmod(semitones, 12)
    digit = _JIANPU_DEGREES[degree]
    if octave > 0:
        return digit + _JIANPU_DOT_ABOVE * octave
    if octave < 0:
        return digit + _JIANPU_DOT_BELOW * (-octave)
    return digit


def jianpu_glide(start_hz: float | None, end_hz: float | None, tonic_hz: float | None) -> str:
    """Render a 簡譜 glide between two pitches.

    When the leading and trailing pitch of a segment land on the same scale
    degree the note is steady and the single degree is returned. When they
    differ (a portamento / 滑音) the two degrees are joined with an arrow that
    shows the slide direction, e.g. ``3↗5`` or ``5↘1``.
    """
    start = hz_to_jianpu(start_hz, tonic_hz)
    end = hz_to_jianpu(end_hz, tonic_hz)
    if not start:
        return end
    if not end or start == end:
        return start
    arrow = _JIANPU_GLIDE_UP if (end_hz or 0.0) >= (start_hz or 0.0) else _JIANPU_GLIDE_DOWN
    return f"{start}{arrow}{end}"


# Base scale degrees 1-7 (no accidental) → semitones above the tonic.
_JIANPU_BASE_SEMITONES = {"1": 0, "2": 2, "3": 4, "4": 5, "5": 7, "6": 9, "7": 11}


def jianpu_to_semitones(jianpu: str | None) -> float | None:
    """Parse a 簡譜 token back into semitones above the tonic (inverse of
    :func:`hz_to_jianpu`).

    Understands the digits 1-7, a leading ``#``/``b`` accidental, octave marks
    (combining dot above/below as produced by :func:`hz_to_jianpu`, or the ASCII
    shortcuts ``'``/``^`` for up and ``,``/``_`` for down), and a glide such as
    ``3↗5`` (the leading degree is used). Returns ``None`` for rests/blanks or
    anything unparseable so the caller can treat it as silence.
    """
    if not jianpu:
        return None
    token = jianpu.strip()
    for arrow in (_JIANPU_GLIDE_UP, _JIANPU_GLIDE_DOWN):
        if arrow in token:
            token = token.split(arrow, 1)[0]
            break

    octave = 0
    body = ""
    for char in token:
        if char in (_JIANPU_DOT_ABOVE, "'", "^", "˙", "̇"):
            octave += 1
        elif char in (_JIANPU_DOT_BELOW, ",", "_", "̣"):
            octave -= 1
        elif not char.isspace():
            body += char

    accidental = 0
    while body[:1] in ("#", "♯", "b", "♭"):
        accidental += 1 if body[0] in ("#", "♯") else -1
        body = body[1:]
    if not body or body[0] not in _JIANPU_BASE_SEMITONES:
        return None
    base = _JIANPU_BASE_SEMITONES[body[0]]
    return float(base + accidental + 12 * octave)


def pitch_cents_off(hz: float | None, tonic_hz: float | None) -> float | None:
    """Signed distance, in cents, from the nearest scale degree of the tonic.

    ``0`` means perfectly in tune with the tonic's equal-tempered grid; the
    value approaches ±50 cents at the midpoint between two degrees. Returns
    ``None`` when the pitch or tonic is missing.
    """
    if not hz or not tonic_hz or hz <= 0 or tonic_hz <= 0:
        return None
    semitones = 12.0 * math.log2(hz / tonic_hz)
    return (semitones - round(semitones)) * 100.0


# Krumhansl-Schmuckler key profiles: how stable each scale degree is perceived
# to be in a major / minor key. Correlating a duration-weighted pitch-class
# histogram against all 12 rotations picks the key. A plain "how many notes are
# diatonic" score cannot do this alone — it is identical for all seven modes of
# one scale — so the profile is what resolves the *root* within the scale.
_KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
# Semitones above the tonic that carry a plain (accidental-free) 簡譜 digit.
_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
# Arbitrary anchor for the cents axis; only pitch *classes* are read off it, and
# the octave is placed against the melody afterwards, so the value is immaterial.
_TONIC_REF_HZ = 440.0


@dataclass(frozen=True)
class TonicEstimate:
    """The 主音 a 簡譜 is written against.

    ``source`` is ``key`` when the estimate came from key detection, ``median``
    when the evidence was too thin and the melody's median pitch was used
    instead, and ``empty`` when there was nothing to measure. ``confidence`` is
    the share of sung time landing on the chosen key's seven degrees, and is
    ``0`` for anything but a ``key`` estimate.
    """

    hz: float | None
    confidence: float
    source: str


def estimate_tonic(
    notes: Sequence[tuple[float | None, float]],
    *,
    min_notes: int = 8,
    min_confidence: float = 0.75,
    final_note_weight: float = 3.0,
) -> TonicEstimate:
    """Estimate the 主音 (the pitch that 簡譜 writes as ``1``) from sung notes.

    ``notes`` is ``(hz, duration_seconds)`` per note, **in time order**. The
    melody's *median* pitch is **not** the tonic — a tune usually sits around
    its third or fifth, so writing 簡譜 against the median transposes every
    degree, and once the median lands between two scale tones (which real,
    imperfectly-tuned singing always does) a third to a half of the notes also
    pick up a spurious accidental. Instead the notes are binned into a
    duration-weighted pitch-class histogram (after correcting the recording's
    own tuning) and matched against the key profiles.

    A minor key is returned as its **relative major**, which is how 簡譜 writes
    it: ``1`` stays the relative major's root and the melody centres on ``6``.

    Falls back to the median when there are too few notes or the best key still
    leaves too much of the melody off-scale — speech, or a tuneless recording,
    should not be forced onto a key. A keyless (chromatic) melody scores around
    ``0.6`` on that share and a real tune around ``0.95``, which is where
    ``min_confidence`` sits between them.
    """
    valid = [(float(hz), float(weight)) for hz, weight in notes if hz and hz > 0]
    if not valid:
        return TonicEstimate(None, 0.0, "empty")

    hz_values = np.array([hz for hz, _ in valid], dtype=np.float64)
    fallback = TonicEstimate(float(np.median(hz_values)), 0.0, "median")
    if len(valid) < min_notes:
        return fallback

    weights = np.array([weight for _, weight in valid], dtype=np.float64)
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    if not np.any(weights > 0):
        weights = np.ones_like(hz_values)
    # Cadence prior: a melody resolves onto its tonic, and the pitch-class
    # histogram alone cannot separate a key from its dominant when the tune
    # dwells on the fifth (this is what mis-reads 小蜜蜂 as G major). The boost
    # scales the final note's own duration, so a stray short trailing note —
    # a breath, a hallucinated character — cannot hijack the key.
    weights = weights.copy()
    weights[-1] *= max(1.0, final_note_weight)

    cents = 1200.0 * np.log2(hz_values / _TONIC_REF_HZ)
    offset = _tuning_offset_cents(cents, weights)
    classes = np.mod(np.rint((cents - offset) / 100.0), 12).astype(int)
    histogram = np.zeros(12, dtype=np.float64)
    np.add.at(histogram, classes, weights)
    total = float(histogram.sum())
    if total <= 0:
        return fallback
    # A key needs a scale to be visible. One sustained tone, or a two-note
    # chant, has no key to find and would otherwise "fit" any scale containing
    # it perfectly — so require a tetrachord's worth of distinct pitch classes
    # (ignoring slivers) before trusting the estimate over the median.
    if int(np.count_nonzero(histogram >= total * 0.02)) < 4:
        return fallback

    best_score, best_root, best_mode = -2.0, 0, "major"
    for mode, profile in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
        template = np.asarray(profile, dtype=np.float64)
        for root in range(12):
            score = _correlation(np.roll(histogram, -root), template)
            if score > best_score:
                best_score, best_root, best_mode = score, root, mode
    if best_score <= -1.5:  # every note in one pitch class → no key to find
        return fallback

    root = (best_root + 3) % 12 if best_mode == "minor" else best_root
    diatonic = {(root + step) % 12 for step in _MAJOR_SCALE}
    confidence = float(sum(histogram[pitch_class] for pitch_class in diatonic) / total)
    if confidence < min_confidence:
        return fallback

    tonic_hz = _TONIC_REF_HZ * 2.0 ** ((offset + 100.0 * root) / 1200.0)
    return TonicEstimate(_place_octave(tonic_hz, float(np.median(hz_values))), confidence, "key")


#: Note values as multiples of a beat, with their 簡譜/樂理 names. A 簡譜 number
#: on its own is one beat; shorter notes take underlines, longer ones trailing
#: dashes, and the dotted values add half again.
_NOTE_VALUES = (
    (4.0, "全音符"),
    (3.0, "附點二分音符"),
    (2.0, "二分音符"),
    (1.5, "附點四分音符"),
    (1.0, "四分音符"),
    (0.75, "附點八分音符"),
    (0.5, "八分音符"),
    (0.375, "附點十六分音符"),
    (0.25, "十六分音符"),
)


#: Three-frame Hann, applied to the onset envelope — see :func:`_onset_envelope`.
_ONSET_SMOOTHING = np.array([0.25, 0.5, 0.25])

#: 音準 bands, in cents from the nearest scale degree. 50 cents is the midpoint
#: between two semitones — the furthest a note can be from the grid, and the
#: point where it stops being a note in tune and becomes the note next door.
_IN_TUNE_CENTS = 20.0
_OFF_PITCH_CENTS = 35.0
_WORST_CENTS = 50.0


@dataclass(frozen=True)
class IntonationScore:
    """How close the singing sits to its own tuning grid."""

    #: 0–100: the duration-weighted share of sung time on pitch, with a note
    #: exactly between two semitones scoring zero. ``None`` when nothing was
    #: measurable.
    score: float | None
    median_abs_cents: float | None
    #: Share of sung *time* within ±20 cents.
    in_tune_ratio: float
    #: Notes beyond ±35 cents — the ones worth looking at. A note a whole
    #: semitone off is *not* one of them: it lands on the next degree, in tune.
    #: This band is the sour, stuck-between-two-notes case.
    off_pitch_count: int
    #: Notes that were scored. Glides are the caller's job to exclude.
    counted: int


def tuning_label(cents: float | None) -> str:
    """``準`` / ``略偏`` / ``走音`` for one note's distance from the grid."""
    if cents is None:
        return ""
    distance = abs(cents)
    if distance <= _IN_TUNE_CENTS:
        return "準"
    return "略偏" if distance <= _OFF_PITCH_CENTS else "走音"


def score_intonation(notes: Sequence[tuple[float | None, float]]) -> IntonationScore:
    """Score ``(cents_off, duration_seconds)`` notes for 音準.

    Weighted by how long each note is held, because a sustained note sung flat
    is heard and a passing one is not. The per-note quality falls linearly from
    1 at the grid to 0 at 50 cents, so the score reads as "the share of sung
    time that landed on pitch".

Three things it deliberately does not measure:

    * **Whether the right note was sung.** With no reference melody, a fifth
      sung perfectly in tune scores full marks.
    * **Absolute pitch.** The 主音 carries the recording's own tuning, so a
      performance sung uniformly a quarter-tone sharp scores 100 — with no
      reference there is nothing for it to be sharp *of*. What is scored is
      note-to-note consistency, which is what an unaccompanied singer can be
      judged on at all.
    * **Glides**, which the caller must exclude: a 滑音 sweeps between two
      degrees on purpose, so its median pitch sits between them and would read
      as the worst kind of 走音.
    """
    valid = [
        (abs(float(cents)), max(0.0, float(duration)))
        for cents, duration in notes
        if cents is not None and np.isfinite(cents)
    ]
    if not valid:
        return IntonationScore(None, None, 0.0, 0, 0)

    distances = np.array([cents for cents, _ in valid], dtype=np.float64)
    weights = np.array([duration for _, duration in valid], dtype=np.float64)
    if not np.any(weights > 0):
        weights = np.ones_like(distances)

    quality = np.clip(1.0 - distances / _WORST_CENTS, 0.0, 1.0)
    total = float(weights.sum())
    return IntonationScore(
        score=float(100.0 * (quality * weights).sum() / total),
        median_abs_cents=float(np.median(distances)),
        in_tune_ratio=float(weights[distances <= _IN_TUNE_CENTS].sum() / total),
        off_pitch_count=int(np.count_nonzero(distances > _OFF_PITCH_CENTS)),
        counted=len(valid),
    )


@dataclass(frozen=True)
class TempoEstimate:
    """The pulse a 簡譜's note values are counted against."""

    bpm: float | None
    beat_seconds: float | None
    #: Where the first beat falls, in seconds from the start of the audio.
    phase_seconds: float
    #: Normalised autocorrelation at the chosen period. Free-tempo singing and
    #: speech score near zero — there is no pulse to find — so the caller should
    #: leave note values off rather than quantise against a guess.
    confidence: float


@dataclass(frozen=True)
class MeterEstimate:
    """How many beats group into one 小節 (measure), and where the downbeat sits."""

    #: 2 / 3 / 4. ``None`` only when there is no beat at all. Falls back to 4
    #: (common time) whenever the accent pattern is too weak to tell metres apart.
    beats_per_measure: int | None
    #: Contrast between the downbeat's accent and the rest, in [0, 1]. Low values
    #: mean "assumed 4/4", not "measured 4/4".
    confidence: float
    #: Which beat of the pulse the downbeat lands on, counted from ``phase_seconds``
    #: (0 = the beat grid's own origin is already the downbeat).
    downbeat_offset: int


def estimate_tempo(
    samples: np.ndarray,
    sample_rate: int,
    *,
    min_bpm: float = 60.0,
    max_bpm: float = 200.0,
    frame_ms: float = 10.0,
    min_confidence: float = 0.4,
) -> TempoEstimate:
    """Estimate the beat from the audio's onset pattern.

    A spectral-flux onset envelope is autocorrelated, and the period with the
    strongest periodicity becomes the beat. Candidates are weighted by a
    log-Gaussian prior centred on 120 BPM, which is what stops a tune being
    reported at half or double speed — both are exactly as periodic, so the
    autocorrelation alone cannot separate them. A consequence worth knowing: a
    fast song may come back at half tempo with the note values doubled, which
    notates the same music and is what the prior is choosing on purpose.

    Returns ``bpm=None`` when nothing periodic is there. Measured on this repo's
    own recordings, speech scores 0.21–0.25 against 0.85+ for steady singing,
    which is where ``min_confidence`` sits — quantising a rubato performance
    against an invented pulse is worse than showing no note values at all.
    """
    hop = max(1, round(sample_rate * frame_ms / 1000.0))
    envelope = _onset_envelope(samples, hop)
    if envelope is None:
        return TempoEstimate(None, None, 0.0, 0.0)

    frame_rate = sample_rate / hop
    signal = envelope - envelope.mean()
    size = signal.size
    if size < 8 or not np.any(signal):
        return TempoEstimate(None, None, 0.0, 0.0)

    spectrum = np.fft.rfft(signal, 2 * size)
    correlation = np.fft.irfft(spectrum * np.conj(spectrum), 2 * size)[:size]
    if correlation[0] <= 0:
        return TempoEstimate(None, None, 0.0, 0.0)
    correlation = correlation / correlation[0]

    # Search tempo directly rather than integer lags: a period of 37.5 frames is
    # a real tempo (160 BPM at 10 ms frames), and rounding it to a frame is what
    # makes an estimator report such a song at half speed.
    tempos = np.arange(min_bpm, max_bpm + 1e-6, 0.5)
    lags = frame_rate * 60.0 / tempos
    usable = (lags >= 1.0) & (lags <= size - 1)
    if not np.any(usable):
        return TempoEstimate(None, None, 0.0, 0.0)
    tempos, lags = tempos[usable], lags[usable]

    scores = np.interp(lags, np.arange(size), correlation)
    prior = np.exp(-0.5 * (np.log2(tempos / 120.0) / 0.9) ** 2)
    best = int(np.argmax(scores * prior))
    confidence = float(max(0.0, scores[best]))
    if confidence < min_confidence:
        return TempoEstimate(None, None, 0.0, confidence)

    beat_seconds = float(lags[best]) / frame_rate
    return TempoEstimate(
        bpm=float(tempos[best]),
        beat_seconds=beat_seconds,
        phase_seconds=_beat_phase(envelope, max(1, round(lags[best]))) / frame_rate,
        confidence=confidence,
    )


#: Metres tried, in preference order — a tie keeps the earlier (simpler-to-read)
#: one, and 4 beating 2 on a strict margin is why duple songs still read as 4/4.
_METER_CHOICES = (4, 3, 2)


def estimate_meter(
    samples: np.ndarray,
    sample_rate: int,
    tempo: TempoEstimate,
    *,
    frame_ms: float = 10.0,
    min_confidence: float = 0.12,
) -> MeterEstimate:
    """Group the beat into a 小節 from where the loud beats recur.

    Needs a beat first (``tempo`` with a pulse); free-tempo material returns no
    metre. The onset energy is summed per beat, then folded at 2 / 3 / 4 beats:
    the fold whose one strong position stands out most is the metre. When nothing
    stands out the result is 4/4 with a low ``confidence`` — an assumption the
    caller can flag rather than a measurement.
    """
    if not tempo.bpm or not tempo.beat_seconds:
        return MeterEstimate(None, 0.0, 0)
    hop = max(1, round(sample_rate * frame_ms / 1000.0))
    envelope = _onset_envelope(samples, hop)
    if envelope is None:
        return MeterEstimate(4, 0.0, 0)
    frame_rate = sample_rate / hop
    accents = _beat_accents(
        envelope, tempo.beat_seconds * frame_rate, tempo.phase_seconds * frame_rate
    )
    return _meter_from_accents(accents, min_confidence=min_confidence)


def _beat_accents(
    envelope: np.ndarray, beat_frames: float, phase_frames: float
) -> np.ndarray:
    """Onset energy summed within each beat cell of the pulse grid."""
    if beat_frames <= 0:
        return np.zeros(0)
    out: list[float] = []
    k = 0
    while True:
        lo = phase_frames + k * beat_frames
        a, b = int(round(lo)), int(round(lo + beat_frames))
        a, b = max(0, a), min(envelope.size, b)
        if int(round(lo)) >= envelope.size:
            break
        out.append(float(envelope[a:b].sum()) if b > a else 0.0)
        k += 1
    return np.asarray(out)


def _meter_from_accents(accents: np.ndarray, *, min_confidence: float = 0.12) -> MeterEstimate:
    """Fold the per-beat accents at 2/3/4 and pick the clearest downbeat."""
    if accents.size < 8 or accents.sum() <= 0:  # fewer than a couple of measures
        return MeterEstimate(4 if accents.size else None, 0.0, 0)
    scored: dict[int, tuple[float, int]] = {}
    for m in _METER_CHOICES:
        if accents.size < 2 * m:
            continue
        folded = accents[: accents.size - accents.size % m].reshape(-1, m)
        means = folded.mean(axis=0)
        pos = int(means.argmax())
        down = float(means[pos])
        others = float((means.sum() - down) / (m - 1))
        contrast = ((down - others) / (down + others)) if down + others > 0 else 0.0
        # Bar-level autocorrelation at lag m rewards true periodic grouping (e.g.
        # 4/4 with a secondary beat-3 accent) over accidental sub-fold contrast.
        centered = accents - accents.mean()
        denom = float(np.dot(centered[:-m], centered[:-m]) * np.dot(centered[m:], centered[m:]))
        acf = (
            float(np.dot(centered[:-m], centered[m:]) / math.sqrt(denom))
            if denom > 1e-12
            else 0.0
        )
        score = 0.3 * contrast + 0.7 * max(0.0, acf) if contrast > 0 else contrast
        scored[m] = (score, pos)
    best_m, best_score, best_pos = 4, -1.0, 0
    for m in _METER_CHOICES:  # 4 first, so a tie keeps common time
        if m in scored and scored[m][0] > best_score:
            best_score, best_pos = scored[m]
            best_m = m
    if best_score < min_confidence:
        fallback_score, fallback_pos = scored.get(4, (max(0.0, best_score), 0))
        return MeterEstimate(4, round(max(0.0, fallback_score), 3), fallback_pos)
    return MeterEstimate(best_m, round(best_score, 3), best_pos)


def bar_before_flags(
    starts: Sequence[float], *, measure_seconds: float | None, origin_seconds: float
) -> list[bool]:
    """One flag per onset: True where a new 小節 opens on that note.

    A bar line is drawn *before* a note that falls in a later measure than its
    predecessor; the first note of a line never carries one. All-False when there
    is no metre to count against."""
    n = len(starts)
    if not measure_seconds or measure_seconds <= 0:
        return [False] * n
    flags = [False] * n
    previous: int | None = None
    for i, start in enumerate(starts):
        index = math.floor((start - origin_seconds) / measure_seconds)
        if previous is not None and index > previous:
            flags[i] = True
        previous = index
    return flags


def quantize_beats(seconds: float | None, beat_seconds: float | None) -> tuple[float | None, str]:
    """Snap a sounding duration to the nearest note value: ``(beats, name)``.

    Compared in log space, so being 10% out weighs the same on a semiquaver as
    on a semibreve. The character's own sounding length is used rather than the
    gap to the next onset: a syllable held into a rest is a note plus a rest,
    not a longer note.
    """
    if not seconds or not beat_seconds or seconds <= 0 or beat_seconds <= 0:
        return None, ""
    ratio = seconds / beat_seconds
    return min(_NOTE_VALUES, key=lambda value: abs(math.log(ratio / value[0])))


def _onset_envelope(
    samples: np.ndarray, hop: int, *, n_fft: int = 512, chunk: int = 1024
) -> np.ndarray | None:
    """Spectral flux: how much energy *appeared* between adjacent frames.

    Log-compressed first so the envelope follows perceived accents instead of
    the loudest band, and computed in chunks because a whole recording's STFT
    magnitudes would otherwise be held in memory all at once.

    Smoothed at the end over three frames. The envelope's real time resolution
    is the analysis window (32 ms), not the hop (10 ms), so a one-frame spike
    over-sharpens it: an onset falling between frames alternates which frame it
    lands on, and the autocorrelation then prefers *twice* the true period,
    where the alternation cancels out.
    """
    if samples.size < n_fft + hop:
        return None
    count = 1 + (samples.size - n_fft) // hop
    if count < 8:
        return None

    window = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(samples.astype(np.float64), n_fft)
    envelope = np.zeros(count - 1, dtype=np.float64)
    previous: np.ndarray | None = None
    for begin in range(0, count, chunk):
        stop = min(count, begin + chunk)
        magnitudes = np.log1p(
            np.abs(np.fft.rfft(frames[np.arange(begin, stop) * hop] * window, axis=1))
        )
        if previous is not None:
            envelope[begin - 1] = np.maximum(magnitudes[0] - previous, 0.0).sum()
        if stop - begin > 1:
            envelope[begin : stop - 1] = np.maximum(np.diff(magnitudes, axis=0), 0.0).sum(axis=1)
        previous = magnitudes[-1]
    return np.convolve(envelope, _ONSET_SMOOTHING, mode="same")


def _refine_lag(correlation: np.ndarray, lag: int) -> float:
    """Sub-frame period by fitting a parabola through the autocorrelation peak.

    At a 10 ms frame a whole frame of error is ~2 BPM at 120 — enough to drift
    a beat over a verse — and the peak's neighbours carry the missing fraction.
    """
    if lag <= 0 or lag + 1 >= correlation.size:
        return float(lag)
    left, centre, right = correlation[lag - 1], correlation[lag], correlation[lag + 1]
    denominator = left - 2.0 * centre + right
    if denominator == 0:
        return float(lag)
    shift = 0.5 * (left - right) / denominator
    return float(lag) + float(np.clip(shift, -0.5, 0.5))


def _beat_phase(envelope: np.ndarray, period: int) -> int:
    """The offset within one period where the onsets pile up — the downbeat."""
    if period <= 0 or envelope.size < period:
        return 0
    usable = envelope[: envelope.size - envelope.size % period]
    if usable.size == 0:
        return 0
    return int(np.argmax(usable.reshape(-1, period).sum(axis=0)))


def _tuning_offset_cents(cents: np.ndarray, weights: np.ndarray) -> float:
    """The recording's own tuning, as a ±50 cent shift of the semitone grid.

    Singing (and anything not cut to A440) sits off the nominal grid as a whole;
    binning against the unshifted grid would smear one note across two pitch
    classes. Averaged on the circle because the residual wraps at 100 cents.
    """
    angles = 2.0 * np.pi * (np.mod(cents, 100.0) / 100.0)
    x = float(np.sum(weights * np.cos(angles)))
    y = float(np.sum(weights * np.sin(angles)))
    if x == 0.0 and y == 0.0:
        return 0.0
    return math.atan2(y, x) / (2.0 * math.pi) * 100.0


def _correlation(values: np.ndarray, template: np.ndarray) -> float:
    """Pearson correlation; ``-2`` (never a winner) when either side is flat."""
    a = values - values.mean()
    b = template - template.mean()
    denom = float(np.sqrt(float(a @ a) * float(b @ b)))
    if denom <= 0:
        return -2.0
    return float(a @ b) / denom


def _place_octave(tonic_hz: float, reference_hz: float) -> float:
    """Drop the tonic into the octave the melody sits in, so most notes keep the
    plain degrees 1-7 instead of a pile of octave dots. This is the one thing
    median-as-tonic got right, and it is preserved."""
    if tonic_hz <= 0 or reference_hz <= 0:
        return tonic_hz
    return tonic_hz * 2.0 ** math.floor(math.log2(reference_hz / tonic_hz))


def _glide_edges(
    hz_points: list[float], edge_fraction: float
) -> tuple[float | None, float | None, float | None]:
    """Locate a slide from the pitch track's *rate of change*.

    Returns ``(start_hz, end_hz, position)``. The start/end pitches are the medians
    of the stable plateaus before and after the move (so they are not skewed by
    the slide itself, unlike a fixed front-/back-third), and ``position`` is the
    fraction of the segment where the pitch crosses halfway between them — the real
    place the glide happens. ``position`` is ``None`` for a steady note (the
    endpoints sit within a semitone, so it is not a glide)."""
    n = len(hz_points)
    if n == 0:
        return None, None, None
    if n < 4:
        edge = max(1, round(n * edge_fraction))
        return float(np.median(hz_points[:edge])), float(np.median(hz_points[-edge:])), None

    logs = np.log2(np.asarray(hz_points, dtype=np.float64))
    total = float(logs[-1] - logs[0])
    if abs(total) * 12.0 < 1.0:  # < 1 semitone end-to-end → steady, not a glide
        med = float(np.median(hz_points))
        return med, med, None

    tol = 1.0 / 12.0  # one semitone, in octaves
    s_end = 0
    while s_end + 1 < n and abs(logs[s_end + 1] - logs[0]) <= tol:
        s_end += 1
    e_start = n - 1
    while e_start - 1 >= 0 and abs(logs[e_start - 1] - logs[-1]) <= tol:
        e_start -= 1
    if e_start <= s_end:  # plateaus meet (a continuous slide) → split at the middle
        s_end = max(0, n // 2 - 1)
        e_start = min(n - 1, s_end + 1)

    start_hz = float(np.median(hz_points[: s_end + 1]))
    end_hz = float(np.median(hz_points[e_start:]))
    half = logs[0] + total / 2.0
    cross = n // 2
    for index in range(n):
        if (total > 0 and logs[index] >= half) or (total < 0 and logs[index] <= half):
            cross = index
            break
    position = min(0.9, max(0.1, cross / (n - 1)))
    return start_hz, end_hz, position


def analyze_segment(
    samples: np.ndarray,
    sample_rate: int,
    *,
    edge_fraction: float = 0.34,
) -> SegmentAnalysis:
    """Measure pitch range, slide edges/position, and loudness envelope."""
    if samples.size < 2:
        return SegmentAnalysis(None, None, None, None, None, 0.0, 0.0, 0.0)

    summary = summarize_pitch(samples, sample_rate)
    hz_points = [point.hz for point in summary.points if point.hz]
    start_hz, end_hz, glide_position = _glide_edges(hz_points, edge_fraction)

    half = max(1, samples.size // 2)
    return SegmentAnalysis(
        median_hz=summary.median_hz,
        min_hz=summary.min_hz,
        max_hz=summary.max_hz,
        start_hz=start_hz,
        end_hz=end_hz,
        intensity=calculate_rms(samples),
        intensity_start=calculate_rms(samples[:half]),
        intensity_end=calculate_rms(samples[half:]),
        glide_position=glide_position,
    )


def estimate_noise_floor(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 20.0,
    percentile: float = 10.0,
) -> float:
    """The room-tone RMS: the ``percentile``-th quietest short frame.

    Word edges (unvoiced consonants, aspiration) sit *below* the speech threshold
    but clearly *above* this floor, so :func:`extend_voiced_span` can tell them
    apart from true silence."""
    if sample_rate <= 0 or samples.size == 0:
        return 0.0
    frame = max(1, round(sample_rate * frame_ms / 1000.0))
    if samples.size < frame:
        return calculate_rms(samples)
    starts = range(0, samples.size - frame + 1, frame)
    rms = np.array([calculate_rms(samples[start : start + frame]) for start in starts])
    if rms.size == 0:
        return calculate_rms(samples)
    return float(np.percentile(rms, percentile))


def extend_voiced_span(
    samples: np.ndarray,
    sample_rate: int,
    start_sample: int,
    end_sample: int,
    *,
    floor_sample: int,
    ceil_sample: int,
    noise_floor: float,
    frame_ms: float = 10.0,
    energy_margin: float = 1.6,
) -> tuple[int, int]:
    """Grow ``[start_sample, end_sample]`` outward through audio that still belongs
    to the 字.

    The live VAD onsets/offsets a segment on an RMS *speech* threshold, so a 字's
    leading unvoiced consonant (s/sh/f/h…) or trailing breath — loud enough to be
    word structure but quieter than the threshold — gets clipped. Here, during
    post-processing, each edge is walked one short frame at a time and kept while
    its RMS stays above ``noise_floor * energy_margin`` (above room tone), stopping
    at the first truly silent frame or at ``[floor_sample, ceil_sample]`` (the
    neighbour midpoints / block edges, so adjacent 字 never merge)."""
    n = samples.size
    floor_sample = max(0, floor_sample)
    ceil_sample = min(n, ceil_sample)
    start_sample = max(floor_sample, min(start_sample, n))
    end_sample = max(start_sample, min(end_sample, ceil_sample))
    if n == 0:
        return start_sample, end_sample

    frame = max(1, round(sample_rate * frame_ms / 1000.0))
    threshold = max(noise_floor * energy_margin, 1e-6)

    new_start = start_sample
    while new_start - frame >= floor_sample:
        if calculate_rms(samples[new_start - frame : new_start]) < threshold:
            break
        new_start -= frame

    new_end = end_sample
    while new_end + frame <= ceil_sample:
        if calculate_rms(samples[new_end : new_end + frame]) < threshold:
            break
        new_end += frame

    return new_start, new_end


def _yin_pitch(
    frame: np.ndarray,
    sample_rate: int,
    min_lag: int,
    max_lag: int,
    threshold: float,
) -> tuple[float, float]:
    """Estimate one frame's f0 with YIN. Returns ``(hz, confidence)``.

    ``confidence`` is ``1 - d'(tau)`` at the chosen period (≈1 for a clean
    periodic frame, ≈0 for noise), so callers can gate on it like the old
    autocorrelation confidence.
    """
    n = frame.size
    max_lag = min(max_lag, n - 1)
    if max_lag <= min_lag:
        return 0.0, 0.0

    # Raw autocorrelation r[tau] for tau in [0, max_lag] via FFT (fast).
    size = 1
    while size < 2 * n:
        size <<= 1
    spectrum = np.fft.rfft(frame, size)
    autocorr = np.fft.irfft(spectrum * np.conj(spectrum), size)[: max_lag + 1]

    # Exact difference function d[tau] = A[tau] + B[tau] - 2 r[tau], where A/B are
    # the energies of the two (shrinking) windows compared at lag tau.
    squared = frame * frame
    prefix = np.concatenate(([0.0], np.cumsum(squared)))
    total = prefix[n]
    taus = np.arange(max_lag + 1)
    energy_head = prefix[n - taus]
    energy_tail = total - prefix[taus]
    difference = np.maximum(energy_head + energy_tail - 2.0 * autocorr, 0.0)

    # Cumulative mean normalized difference: d'[tau] = d[tau]*tau / sum_{1..tau} d.
    cmnd = np.ones(max_lag + 1, dtype=np.float64)
    running = np.cumsum(difference[1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        cmnd[1:] = difference[1:] * taus[1:] / running
    cmnd[~np.isfinite(cmnd)] = 1.0

    window = cmnd[min_lag : max_lag + 1]
    if window.size == 0:
        return 0.0, 0.0

    # Absolute threshold: the first local minimum that dips below ``threshold``;
    # falling back to the global minimum keeps a (lower-confidence) estimate.
    is_local_min = np.ones(window.size, dtype=bool)
    is_local_min[1:] &= window[1:] <= window[:-1]
    is_local_min[:-1] &= window[:-1] <= window[1:]
    candidates = np.where((window < threshold) & is_local_min)[0]
    best = int(candidates[0]) if candidates.size else int(np.argmin(window))
    best_lag = min_lag + best

    refined = _parabolic_lag(cmnd, best_lag)
    if refined <= 0:
        return 0.0, 0.0
    confidence = float(max(0.0, min(1.0, 1.0 - cmnd[best_lag])))
    return sample_rate / refined, confidence


def _parabolic_lag(autocorr: np.ndarray, lag: int) -> float:
    if lag <= 0 or lag >= autocorr.size - 1:
        return float(lag)

    left = float(autocorr[lag - 1])
    center = float(autocorr[lag])
    right = float(autocorr[lag + 1])
    denominator = left - 2 * center + right
    if abs(denominator) < 1e-12:
        return float(lag)
    return float(lag + 0.5 * (left - right) / denominator)


def _thin_pitch_points(points: list[PitchPoint], max_points: int) -> list[PitchPoint]:
    if max_points <= 0 or len(points) <= max_points:
        return points

    indices = np.linspace(0, len(points) - 1, max_points)
    return [points[round(float(index))] for index in indices]


class _SampleRingBuffer:
    def __init__(self, capacity: int) -> None:
        self._buffer = np.empty(max(1, capacity), dtype=np.float32)
        self._start = 0
        self._length = 0

    @property
    def length(self) -> int:
        return self._length

    def append(self, samples: np.ndarray) -> None:
        if not samples.size:
            return
        self._ensure_capacity(self._length + samples.size)
        end = (self._start + self._length) % self._buffer.size
        first = min(samples.size, self._buffer.size - end)
        self._buffer[end : end + first] = samples[:first]
        remaining = samples.size - first
        if remaining:
            self._buffer[:remaining] = samples[first:]
        self._length += samples.size

    def copy(self, count: int) -> np.ndarray:
        count = min(count, self._length)
        output = np.empty(count, dtype=np.float32)
        first = min(count, self._buffer.size - self._start)
        output[:first] = self._buffer[self._start : self._start + first]
        remaining = count - first
        if remaining:
            output[first:] = self._buffer[:remaining]
        return output

    def drop(self, count: int) -> None:
        count = min(count, self._length)
        self._start = (self._start + count) % self._buffer.size
        self._length -= count
        if self._length == 0:
            self._start = 0

    def take(self, count: int) -> np.ndarray:
        samples = self.copy(count)
        self.drop(count)
        return samples

    def _ensure_capacity(self, required: int) -> None:
        if required <= self._buffer.size:
            return

        new_capacity = max(required, self._buffer.size * 2)
        next_buffer = np.empty(new_capacity, dtype=np.float32)
        if self._length:
            next_buffer[: self._length] = self.copy(self._length)
        self._buffer = next_buffer
        self._start = 0


class SpeechDetector(Protocol):
    """Per-frame speech/not-speech decision the utterance segmenter onsets on.

    ``is_speech`` is called once per fixed-size frame in stream order; a detector
    may keep state across calls (Silero's LSTM does), so a fresh detector is built
    per connection and never shared between streams."""

    name: str

    def is_speech(self, frame: np.ndarray) -> bool:
        ...


# A speech segment's *offset* is gated a factor below its *onset* by default, so a
# sentence-final syllable trailing off in volume (自然的句尾漸弱) is still held as
# speech down to this lower level instead of being cut the instant it dips under the
# onset gate. Onset stays at the full threshold, so quiet steady noise can't start a
# segment — only the tail of already-detected speech is extended.
_RMS_RELEASE_RATIO = 0.5


class RmsSpeechDetector:
    """The original energy gate, now with attack/release hysteresis (a Schmitt
    trigger). A frame *starts* speech when its RMS clears ``rms_threshold`` and
    *keeps* being speech until RMS falls below the lower ``release_threshold``.

    Cheap, and can't tell speech from equally-loud steady noise (冷氣/路噪) — the
    reason the Silero detector exists — but the asymmetric gate stops a naturally
    decaying 句尾 syllable (whose RMS slides under the onset gate while it is still
    being spoken) from being clipped, which the single-threshold version dropped.
    Onset is unchanged, so noise rejection at the start of a segment is unaffected."""

    name = "rms"

    def __init__(self, rms_threshold: float, *, release_threshold: float | None = None) -> None:
        self.rms_threshold = float(rms_threshold)
        release = (
            self.rms_threshold * _RMS_RELEASE_RATIO
            if release_threshold is None
            else float(release_threshold)
        )
        # Keep release in [0, onset]: above onset would invert the hysteresis (offset
        # harder than onset), below 0 is meaningless.
        self.release_threshold = max(0.0, min(release, self.rms_threshold))
        self._active = False

    def is_speech(self, frame: np.ndarray) -> bool:
        rms = calculate_rms(frame)
        # Once speaking, hold speech down to the lower release gate; when silent,
        # require the full onset gate to (re)start — the asymmetry is the fix.
        self._active = rms >= (self.release_threshold if self._active else self.rms_threshold)
        return self._active


# Silero v6 (as bundled by faster-whisper) is a 16 kHz model that scores exactly
# 512-sample (32 ms) chunks, each prepended with the previous chunk's last 64
# samples as context, and carries an LSTM hidden/cell state (1, 1, 128) forward.
_SILERO_CHUNK_SAMPLES = 512
_SILERO_CONTEXT_SAMPLES = 64
_SILERO_STATE = (1, 1, 128)


def _default_silero_model_path() -> str | None:
    """Path to the silero VAD ONNX that ships inside faster-whisper's assets, or
    ``None`` when faster-whisper isn't importable. Globbed (not hard-coded) so a
    version bump renaming ``silero_vad_v6.onnx`` doesn't silently break loading."""
    try:
        from faster_whisper.utils import get_assets_path
    except Exception:  # pragma: no cover - faster-whisper optional in dev
        return None

    import glob
    import os

    assets = get_assets_path()
    for pattern in ("silero*vad*.onnx", "*silero*.onnx", "*vad*.onnx"):
        matches = sorted(glob.glob(os.path.join(assets, pattern)))
        if matches:
            return matches[0]
    return None


class SileroSpeechDetector:
    """Streaming Silero VAD over onnxruntime. Judges *voice*, not loudness, so the
    far-field phone false-triggers that energy VAD produces on steady noise go away.

    faster-whisper bundles both the ONNX model and onnxruntime, so this adds no new
    dependency. Its own ``SileroVADModel`` resets state every call (batch use); here
    the LSTM state and the 64-sample context are carried across frames for true
    streaming. Construction never raises — an unavailable model/runtime is reported
    via :attr:`available` so the factory can fall back to RMS, and any *runtime*
    inference failure degrades this detector to an internal RMS gate (logged once).
    """

    name = "silero"

    def __init__(
        self,
        *,
        rms_threshold: float,
        rms_release_threshold: float | None = None,
        speech_threshold: float = 0.5,
        neg_threshold: float | None = None,
        model_path: str | None = None,
    ) -> None:
        # The RMS fallback (below) shares the same attack/release hysteresis as the
        # standalone RmsSpeechDetector so a mid-stream degrade doesn't regress the
        # 句尾漸弱 handling back to a bare threshold.
        self._rms_gate = RmsSpeechDetector(rms_threshold, release_threshold=rms_release_threshold)
        self.rms_threshold = rms_threshold
        self.speech_threshold = float(speech_threshold)
        # Hysteresis low edge: between neg and speech thresholds the previous
        # decision is held, so a wavering probability doesn't chatter the segmenter.
        self.neg_threshold = (
            float(neg_threshold)
            if neg_threshold is not None
            else max(0.0, self.speech_threshold - 0.15)
        )
        self.available = False
        self.unavailable_reason: str | None = None
        self._degraded = False
        self._session = None
        self._pending = np.empty(0, dtype=np.float32)
        self._context = np.zeros(_SILERO_CONTEXT_SAMPLES, dtype=np.float32)
        self._h = np.zeros(_SILERO_STATE, dtype=np.float32)
        self._c = np.zeros(_SILERO_STATE, dtype=np.float32)
        self._last_speech = False

        path = model_path or _default_silero_model_path()
        if not path:
            self.unavailable_reason = "silero VAD model not found in faster-whisper assets"
            return
        try:
            import onnxruntime
        except Exception as exc:  # pragma: no cover - onnxruntime optional in dev
            self.unavailable_reason = f"onnxruntime import failed: {exc}"
            return
        try:
            opts = onnxruntime.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.log_severity_level = 4
            self._session = onnxruntime.InferenceSession(
                path, providers=["CPUExecutionProvider"], sess_options=opts
            )
            self.available = True
        except Exception as exc:  # pragma: no cover - depends on model/runtime
            self.unavailable_reason = f"onnxruntime session failed: {exc}"

    def is_speech(self, frame: np.ndarray) -> bool:
        if self._degraded or self._session is None:
            return self._rms_gate.is_speech(frame)

        if frame.dtype != np.float32:
            frame = frame.astype(np.float32, copy=False)
        self._pending = (
            frame if self._pending.size == 0 else np.concatenate([self._pending, frame])
        )

        max_prob: float | None = None
        while self._pending.size >= _SILERO_CHUNK_SAMPLES:
            chunk = self._pending[:_SILERO_CHUNK_SAMPLES]
            self._pending = self._pending[_SILERO_CHUNK_SAMPLES:]
            try:
                prob = self._infer_chunk(chunk)
            except Exception as exc:  # pragma: no cover - depends on runtime
                logger.warning("silero VAD inference failed; falling back to RMS: %s", exc)
                self._degraded = True
                return self._rms_gate.is_speech(frame)
            max_prob = prob if max_prob is None else max(max_prob, prob)

        if max_prob is None:
            # Fewer than one chunk buffered so far — hold the previous decision.
            return self._last_speech
        if max_prob >= self.speech_threshold:
            self._last_speech = True
        elif max_prob < self.neg_threshold:
            self._last_speech = False
        # else: within the hysteresis band — keep _last_speech unchanged.
        return self._last_speech

    def _infer_chunk(self, chunk: np.ndarray) -> float:
        model_input = np.concatenate([self._context, chunk]).reshape(1, -1).astype(np.float32)
        output, self._h, self._c = self._session.run(
            None, {"input": model_input, "h": self._h, "c": self._c}
        )
        self._context = chunk[-_SILERO_CONTEXT_SAMPLES:].copy()
        return float(np.asarray(output).reshape(-1)[-1])


def make_speech_detector(
    kind: str,
    *,
    rms_threshold: float,
    rms_release_threshold: float | None = None,
    speech_threshold: float = 0.5,
    neg_threshold: float | None = None,
    model_path: str | None = None,
) -> SpeechDetector:
    """Build the requested detector, degrading to RMS when Silero can't load so a
    missing model/runtime never breaks recognition — only reverts to energy VAD."""
    if kind == "silero":
        detector = SileroSpeechDetector(
            rms_threshold=rms_threshold,
            rms_release_threshold=rms_release_threshold,
            speech_threshold=speech_threshold,
            neg_threshold=neg_threshold,
            model_path=model_path,
        )
        if detector.available:
            return detector
        logger.warning(
            "silero VAD unavailable (%s); using RMS energy VAD instead",
            detector.unavailable_reason,
        )
    return RmsSpeechDetector(rms_threshold, release_threshold=rms_release_threshold)


class AudioWindowBuffer:
    def __init__(
        self,
        sample_rate: int = 16_000,
        window_seconds: float = 2.0,
        overlap_seconds: float = 0.5,
        rms_threshold: float = 0.008,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if overlap_seconds < 0 or overlap_seconds >= window_seconds:
            raise ValueError("overlap_seconds must be less than window_seconds")

        self.sample_rate = sample_rate
        self.window_samples = round(sample_rate * window_seconds)
        self.overlap_samples = round(sample_rate * overlap_seconds)
        self.step_samples = self.window_samples - self.overlap_samples
        self.rms_threshold = rms_threshold

        initial_capacity = max(self.window_samples * 2, self.step_samples * 4, 1)
        self._samples = _SampleRingBuffer(initial_capacity)
        self._absolute_start = 0
        self._next_index = 0

    @property
    def buffered_seconds(self) -> float:
        return self._samples.length / self.sample_rate

    def append_pcm16(self, payload: bytes) -> list[AudioWindow]:
        chunk = pcm16le_to_float32(payload)
        if chunk.size:
            self._samples.append(chunk)
        return self.pop_ready()

    def pop_ready(self) -> list[AudioWindow]:
        windows: list[AudioWindow] = []
        while self._samples.length >= self.window_samples:
            samples = self._samples.copy(self.window_samples)
            rms = calculate_rms(samples)
            start = self._absolute_start / self.sample_rate
            end = (self._absolute_start + self.window_samples) / self.sample_rate
            windows.append(
                AudioWindow(
                    index=self._next_index,
                    start_seconds=start,
                    end_seconds=end,
                    samples=samples,
                    rms=rms,
                    is_speech=rms >= self.rms_threshold,
                )
            )
            self._samples.drop(self.step_samples)
            self._absolute_start += self.step_samples
            self._next_index += 1
        return windows


# When a held phrase forces a max-segment split, the cut is searched within this
# fraction of the segment (its tail region) so the head stays close to the cap yet
# still ends at a quiet point rather than through a sung note.
_SPLIT_SEARCH_LO = 0.75
_SPLIT_SEARCH_HI = 0.98


class AudioUtteranceBuffer:
    def __init__(
        self,
        sample_rate: int = 16_000,
        frame_ms: int = 100,
        pre_roll_ms: int = 300,
        end_silence_ms: int = 700,
        max_segment_seconds: float = 12.0,
        rms_threshold: float = 0.008,
        speech_detector: SpeechDetector | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if frame_ms <= 0:
            raise ValueError("frame_ms must be positive")
        if pre_roll_ms < 0:
            raise ValueError("pre_roll_ms must not be negative")
        if end_silence_ms <= 0:
            raise ValueError("end_silence_ms must be positive")
        if max_segment_seconds <= 0:
            raise ValueError("max_segment_seconds must be positive")

        self.sample_rate = sample_rate
        self.frame_samples = max(1, round(sample_rate * frame_ms / 1000))
        self.pre_roll_frames = round(pre_roll_ms / frame_ms)
        self.end_silence_frames = max(1, round(end_silence_ms / frame_ms))
        self.max_segment_samples = max(self.frame_samples, round(sample_rate * max_segment_seconds))
        self.rms_threshold = rms_threshold
        self._detector = speech_detector or RmsSpeechDetector(rms_threshold)

        self._pending = _SampleRingBuffer(max(self.frame_samples * 8, 1))
        self._pre_roll: list[np.ndarray] = []
        self._segment_chunks: list[np.ndarray] = []
        self._segment_start_sample: int | None = None
        self._segment_sample_count = 0
        self._silence_frames = 0
        self._absolute_position = 0
        self._next_index = 0

    @property
    def buffered_seconds(self) -> float:
        active = self._segment_sample_count + self._pending.length
        return active / self.sample_rate

    @property
    def detector_name(self) -> str:
        return getattr(self._detector, "name", "rms")

    def append_pcm16(self, payload: bytes) -> list[AudioWindow]:
        chunk = pcm16le_to_float32(payload)
        if chunk.size:
            self._pending.append(chunk)

        windows: list[AudioWindow] = []
        while self._pending.length >= self.frame_samples:
            frame_start = self._absolute_position
            frame = self._pending.take(self.frame_samples)
            self._absolute_position += frame.size
            emitted = self._process_frame(frame, frame_start)
            if emitted is not None:
                windows.append(emitted)
        return windows

    def flush(self) -> list[AudioWindow]:
        if self._pending.length:
            frame_start = self._absolute_position
            frame = self._pending.take(self._pending.length)
            self._absolute_position += frame.size
            emitted = self._process_frame(frame, frame_start)
            if emitted is not None:
                return [emitted]

        emitted = self._flush_active(remember_tail=False)
        return [emitted] if emitted is not None else []

    def _process_frame(self, frame: np.ndarray, frame_start: int) -> AudioWindow | None:
        # Voice-vs-not (Silero) or energy-vs-threshold (RMS) — the detector decides;
        # the segment/pre-roll/silence machinery below is identical either way.
        is_speech = self._detector.is_speech(frame)
        emitted: AudioWindow | None = None

        if is_speech:
            if not self._segment_chunks:
                pre_roll_samples = sum(chunk.size for chunk in self._pre_roll)
                self._segment_start_sample = max(0, frame_start - pre_roll_samples)
                self._segment_chunks = [chunk.copy() for chunk in self._pre_roll]
                self._segment_sample_count = pre_roll_samples
            self._append_segment_frame(frame)
            self._silence_frames = 0
        elif self._segment_chunks:
            self._append_segment_frame(frame)
            self._silence_frames += 1
            if self._silence_frames >= self.end_silence_frames:
                emitted = self._flush_active(remember_tail=True)
        else:
            self._remember_pre_roll(frame)

        if self._segment_sample_count >= self.max_segment_samples:
            emitted = self._force_split()

        return emitted

    def _append_segment_frame(self, frame: np.ndarray) -> None:
        self._segment_chunks.append(frame)
        self._segment_sample_count += frame.size

    def _remember_pre_roll(self, frame: np.ndarray) -> None:
        if self.pre_roll_frames <= 0:
            return
        self._pre_roll.append(frame.copy())
        if len(self._pre_roll) > self.pre_roll_frames:
            del self._pre_roll[: len(self._pre_roll) - self.pre_roll_frames]

    def _build_window(self, chunks: list[np.ndarray], start_sample: int) -> AudioWindow:
        samples = np.concatenate(chunks).astype(np.float32, copy=False)
        end_sample = start_sample + samples.size
        window = AudioWindow(
            index=self._next_index,
            start_seconds=start_sample / self.sample_rate,
            end_seconds=end_sample / self.sample_rate,
            samples=samples,
            rms=calculate_rms(samples),
            is_speech=True,
            kind="utterance",
        )
        self._next_index += 1
        return window

    def _reset_segment(self) -> None:
        self._segment_chunks = []
        self._segment_start_sample = None
        self._segment_sample_count = 0
        self._silence_frames = 0
        self._pre_roll = []

    def _flush_active(self, remember_tail: bool) -> AudioWindow | None:
        if not self._segment_chunks or self._segment_start_sample is None:
            return None

        tail = (
            self._segment_chunks[-self.pre_roll_frames :]
            if remember_tail and self.pre_roll_frames
            else []
        )
        window = self._build_window(self._segment_chunks, self._segment_start_sample)
        self._reset_segment()
        for chunk in tail:
            self._remember_pre_roll(chunk)
        return window

    def _force_split(self) -> AudioWindow | None:
        """Flush at the max-segment cap, but cut at the quietest recent frame (a
        syllable / word gap) instead of through whatever sound is playing, and carry
        the remainder over as the start of the next utterance.

        The live VAD never ends a continuously sung phrase (no 700 ms silence), so it
        previously hard-cut at exactly the cap — clipping a held note mid-sound and
        leaving the 歌詞 unfinished. Splitting at a quiet point keeps each piece a
        whole phrase and lets the carried-over tail finish the line in the next block.
        """
        if not self._segment_chunks or self._segment_start_sample is None:
            return None

        samples = np.concatenate(self._segment_chunks).astype(np.float32, copy=False)
        cut = self._best_split_sample(samples)
        if cut <= 0 or cut >= samples.size:
            return self._flush_active(remember_tail=True)

        start_sample = self._segment_start_sample
        head = samples[:cut]
        tail = samples[cut:]
        window = self._build_window([head], start_sample)

        # The tail continues contiguously (no overlap), so it is a clean new segment.
        # Re-chunk it into frame-sized pieces so the silence / pre-roll bookkeeping
        # (which counts in frames) keeps working.
        self._segment_chunks = [
            tail[index : index + self.frame_samples].copy()
            for index in range(0, tail.size, self.frame_samples)
        ] or [tail.copy()]
        self._segment_start_sample = start_sample + int(cut)
        self._segment_sample_count = int(tail.size)
        self._silence_frames = 0
        return window

    def _best_split_sample(self, samples: np.ndarray) -> int:
        """Sample to cut at when force-splitting: the *latest* point in the segment's
        tail region quiet enough to be a syllable / word gap (so the head stays close
        to the cap), or the deepest dip there when a held phrase never falls that
        quiet. Probed on a fine (~25 ms) window so short, legato dips that straddle
        frame boundaries are still found."""
        n = samples.size
        if n < self.frame_samples * 4:
            return n
        lo = int(n * _SPLIT_SEARCH_LO)
        hi = int(n * _SPLIT_SEARCH_HI)
        probe = max(1, self.frame_samples // 4)
        hop = max(1, probe // 2)
        quiet_threshold = max(self.rms_threshold * 1.5, calculate_rms(samples) * 0.5)

        latest_gap: int | None = None
        min_center = lo
        min_rms: float | None = None
        position = lo
        while position <= hi:
            value = calculate_rms(samples[position : position + probe])
            center = position + probe // 2
            if value <= quiet_threshold:
                latest_gap = center
            if min_rms is None or value < min_rms:
                min_rms = value
                min_center = center
            position += hop
        return latest_gap if latest_gap is not None else min_center
