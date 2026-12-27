"""Core luminance/histogram delta scoring and token/FPS-budgeted keyframe selection."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class SamplerError(ValueError):
    """Raised when frame signals or sampler budget configuration are invalid."""


@dataclass(frozen=True)
class FrameSignal:
    """Compact visual signature for a candidate video frame."""

    timestamp_s: float
    luma_mean: float
    histogram: Tuple[float, ...]

    def __post_init__(self) -> None:
        if self.timestamp_s < 0.0:
            raise SamplerError("timestamp_s must be non-negative.")
        if not (0.0 <= self.luma_mean <= 1.0):
            raise SamplerError("luma_mean must be normalized in [0.0, 1.0].")
        if not self.histogram:
            raise SamplerError("histogram must be non-empty.")
        total = sum(self.histogram)
        if total <= 0.0 or any(v < 0.0 for v in self.histogram):
            raise SamplerError("histogram values must be non-negative with positive sum.")


@dataclass(frozen=True)
class SamplerConfig:
    """Token budget, FPS cap, and scene-cut thresholds."""

    max_tokens: int = 2580
    tokens_per_frame: int = 258
    max_fps: float = 2.0
    scene_cut_threshold: float = 0.45
    min_frames: int = 1

    def __post_init__(self) -> None:
        if self.max_tokens <= 0 or self.tokens_per_frame <= 0:
            raise SamplerError("max_tokens and tokens_per_frame must be positive.")
        if self.max_fps <= 0.0:
            raise SamplerError("max_fps must be positive.")
        if not (0.0 < self.scene_cut_threshold <= 2.0):
            raise SamplerError("scene_cut_threshold must be in (0.0, 2.0].")
        if self.min_frames < 1:
            raise SamplerError("min_frames must be >= 1.")

    @property
    def max_frame_budget(self) -> int:
        return self.max_tokens // self.tokens_per_frame

    @property
    def min_interval_s(self) -> float:
        return 1.0 / self.max_fps


@dataclass(frozen=True)
class SelectedFrame:
    timestamp_s: float
    frame_index: int
    visual_delta: float
    is_scene_cut: bool
    selection_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_s": round(self.timestamp_s, 4),
            "frame_index": self.frame_index,
            "visual_delta": round(self.visual_delta, 4),
            "is_scene_cut": self.is_scene_cut,
            "selection_reason": self.selection_reason,
        }


@dataclass(frozen=True)
class SamplingPlan:
    total_candidates: int
    selected_count: int
    tokens_used: int
    max_tokens: int
    scene_cuts_detected: int
    scene_cuts_covered: int
    selected_frames: Tuple[SelectedFrame, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_candidates": self.total_candidates,
            "selected_count": self.selected_count,
            "tokens_used": self.tokens_used,
            "max_tokens": self.max_tokens,
            "scene_cuts_detected": self.scene_cuts_detected,
            "scene_cuts_covered": self.scene_cuts_covered,
            "selected_frames": [f.to_dict() for f in self.selected_frames],
        }


def frame_from_luma_grid(timestamp_s: float, pixels: Sequence[int], bins: int = 8) -> FrameSignal:
    """Build a normalized FrameSignal from 0..255 grayscale pixel values."""
    if not pixels:
        raise SamplerError("pixels must be non-empty.")
    if bins < 2:
        raise SamplerError("bins must be >= 2.")
    counts = [0] * bins
    total_luma = 0.0
    for px in pixels:
        if px < 0 or px > 255:
            raise SamplerError("Pixel values must be in [0, 255].")
        total_luma += px / 255.0
        b = min(bins - 1, (px * bins) // 256)
        counts[b] += 1
    n = float(len(pixels))
    return FrameSignal(
        timestamp_s=timestamp_s,
        luma_mean=total_luma / n,
        histogram=tuple(c / n for c in counts),
    )


def _normalize_hist(hist: Tuple[float, ...]) -> Tuple[float, ...]:
    s = sum(hist)
    return tuple(v / s for v in hist)


def _frame_delta(prev: FrameSignal, curr: FrameSignal) -> float:
    h1 = _normalize_hist(prev.histogram)
    h2 = _normalize_hist(curr.histogram)
    if len(h1) != len(h2):
        raise SamplerError("All frames must share the same histogram bin count.")
    hist_l1 = 0.5 * sum(abs(a - b) for a, b in zip(h1, h2))  # in [0, 1]
    luma_diff = abs(prev.luma_mean - curr.luma_mean)  # in [0, 1]
    return 0.7 * hist_l1 + 0.3 * luma_diff


class VideoKeyframeSampler:
    """Selects keyframes under multimodal token and FPS caps while covering scene cuts."""

    def __init__(self, config: Optional[SamplerConfig] = None) -> None:
        self.config = config or SamplerConfig()

    def sample(self, frames: Sequence[FrameSignal]) -> SamplingPlan:
        if not frames:
            raise SamplerError("At least one FrameSignal is required.")
        ordered = sorted(frames, key=lambda f: f.timestamp_s)
        for i in range(1, len(ordered)):
            if ordered[i].timestamp_s == ordered[i - 1].timestamp_s:
                raise SamplerError(f"Duplicate timestamp_s: {ordered[i].timestamp_s}.")

        budget = self.config.max_frame_budget
        if budget < self.config.min_frames:
            raise SamplerError("Token budget cannot accommodate even min_frames.")

        deltas: List[float] = [0.0]
        is_cut: List[bool] = [True]  # Anchor opening frame
        for i in range(1, len(ordered)):
            d = _frame_delta(ordered[i - 1], ordered[i])
            deltas.append(d)
            is_cut.append(d >= self.config.scene_cut_threshold)

        min_dt = self.config.min_interval_s
        selected_indices: Dict[int, str] = {}

        def _respects_fps(idx: int) -> bool:
            ts = ordered[idx].timestamp_s
            return all(abs(ts - ordered[s].timestamp_s) >= min_dt - 1e-9 for s in selected_indices)

        # Phase 1: Anchor opening frame, then prioritize hard scene cuts ranked by visual delta descending
        selected_indices[0] = "opening_anchor"
        cut_candidates = sorted(
            [i for i in range(1, len(ordered)) if is_cut[i]],
            key=lambda i: (-deltas[i], i),
        )
        for idx in cut_candidates:
            if len(selected_indices) >= budget:
                break
            if _respects_fps(idx):
                selected_indices[idx] = "scene_cut"

        # Phase 2: Fill remaining budget balancing temporal gap coverage and motion delta
        duration = max(1e-6, ordered[-1].timestamp_s - ordered[0].timestamp_s)
        while len(selected_indices) < budget:
            best_idx: Optional[int] = None
            best_score = -1.0
            for idx in range(len(ordered)):
                if idx in selected_indices or not _respects_fps(idx):
                    continue
                nearest_gap = min(
                    abs(ordered[idx].timestamp_s - ordered[s].timestamp_s)
                    for s in selected_indices
                ) if selected_indices else duration
                gap_norm = nearest_gap / duration
                score = 0.55 * deltas[idx] + 0.45 * gap_norm
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx is None:
                break
            selected_indices[best_idx] = "salience_gap_fill"

        chosen = [
            SelectedFrame(
                timestamp_s=ordered[idx].timestamp_s,
                frame_index=idx,
                visual_delta=deltas[idx],
                is_scene_cut=is_cut[idx],
                selection_reason=selected_indices[idx],
            )
            for idx in sorted(selected_indices)
        ]
        scene_cuts_detected = sum(1 for flag in is_cut[1:] if flag)
        scene_cuts_covered = sum(1 for f in chosen if f.frame_index > 0 and f.is_scene_cut)

        return SamplingPlan(
            total_candidates=len(ordered),
            selected_count=len(chosen),
            tokens_used=len(chosen) * self.config.tokens_per_frame,
            max_tokens=self.config.max_tokens,
            scene_cuts_detected=scene_cuts_detected,
            scene_cuts_covered=scene_cuts_covered,
            selected_frames=tuple(chosen),
        )
