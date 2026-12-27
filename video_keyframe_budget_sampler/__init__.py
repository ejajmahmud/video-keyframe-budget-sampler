"""Budget-constrained video keyframe sampler with scene-cut anchoring and FPS caps."""
from .core import (
    FrameSignal,
    SamplerConfig,
    SamplerError,
    SamplingPlan,
    SelectedFrame,
    VideoKeyframeSampler,
    frame_from_luma_grid,
)

__version__ = "0.1.0"
__all__ = [
    "FrameSignal",
    "SamplerConfig",
    "SamplerError",
    "SamplingPlan",
    "SelectedFrame",
    "VideoKeyframeSampler",
    "frame_from_luma_grid",
]
