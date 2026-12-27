"""Unit tests for video-keyframe-budget-sampler."""
import io
import json
import unittest
from contextlib import redirect_stdout

from video_keyframe_budget_sampler import (
    FrameSignal,
    SamplerConfig,
    SamplerError,
    VideoKeyframeSampler,
    frame_from_luma_grid,
)
from video_keyframe_budget_sampler.cli import main as cli_main


class TestVideoKeyframeBudgetSampler(unittest.TestCase):
    def test_covers_hard_scene_cuts_within_token_budget(self) -> None:
        frames = [
            FrameSignal(0.0, 0.2, (0.8, 0.2, 0.0, 0.0)),
            FrameSignal(1.0, 0.2, (0.79, 0.21, 0.0, 0.0)),
            FrameSignal(2.0, 0.9, (0.0, 0.0, 0.2, 0.8)),  # Scene cut
            FrameSignal(3.0, 0.9, (0.0, 0.0, 0.21, 0.79)),
        ]
        plan = VideoKeyframeSampler(SamplerConfig(max_tokens=516, tokens_per_frame=258, max_fps=1.0)).sample(frames)
        self.assertEqual(plan.selected_count, 2)
        self.assertEqual(plan.scene_cuts_covered, 1)
        self.assertEqual([f.timestamp_s for f in plan.selected_frames], [0.0, 2.0])

    def test_enforces_max_fps_spacing(self) -> None:
        frames = [
            FrameSignal(0.0, 0.1, (0.9, 0.1)),
            FrameSignal(0.2, 0.9, (0.1, 0.9)),  # Too close to 0.0 for max_fps=1.0
            FrameSignal(1.2, 0.9, (0.1, 0.9)),
        ]
        plan = VideoKeyframeSampler(SamplerConfig(max_tokens=2000, tokens_per_frame=200, max_fps=1.0)).sample(frames)
        ts = [f.timestamp_s for f in plan.selected_frames]
        for i in range(1, len(ts)):
            self.assertGreaterEqual(ts[i] - ts[i - 1], 1.0 - 1e-6)

    def test_fills_temporal_gaps_when_budget_allows(self) -> None:
        frames = [FrameSignal(float(i), 0.5, (0.5, 0.5)) for i in range(6)]
        plan = VideoKeyframeSampler(SamplerConfig(max_tokens=750, tokens_per_frame=250, max_fps=2.0)).sample(frames)
        self.assertEqual(plan.selected_count, 3)
        self.assertEqual(plan.tokens_used, 750)

    def test_frame_from_luma_grid_builds_valid_histogram(self) -> None:
        f = frame_from_luma_grid(1.5, [0, 32, 200, 255], bins=4)
        self.assertAlmostEqual(sum(f.histogram), 1.0)
        self.assertGreater(f.luma_mean, 0.4)

    def test_error_handling_for_duplicates_and_insufficient_budget(self) -> None:
        with self.assertRaises(SamplerError):
            SamplerConfig(max_fps=0.0)
        with self.assertRaises(SamplerError):
            VideoKeyframeSampler(SamplerConfig(max_tokens=100, tokens_per_frame=258)).sample(
                [FrameSignal(0.0, 0.5, (0.5, 0.5))]
            )
        with self.assertRaises(SamplerError):
            VideoKeyframeSampler().sample(
                [FrameSignal(1.0, 0.5, (0.5, 0.5)), FrameSignal(1.0, 0.6, (0.4, 0.6))]
            )

    def test_cli_demo_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertEqual(data["plan"]["scene_cuts_covered"], 2)


if __name__ == "__main__":
    unittest.main()
