"""CLI entrypoint for video-keyframe-budget-sampler."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import FrameSignal, SamplerConfig, SamplerError, VideoKeyframeSampler


def _run_demo() -> Dict[str, Any]:
    frames = [
        FrameSignal(0.0, 0.20, (0.70, 0.20, 0.10, 0.00)),
        FrameSignal(0.5, 0.21, (0.69, 0.21, 0.10, 0.00)),
        FrameSignal(1.0, 0.22, (0.68, 0.22, 0.10, 0.00)),
        FrameSignal(1.5, 0.85, (0.05, 0.05, 0.20, 0.70)),  # Scene cut 1
        FrameSignal(2.0, 0.84, (0.06, 0.06, 0.20, 0.68)),
        FrameSignal(2.5, 0.15, (0.80, 0.10, 0.05, 0.05)),  # Scene cut 2
        FrameSignal(3.0, 0.30, (0.50, 0.30, 0.15, 0.05)),
        FrameSignal(3.5, 0.31, (0.49, 0.30, 0.16, 0.05)),
    ]
    plan = VideoKeyframeSampler(SamplerConfig(max_tokens=1032, tokens_per_frame=258, max_fps=2.0)).sample(frames)
    return {"demo": True, "plan": plan.to_dict()}


def _run_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    cfg = SamplerConfig(**payload.get("config", {}))
    frames = [
        FrameSignal(float(f["timestamp_s"]), float(f["luma_mean"]), tuple(float(x) for x in f["histogram"]))
        for f in payload["frames"]
    ]
    return VideoKeyframeSampler(cfg).sample(frames).to_dict()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="video-keyframe-budget-sampler",
        description="Select optimal video keyframes under FPS caps and multimodal token budgets.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in multi-scene keyframe selection demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with config and frames")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        out = _run_demo()
    elif args.input:
        try:
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            out = _run_payload(payload)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, SamplerError) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
    else:
        parser.error("Provide --demo or --input <path>")
        return 2

    if args.json or args.demo or args.input:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
