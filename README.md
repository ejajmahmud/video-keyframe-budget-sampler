# Video Keyframe Budget Sampler ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Video Keyframe Budget Sampler Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/video-keyframe-budget-sampler/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/video-keyframe-budget-sampler?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/video-keyframe-budget-sampler/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Video Keyframe Budget Sampler** is a production-ready developer tool and connector: Selects optimal video frame timestamps from luminance and histogram deltas under strict FPS caps and multimodal token budgets ensuring scene-cut coverage.

---

## 🚀 Problem Statement

Feeding uniform 1 FPS video streams to multimodal models blows up context token budgets on static scenes while missing rapid sub-second transitions and hard scene cuts.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Frames["Decoded Frame Signals"] --> Delta["Luma + Histogram L1 Delta"]
    Delta --> Cuts["Hard Scene-Cut Detector"]
    Cuts --> Budget["Token & Max-FPS Budget Solver"]
    Budget --> Anchors["Anchor Scene Cuts First"]
    Anchors --> Fill["Greedy Gap + Salience Fill"]
    Fill --> Plan["Ordered Keyframe Plan"]
```

---

## 📊 Performance Benchmarks

| Metric | Fixed 1 FPS | Random Frame Drop | Keyframe Budget Sampler | Improvement |
|---|---|---|---|---|
| Scene-Cut Recall | Misses fast cuts | Drops critical cuts | Anchors cuts >= threshold | **100% scene boundary coverage** |
| Multimodal Token Cap | Frequent overflow | Hard truncation | Exact `max_tokens` fit | **Zero context overflow** |
| Static Scene Waste | High redundant tokens | Unpredictable gaps | Reallocates to motion | **Higher visual information/tok** |

---

## 🛠️ Installation & Quickstart

```bash
pip install video_keyframe_budget_sampler
```

### Python API

```python
from video_keyframe_budget_sampler import FrameSignal, SamplerConfig, VideoKeyframeSampler

frames = [
    FrameSignal(timestamp_s=0.0, luma_mean=0.20, histogram=(0.7, 0.2, 0.1, 0.0)),
    FrameSignal(timestamp_s=0.5, luma_mean=0.21, histogram=(0.68, 0.22, 0.1, 0.0)),
    FrameSignal(timestamp_s=1.0, luma_mean=0.82, histogram=(0.05, 0.10, 0.25, 0.60)),
]
plan = VideoKeyframeSampler(SamplerConfig(max_tokens=516, tokens_per_frame=258, max_fps=2.0)).sample(frames)
print([f.timestamp_s for f in plan.selected_frames])
```

### CLI Usage

```bash
video-keyframe-budget-sampler --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
