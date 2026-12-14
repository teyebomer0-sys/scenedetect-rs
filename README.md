# scenedetect-rs

Fast scene-cut detection for video — a zero-dependency Rust alternative to PySceneDetect.

Decoding is delegated to ffmpeg (piped raw grayscale frames); detection runs in pure
std Rust: per-frame histogram distance + mean absolute difference, thresholded with a
minimum scene length. No crates, no Python, no OpenCV — copy the binary and run.

## Why

PySceneDetect (Python/OpenCV) is the de-facto tool for shot-boundary detection, but
per-frame Python work is slow on long videos. scenedetect-rs processes a 40-second
720p clip in **0.94 s (≈42× realtime)** on a typical desktop — the bottleneck is
ffmpeg decoding, not detection. (Benchmark: `--benchmark` on a 40 s testsrc2 clip.)

## Usage

```
scenedetect-rs <input> [--threshold 0.35] [--min-frames 15] [--width 192] [--benchmark]
```

Output: one line per cut with timecode + score, then the scene table and stats.

Example (synthetic 4×5 s color segments):

```
cut at 00:05.000 (score 0.674)
cut at 00:10.000 (score 0.674)
cut at 00:15.000 (score 0.835)
scene 1: 00:00.000 -> 00:05.000 (5.0s)
...
frames=600 video=20.0s processed_in=0.38s realtime_x=52.8
cuts=3
```

## Build

Requires Rust (stable) and ffmpeg/ffprobe on PATH.

```
cargo build --release
```

On Windows, the GNU toolchain links self-contained (no Visual Studio needed):
`rustup toolchain install stable-x86_64-pc-windows-gnu` and make it default.

## Status

v0.1 — hard-cut detection works; gradual transitions, fade handling and a library
API are next. MIT licensed.
