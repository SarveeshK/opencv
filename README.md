# OpenCV Projects

This repository is a practice workspace for computer vision and robotics experiments.

## What is in here

- `Examples/`: small OpenCV demos for image processing, contours, thresholds, and webcam experiments.
- `realsense/`: RealSense-based experiments for distance and obstacle detection.
- `yolo-box-detector/`: the main YOLO + RealSense detector project.

## Current work

The current development focus is the corridor-first obstacle detector in `yolo-box-detector/scripts/detect_realsense.py`.

That pipeline now does the following:

- runs YOLO on RealSense color frames,
- samples multiple depth points across each object,
- filters out invalid detections and non-navigation classes,
- checks corridor overlap,
- selects the nearest obstacle inside the corridor,
- smooths the displayed distance,
- shows GO / DON'T GO with nearest-object debug info.

## Why this version is better

The goal is to move from simple object detection toward navigation-style perception.

Instead of asking only:

- What object is this?
- How far is one pixel?

The script now asks:

- Is it inside my path?
- What is the nearest reliable obstacle?
- Should the robot move or stop?

## Improvements to practice next

1. Add hysteresis around the safe-distance threshold.
2. Tune the corridor width and overlap ratio for the robot size.
3. Improve distance smoothing across frames.
4. Make the navigation class list configurable.
5. Log detections and decisions for later testing.
6. Add FPS and confidence to the on-screen debug panel.
7. Compare median, minimum, and percentile depth strategies.
8. Test with more real-world scenes and measure false positives.

## Branch

Current development branch: `yolo-detector`
