# YOLO + RealSense Obstacle Detector

This project combines YOLO object detection with Intel RealSense depth data to build a simple corridor-based obstacle avoidance demo.

## What the current pipeline does

- Reads color and depth frames from the RealSense camera.
- Runs YOLOv8 on the color image.
- Filters detections to a small navigation-focused class list.
- Samples multiple depth points across the lower half of each detected object.
- Keeps only valid depth readings and computes a robust distance estimate.
- Checks whether the object overlaps the robot corridor.
- Selects the nearest valid obstacle inside the corridor.
- Displays a blue corridor overlay, the nearest object, the smoothed distance, and a GO / DON'T GO status.

## Why this approach is useful

This is more than just object detection. It is a basic robotics perception pipeline:

- YOLO tells us what is in the scene.
- RealSense tells us how far it is.
- Corridor logic tells us whether it matters to the robot.
- The nearest obstacle decides the action.

## Practical improvements to practice next

These are the next good engineering steps to learn and implement:

1. Add hysteresis around the safe distance threshold so the decision does not flicker near 50 cm.
2. Tune the corridor overlap ratio for different robot widths.
3. Add a stronger temporal filter for distance smoothing.
4. Replace the fixed navigation class list with a configurable settings file.
5. Log obstacle decisions to a file for later debugging and testing.
6. Draw a small status panel with FPS, nearest class, distance, and confidence.
7. Test with more real-world scenes and measure false positives / false negatives.
8. Add a robot-centric region of interest instead of relying only on object boxes.

## Practice goal

The goal of this project is to practice turning raw detection output into a usable navigation decision.

The useful question is not just:

- What object is this?

It is:

- Is it inside my path?
- How close is the nearest real obstacle?
- Should the robot move or stop?

## Branch

Current development branch: `yolo-detector`
