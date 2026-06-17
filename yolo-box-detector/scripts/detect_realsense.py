import cv2
import numpy as np
import torch
import pyrealsense2 as rs
from ultralytics import YOLO

# -----------------------------
# Load YOLO Model
# -----------------------------
model = YOLO("yolov8n.pt")


def compute_robust_distance_cm(depth_frame, x1, y1, x2, y2, depth_width, depth_height):
    sample_xs = np.linspace(x1, x2, 5, dtype=int)
    sample_ys = np.linspace((y1 + y2) // 2, y2, 5, dtype=int)

    sample_depths = []

    for sample_y in sample_ys:
        for sample_x in sample_xs:
            local_depths = []

            for yy in range(sample_y - 1, sample_y + 2):
                for xx in range(sample_x - 1, sample_x + 2):
                    if xx < 0 or xx >= depth_width:
                        continue

                    if yy < 0 or yy >= depth_height:
                        continue

                    depth_value = depth_frame.get_distance(xx, yy)

                    if depth_value > 0:
                        local_depths.append(depth_value)
import cv2
import numpy as np
import torch
import pyrealsense2 as rs
from ultralytics import YOLO


MODEL_PATH = "yolov8n.pt"
COLOR_WIDTH = 640
COLOR_HEIGHT = 480
SAFE_DISTANCE_CM = 50.0
CONFIDENCE_THRESHOLD = 0.60
CORRIDOR_WIDTH = 400
CORRIDOR_MIN_OVERLAP = 40
CORRIDOR_OVERLAP_RATIO = 0.50
MIN_VALID_DEPTH_SAMPLES = 4
SMOOTHING_ALPHA = 0.35
NAVIGATION_CLASSES = {
    "person",
    "chair",
    "bottle",
    "cup",
    "cell phone",
    "laptop",
    "backpack",
}


def compute_robust_distance_cm(depth_frame, x1, y1, x2, y2, depth_width, depth_height):
    sample_xs = np.linspace(x1, x2, 5, dtype=int)
    sample_ys = np.linspace((y1 + y2) // 2, y2, 5, dtype=int)

    sample_depths = []

    for sample_y in sample_ys:
        for sample_x in sample_xs:
            local_depths = []

            for yy in range(sample_y - 1, sample_y + 2):
                for xx in range(sample_x - 1, sample_x + 2):
                    if xx < 0 or xx >= depth_width:
                        continue

                    if yy < 0 or yy >= depth_height:
                        continue

                    depth_value = depth_frame.get_distance(xx, yy)

                    if depth_value > 0:
                        local_depths.append(depth_value)

            if local_depths:
                sample_depths.append(float(np.median(local_depths)))

    if not sample_depths:
        return 0.0, 0

    return float(np.percentile(sample_depths, 10) * 100), len(sample_depths)


def corridor_overlap_pixels(box_left, box_right, corridor_left, corridor_right):
    overlap = min(box_right, corridor_right) - max(box_left, corridor_left)
    return max(0, overlap)


model = YOLO(MODEL_PATH)

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, COLOR_WIDTH, COLOR_HEIGHT, rs.format.z16, 30)

pipeline.start(config)
print("RealSense Started!")

smoothed_nearest_distance_cm = None
smoothed_nearest_class = None

try:
    while True:
        frames = pipeline.wait_for_frames()

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        color = np.asanyarray(color_frame.get_data())
        depth = np.asanyarray(depth_frame.get_data())
        depth_height, depth_width = depth.shape

        with torch.inference_mode():
            results = model(color, verbose=False)

        result = results[0]
        image_width = color.shape[1]
        image_height = color.shape[0]

        corridor_left = (image_width - CORRIDOR_WIDTH) // 2
        corridor_right = corridor_left + CORRIDOR_WIDTH

        detections = []

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            confidence = float(box.conf[0])
            if confidence < CONFIDENCE_THRESHOLD:
                continue

            class_id = int(box.cls[0])
            class_name = result.names[class_id]

            if class_name not in NAVIGATION_CLASSES:
                continue

            width = x2 - x1
            height = y2 - y1
            size = max(width, height)

            cx_box = (x1 + x2) // 2
            cy_box = (y1 + y2) // 2

            x1 = cx_box - size // 2
            y1 = cy_box - size // 2
            x2 = cx_box + size // 2
            y2 = cy_box + size // 2

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image_width - 1, x2)
            y2 = min(image_height - 1, y2)

            cx = (x1 + x2) // 2
            cy = y2 - 10
            cx = max(0, min(cx, depth_width - 1))
            cy = max(0, min(cy, depth_height - 1))

            distance_cm, valid_depth_count = compute_robust_distance_cm(
                depth_frame,
                x1,
                y1,
                x2,
                y2,
                depth_width,
                depth_height,
            )

            overlap = corridor_overlap_pixels(x1, x2, corridor_left, corridor_right)
            object_width = max(1, x2 - x1)
            required_overlap = max(CORRIDOR_MIN_OVERLAP, int(object_width * CORRIDOR_OVERLAP_RATIO))
            inside_path = overlap >= required_overlap

            detections.append(
                {
                    "class_name": class_name,
                    "confidence": confidence,
                    "distance_cm": distance_cm,
                    "valid_depth_count": valid_depth_count,
                    "inside_path": inside_path,
                    "overlap": overlap,
                    "box": (x1, y1, x2, y2),
                    "center": (cx, cy),
                }
            )

        corridor_candidates = [
            detection
            for detection in detections
            if detection["inside_path"]
            and detection["distance_cm"] > 0
            and detection["valid_depth_count"] >= MIN_VALID_DEPTH_SAMPLES
        ]

        nearest_obstacle = None
        if corridor_candidates:
            nearest_obstacle = min(corridor_candidates, key=lambda detection: detection["distance_cm"])

        if nearest_obstacle is None:
            smoothed_nearest_distance_cm = None
            smoothed_nearest_class = None
            obstacle_detected = False
        else:
            if smoothed_nearest_class == nearest_obstacle["class_name"] and smoothed_nearest_distance_cm is not None:
                smoothed_nearest_distance_cm = (
                    SMOOTHING_ALPHA * nearest_obstacle["distance_cm"]
                    + (1.0 - SMOOTHING_ALPHA) * smoothed_nearest_distance_cm
                )
            else:
                smoothed_nearest_distance_cm = nearest_obstacle["distance_cm"]

            smoothed_nearest_class = nearest_obstacle["class_name"]
            obstacle_detected = smoothed_nearest_distance_cm < SAFE_DISTANCE_CM

        print("================================")
        if nearest_obstacle is None:
            print("Nearest corridor obstacle: none")
        else:
            print(f"Nearest corridor obstacle: {nearest_obstacle['class_name']}")
            print(f"Raw distance              : {nearest_obstacle['distance_cm']:.2f} cm")
            print(f"Smoothed distance         : {smoothed_nearest_distance_cm:.2f} cm")
            print(f"Decision threshold        : {SAFE_DISTANCE_CM:.2f} cm")

        cv2.rectangle(
            color,
            (corridor_left, 0),
            (corridor_right, image_height),
            (255, 0, 0),
            3,
        )

        for detection in detections:
            x1, y1, x2, y2 = detection["box"]
            cx, cy = detection["center"]

            is_nearest = nearest_obstacle is not None and detection is nearest_obstacle
            box_color = (0, 0, 255) if is_nearest else (0, 255, 0)

            cv2.rectangle(color, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(color, (cx, cy), 5, box_color, -1)
            cv2.putText(
                color,
                f"{detection['class_name']} {detection['confidence']:.2f} {detection['distance_cm']:.1f}cm",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                box_color,
                2,
            )

        panel_x = 20
        panel_y = 75
        panel_line_gap = 30
        panel_color = (255, 255, 255)

        if nearest_obstacle is None:
            nearest_label = "None"
            nearest_distance_text = "--"
        else:
            nearest_label = nearest_obstacle["class_name"]
            nearest_distance_text = f"{smoothed_nearest_distance_cm:.1f} cm"

        cv2.putText(
            color,
            "--------------------------",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            panel_color,
            1,
        )
        cv2.putText(
            color,
            f"Nearest : {nearest_label}",
            (panel_x, panel_y + panel_line_gap),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            panel_color,
            2,
        )
        cv2.putText(
            color,
            f"Distance : {nearest_distance_text}",
            (panel_x, panel_y + panel_line_gap * 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            panel_color,
            2,
        )
        cv2.putText(
            color,
            "--------------------------",
            (panel_x, panel_y + panel_line_gap * 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            panel_color,
            1,
        )

        if obstacle_detected:
            cv2.putText(
                color,
                "DON'T GO",
                (170, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                3,
            )
        else:
            cv2.putText(
                color,
                "GO",
                (260, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3,
            )

        cv2.imshow("YOLOv8 RealSense", color)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()