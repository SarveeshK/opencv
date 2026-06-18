import cv2
import numpy as np
import torch
import pyrealsense2 as rs
from ultralytics import YOLO


MODEL_PATH = "yolov8n.pt"
COLOR_WIDTH = 640
COLOR_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.60


def compute_robust_distance_cm(depth_frame, x1, y1, x2, y2, depth_width, depth_height):
    x1 = max(0, min(x1, depth_width - 1))
    y1 = max(0, min(y1, depth_height - 1))
    x2 = max(0, min(x2, depth_width - 1))
    y2 = max(0, min(y2, depth_height - 1))

    if x2 <= x1 or y2 <= y1:
        return 0.0, 0

    sample_xs = np.linspace(x1, x2, 5, dtype=int)
    sample_ys = np.linspace(y1, y2, 5, dtype=int)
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

    return float(np.median(sample_depths) * 100.0), len(sample_depths)


def estimate_real_world_size_cm(x1, y1, x2, y2, distance_cm, intrinsics):
    if distance_cm <= 0:
        return 0.0, 0.0

    distance_m = distance_cm / 100.0
    pixel_width = max(1, x2 - x1)
    pixel_height = max(1, y2 - y1)

    width_cm = pixel_width * distance_m / intrinsics.fx * 100.0
    height_cm = pixel_height * distance_m / intrinsics.fy * 100.0
    return float(width_cm), float(height_cm)


def format_cm(value):
    return "N/A" if value <= 0 else f"{value:.1f} cm"


model = YOLO(MODEL_PATH)

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, COLOR_WIDTH, COLOR_HEIGHT, rs.format.z16, 30)

align = rs.align(rs.stream.color)

pipeline.start(config)
print("RealSense Started!")

try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        color = np.asanyarray(color_frame.get_data())
        depth_intrinsics = color_frame.profile.as_video_stream_profile().intrinsics
        depth_height, depth_width = color.shape[:2]

        with torch.inference_mode():
            results = model(color, verbose=False)

        result = results[0]
        print("================================")

        for box in result.boxes:
            confidence = float(box.conf[0])
            if confidence < CONFIDENCE_THRESHOLD:
                continue

            class_id = int(box.cls[0])
            class_name = result.names[class_id]

            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            if x2 <= x1 or y2 <= y1:
                continue

            distance_cm, valid_depth_count = compute_robust_distance_cm(
                depth_frame,
                x1,
                y1,
                x2,
                y2,
                depth_width,
                depth_height,
            )

            width_cm, height_cm = estimate_real_world_size_cm(
                x1,
                y1,
                x2,
                y2,
                distance_cm,
                depth_intrinsics,
            )

            print(
                f"{class_name}: conf={confidence:.2f}, "
                f"distance={format_cm(distance_cm)}, "
                f"width={format_cm(width_cm)}, height={format_cm(height_cm)}, "
                f"samples={valid_depth_count}"
            )

            box_color = (0, 255, 0)
            cv2.rectangle(color, (x1, y1), (x2, y2), box_color, 2)

            label_y1 = max(20, y1 - 28)
            label_y2 = max(40, y1 - 8)

            cv2.putText(
                color,
                f"{class_name} {confidence:.2f}",
                (x1, label_y1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2,
            )
            cv2.putText(
                color,
                f"D:{format_cm(distance_cm)} W:{format_cm(width_cm)} H:{format_cm(height_cm)}",
                (x1, label_y2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2,
            )

        cv2.imshow("YOLOv8 RealSense Measurements", color)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()