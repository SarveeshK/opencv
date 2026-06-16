import pyrealsense2 as rs
import numpy as np
import cv2

points = []
depth_intrinsics = None

# Start RealSense pipeline
pipeline = rs.pipeline()

config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

pipeline.start(config)

def mouse_callback(event, x, y, flags, param):
    global points

    if event == cv2.EVENT_LBUTTONDOWN:

        points.append((x, y))

        if len(points) > 2:
            points = [points[-1]]

cv2.namedWindow("D456 Distance Measurement")
cv2.setMouseCallback(
    "D456 Distance Measurement",
    mouse_callback
)

try:
    while True:

        frames = pipeline.wait_for_frames()

        depth_frame = frames.get_depth_frame()
        depth_intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        color_frame = frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())

        # Center pixel
        h, w, _ = color_image.shape
        cx = w // 2
        cy = h // 2

        # Distance in meters
        depth_values = []

        for y in range(cy - 20, cy + 20):
            for x in range(cx - 20, cx + 20):

                if x < 0 or y < 0:
                    continue

                d = depth_frame.get_distance(x, y)

                if d > 0:
                    depth_values.append(d)

        if len(depth_values) > 0:
            distance = np.median(depth_values)
            distance_cm = distance * 100
        else:
            distance = 0
            distance_cm = 0

        if distance == 0:
            text = "NO DEPTH"
        else:
            text = f"Distance: {distance_cm:.1f} cm"
        
        # Draw center point
        cv2.circle(color_image, (cx, cy), 5, (0, 0, 255), -1)

        cv2.rectangle(
            color_image,
            (cx - 20, cy - 20),
            (cx + 20, cy + 20),
            (0, 255, 0),
            2
        )

        # Show distance
        cv2.putText(
            color_image,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        for p in points:
            cv2.circle(color_image, p, 6, (255,0,0), -1)

            if len(points) == 2:

                x1, y1 = points[0]
                x2, y2 = points[1]

                d1 = depth_frame.get_distance(x1, y1)
                d2 = depth_frame.get_distance(x2, y2)

                if d1 > 0 and d2 > 0:

                    p1 = rs.rs2_deproject_pixel_to_point(
                        depth_intrinsics,
                        [x1, y1],
                        d1
                    )

                    p2 = rs.rs2_deproject_pixel_to_point(
                        depth_intrinsics,
                        [x2, y2],
                        d2
                    )

                    print("Top depth:", d1)
                    print("Bottom depth:", d2)

                    size_cm = (
                        np.linalg.norm(
                            np.array(p1) - np.array(p2)
                        ) * 100
                    )

                    cv2.line(
                        color_image,
                        points[0],
                        points[1],
                        (0,255,255),
                        2
                    )

                    cv2.putText(
                        color_image,
                        f"Height: {size_cm:.1f} cm",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,255),
                        2
                    )

        cv2.imshow("D456 Distance Measurement", color_image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()