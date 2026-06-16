import cv2
import numpy as np
import pyrealsense2 as rs
import glob
import time

# --------------------------------
# Settings
# --------------------------------
MIN_GOOD_MATCHES = 12
MIN_INLIERS = 8
MIN_AREA = 2000
DETECTION_SCORE = 8

# --------------------------------
# RealSense
# --------------------------------
pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.color,
    640,
    480,
    rs.format.bgr8,
    30
)

config.enable_stream(
    rs.stream.depth,
    640,
    480,
    rs.format.z16,
    30
)

pipeline.start(config)

# --------------------------------
# SIFT
# --------------------------------
sift = cv2.SIFT_create(
    nfeatures=500
)

# --------------------------------
# FLANN
# --------------------------------
FLANN_INDEX_KDTREE = 1

index_params = dict(
    algorithm=FLANN_INDEX_KDTREE,
    trees=5
)

search_params = dict(
    checks=20
)

flann = cv2.FlannBasedMatcher(
    index_params,
    search_params
)

# --------------------------------
# Load Templates
# --------------------------------
templates = []

for file in glob.glob("templates/*.jpeg"):

    img = cv2.imread(file, 0)

    if img is None:
        continue

    kp, des = sift.detectAndCompute(
        img,
        None
    )

    if des is None:
        continue

    templates.append({
        "kp": kp,
        "des": des,
        "h": img.shape[0],
        "w": img.shape[1]
    })

print("Templates Loaded:", len(templates))

# --------------------------------
# Main Loop
# --------------------------------
frame_count = 0

last_detection_time = 0
PERSIST_TIME = 5.0

last_distance = 0

last_polygon = None
last_center = None

try:

    while True:

        frames = pipeline.wait_for_frames()

        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        color = np.asanyarray(
            color_frame.get_data()
        )

        frame_count += 1

        # Process every 2nd frame
       # if frame_count % 2 != 0:

          #  cv2.imshow(
         #       "Object Distance Detector",
        #     )

         #   if cv2.waitKey(1) & 0xFF == ord('q'):
        #        break

       #     continue

        gray = cv2.cvtColor(
            color,
            cv2.COLOR_BGR2GRAY
        )

        kp_frame, des_frame = sift.detectAndCompute(
            gray,
            None
        )

        best_score = 0
        best_center = None
        best_polygon = None

        if des_frame is not None:

            for temp in templates:

                try:

                    matches = flann.knnMatch(
                        temp["des"],
                        des_frame,
                        k=2
                    )

                except:
                    continue

                good = []

                for pair in matches:

                    if len(pair) != 2:
                        continue

                    m, n = pair

                    if m.distance < 0.75 * n.distance:
                        good.append(m)

                if len(good) < MIN_GOOD_MATCHES:
                    continue

                src_pts = np.float32([
                    temp["kp"][m.queryIdx].pt
                    for m in good
                ]).reshape(-1, 1, 2)

                dst_pts = np.float32([
                    kp_frame[m.trainIdx].pt
                    for m in good
                ]).reshape(-1, 1, 2)

                try:

                    H, mask = cv2.findHomography(
                        src_pts,
                        dst_pts,
                        cv2.RANSAC,
                        5.0
                    )

                except:
                    continue

                if H is None or mask is None:
                    continue

                inliers = int(mask.sum())

                if inliers < MIN_INLIERS:
                    continue

                h = temp["h"]
                w = temp["w"]

                corners = np.float32([
                    [0, 0],
                    [0, h],
                    [w, h],
                    [w, 0]
                ]).reshape(-1, 1, 2)

                try:

                    projected = cv2.perspectiveTransform(
                        corners,
                        H
                    )

                except:
                    continue

                area = cv2.contourArea(
                    projected.astype(np.float32)
                )

                if area < MIN_AREA:
                    continue

                if inliers > best_score:

                    center = np.mean(
                        projected.reshape(4, 2),
                        axis=0
                    )

                    cx = int(center[0])
                    cy = int(center[1])

                    cx = max(
                        0,
                        min(cx, 639)
                    )

                    cy = max(
                        0,
                        min(cy, 479)
                    )

                    best_score = inliers
                    best_center = (cx, cy)
                    best_polygon = np.int32(projected)

                    last_polygon = best_polygon
                    last_center = best_center

                    print("Current score:", best_score)
                    
        # --------------------------------
        # Detection
        # --------------------------------
        if best_score >= DETECTION_SCORE and best_center:

            last_detection_time = time.time()

            cx, cy = best_center

            depths = []

            for yy in range(cy - 3, cy + 4):

                for xx in range(cx - 3, cx + 4):

                    if xx < 0 or xx >= 640:
                        continue

                    if yy < 0 or yy >= 480:
                        continue

                    try:

                        d = depth_frame.get_distance(
                            xx,
                            yy
                        )

                        if d > 0:
                            depths.append(d)

                    except:
                        pass
            
            if len(depths) > 0:

                new_distance = np.median(depths) * 100

                if last_distance == 0:
                    last_distance = new_distance
                else:
                    last_distance = (
                        0.8 * last_distance +
                        0.2 * new_distance
                    )

                distance_cm = last_distance

                cv2.polylines(
                    color,
                    [best_polygon],
                    True,
                    (0, 255, 0),
                    3
                )

                cv2.circle(
                    color,
                    (cx, cy),
                    8,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    color,
                    "BOX DETECTED",
                    (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    color,
                    f"Distance: {distance_cm:.1f} cm",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    color,
                    f"Inliers: {best_score}",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        elif (time.time() - last_detection_time < PERSIST_TIME and last_polygon is not None):

                cv2.polylines(
                    color,
                    [last_polygon],
                    True,
                    (0,255,0),
                    3
                )

                cv2.circle(
                    color,
                    last_center,
                    8,
                    (0,0,255),
                    -1
                )
            
                cv2.putText(
                    color,
                    "BOX DETECTED",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2
                )
        
        else:

            cv2.putText(
                color,
                "NO OBJECT DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "Object Distance Detector",
            color
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    pipeline.stop()
    cv2.destroyAllWindows()