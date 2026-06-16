import cv2
import os

# ORB
orb = cv2.ORB_create(1000)

# Load reference images
reference_descriptors = []

for file in os.listdir("dataset/object"):
    img = cv2.imread(f"dataset/object/{file}")

    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, des = orb.detectAndCompute(gray, None)

    if des is not None:
        reference_descriptors.append(des)

print("Loaded:", len(reference_descriptors), "reference images")

# Matcher
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# Camera
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # Smaller center ROI
    x1 = w // 3
    y1 = h // 3
    x2 = 2 * w // 3
    y2 = 2 * h // 3

    roi = frame[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    _, des_live = orb.detectAndCompute(gray, None)

    best_matches = 0

    if des_live is not None:

        for ref_des in reference_descriptors:

            matches = bf.match(des_live, ref_des)

            good_matches = [
                m for m in matches
                if m.distance < 50
            ]

            best_matches = max(
                best_matches,
                len(good_matches)
            )

    detected = best_matches > 15

    color = (0, 255, 0) if detected else (0, 0, 255)
    text = "OBJECT DETECTED" if detected else "NO OBJECT"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cv2.putText(
        frame,
        text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Matches: {best_matches}",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.imshow("Object Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()