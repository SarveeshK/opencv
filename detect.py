import cv2
import numpy as np
import joblib

# -------------------------
# Load Model
# -------------------------

model = joblib.load("object_model.pkl")

IMG_SIZE = 64

# -------------------------
# Camera
# -------------------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    h, w, _ = frame.shape

    x1 = w // 4
    y1 = h // 4
    x2 = 3 * w // 4
    y2 = 3 * h // 4

    roi = frame[y1:y2, x1:x2]

    roi_resized = cv2.resize(
        roi,
        (IMG_SIZE, IMG_SIZE)
    )

    feature = roi_resized.flatten()

    prediction = model.predict(
        [feature]
    )[0]

    if prediction == 1:

        text = "OBJECT DETECTED"
        color = (0, 255, 0)

    else:

        text = "NO OBJECT"
        color = (0, 0, 255)

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        frame,
        text,
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow(
        "Object Detector",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()