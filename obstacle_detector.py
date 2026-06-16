import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    roi = frame[200:720, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY_INV
    )

    kernel = np.ones((9, 9), np.uint8)

    dilated = cv2.dilate(
        thresh,
        kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        dilated,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    largest_area = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area > largest_area:
            largest_area = area

    if largest_area > 100000:

        text = "DON'T GO"
        color = (0, 0, 255)

    else:

        text = "GO"
        color = (0, 255, 0)

    cv2.putText(
        frame,
        text,
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Area: {int(largest_area)}",
        (50, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.line(
        frame,
        (0, 250),
        (frame.shape[1], 250),
        (0, 255, 255),
        2
    )

    cv2.imshow("Camera", frame)
    cv2.imshow("Threshold", dilated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()