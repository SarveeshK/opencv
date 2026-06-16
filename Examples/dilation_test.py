import cv2
import numpy as np

img = cv2.imread("test.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(
    gray,
    127,
    255,
    cv2.THRESH_BINARY_INV
)

kernel = np.ones((5,5), np.uint8)

dilated = cv2.dilate(
    thresh,
    kernel,
    iterations=1
)

cv2.imshow("Threshold", thresh)
cv2.imshow("Dilated", dilated)

cv2.waitKey(0)
cv2.destroyAllWindows()