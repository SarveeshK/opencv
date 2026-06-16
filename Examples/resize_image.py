import cv2

img = cv2.imread("test.jpg")

resized = cv2.resize(img,(640,480))

cv2.imshow("Original",img)
cv2.imshow("Resized",resized)

cv2.waitKey(0)
cv2.destroyAllWindows()