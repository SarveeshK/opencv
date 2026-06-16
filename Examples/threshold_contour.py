import cv2

img = cv2.imread("test.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(gray,127,255,cv2.THRESH_BINARY_INV)

contours, hierarchy = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

print("Contours:", len(contours))

for contour in contours:

    area = cv2.contourArea(contour)

    if area > 1000:

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(img,(x, y),(x+w, y+h),(0,255,0),2)

cv2.imshow("Threshold", thresh)
cv2.imshow("Bounding Box", img)

cv2.waitKey(0)
cv2.destroyAllWindows()