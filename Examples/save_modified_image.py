import cv2

img = cv2.imread("test.jpg")

gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

cv2.imwrite("gray_image.jpg",gray)

print("Saved Successfully")