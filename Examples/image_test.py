import cv2

img = cv2.imread("test.jpg")

if img is None:
    print("Image not found!")
else:
    print("Image loaded successfully!")
    cv2.imshow("My Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()