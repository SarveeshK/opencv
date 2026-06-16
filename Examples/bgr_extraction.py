import cv2

img = cv2.imread("test.jpg")

b = img[200,200,0]
g = img[200,200,1]
r = img[200,200,2]

print("Blue :", b)
print("Green:", g)
print("Red  :", r)