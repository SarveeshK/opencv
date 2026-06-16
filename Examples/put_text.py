import cv2

img = cv2.imread("test.jpg")

cv2.putText(img,"Obstacle",(100,80),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

cv2.imshow("Text",img)

cv2.waitKey(0)
cv2.destroyAllWindows()