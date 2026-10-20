import cv2, random
import numpy as np

img = cv2.imread('ABC.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img = cv2.resize(img,(0,0), fx=0.75, fy=0.75)

cor = cv2.goodFeaturesToTrack(gray, 100, 0.1,10)
cor = np.int32(cor)

for co in cor:
    x,y = co.ravel()
    cv2.circle(img,(x,y),5 ,(255,0,0), -1)


for i in range(len(cor)):
    for j in range(i+1,len(cor)):
        cor1 = tuple(cor[1][0])
        cor2 = tuple(cor[j][0])
        col = map(lambda x:int(x) ,np.random.randint(0, 255, size=3))
        cv2.line(img,cor1,cor2,(), 1)

cv2.imshow('img', img)
cv2.waitKey(0)
cv2.destroyAllWindows()