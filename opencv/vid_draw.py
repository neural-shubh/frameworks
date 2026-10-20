import cv2
import random
import numpy as np

cp = cv2.VideoCapture(0)

while True:
    ret, frame = cp.read()
    wt = int(cp.get(3))
    ht = int(cp.get(4))

    img = cv2.line(frame, (0,0), (wt,ht), (255,0,0), 10)
    img = cv2.line(img, (0,ht), (wt,0), (0,255,0), 5)
    img = cv2.rectangle(img, (100,100), (200,200), (128,128,128), 5)
    img = cv2.circle(img, (300,300), 60,(0,0,255), -1)
    font = cv2.FONT_ITALIC
    img = cv2.putText(img, 'zehahaha',(10,ht-10), font, 2, (0,0,0), 5, cv2.LINE_AA)

    cv2.imshow('frame', frame)

    if cv2.waitKey(1) == ord('f'):
        break

cp.release()
cv2.destroyAllWindows()