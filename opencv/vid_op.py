# Video operations using opencv
import cv2
import numpy as np
import random

cp = cv2.VideoCapture(0)

while True:
    ret, frame = cp.read()
    cv2.imshow('frame', frame)
    if cv2.waitKey(1) == ord('s'):
        break

cp.release()
cv2.destroyAllWindows()

