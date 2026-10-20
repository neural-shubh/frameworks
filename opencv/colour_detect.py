import cv2
import random
import numpy as np

cp = cv2.VideoCapture(0)

ranges = [
    ((90, 50, 50),   (130, 255, 255)),   # blue
    ((50, 50, 50),   (70, 255, 255)),    # green
    ((20, 100, 100), (40, 255, 255)),    # yellow
    ((0, 120, 70),   (10, 255, 255)),    # red (low end)
    ((170, 120, 70), (180, 255, 255)),   # red (high end)
]

while True:
    ret, frame = cp.read()
    if not ret:
        break
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, lo, hi)

    result = cv2.bitwise_and(frame, frame, mask=mask)
    cv2.imshow('frame', result)
    if cv2.waitKey(1) == ord('f'):
        break

cp.release()
cv2.destroyAllWindows()