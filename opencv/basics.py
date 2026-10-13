import cv2
import numpy as np 
import random

img = cv2.imread('ABC.jpg')

cv2.imshow('img',img)

cv2.waitKey(0)
cv2.imshow(img.shape, img)
cv2.destroyAllWindows()