# Object detection
img = cv2.imread('img/download.jpg')
template = cv2.imread('img/tyre.jpg')
# img = cv2.resize(img, (300, 300))
# template = cv2.resize(template, (300, 300))
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
ht,wd = template.shape
# res = cv2.matchTemplate(img,template,cv2.TM_CCOEFF)

methods = [cv2.TM_CCOEFF, cv2.TM_SQDIFF, cv2.TM_CCOEFF_NORMED, cv2.TM_CCORR,
           cv2.TM_SQDIFF_NORMED, cv2.TM_CCORR_NORMED, cv2.TM_SQDIFF_NORMED]


for method in methods:
    img2 = img.copy()

    res = cv2.matchTemplate(img2,template,method)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    if method in [cv2.TM_SQDIFF,cv2.TM_SQDIFF_NORMED]:
        location = min_loc
    else:
        location = max_loc

    br = (location[0]+wd, location[1]+ht)
    cv2.rectangle(img2,location,br,(255,0,0),5)
    cv2.imshow('img', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()