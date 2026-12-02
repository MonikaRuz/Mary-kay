import cv2, numpy as np, sys, os
from PIL import Image
up="/root/.claude/uploads/3fe99d13-b4b7-5efe-87e9-29cdcc2287b4/"
files=["a6581594","647c85cd","e9535a24","35166783","2d1bf4f7","2933fc43","edbce053","54e06eeb","8cd19542","3369b5bb","37bc3363","90792040","198dc440","31511759"]
out=sys.argv[1]
for i,f in enumerate(files):
    img=cv2.imread(up+f+"-image.jpg")
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    s=hsv[:,:,1]
    m0=(s>55)
    med=np.median(s[m0])
    thr=max(55,0.7*med)
    if i==3: thr=40  # pale corner of this yellow card
    m=(s>thr)
    m=m.astype(np.uint8)*255
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((21,21),np.uint8))
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8))
    cnts,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    c=max(cnts,key=cv2.contourArea)
    mask=np.zeros_like(m); cv2.drawContours(mask,[c],-1,255,-1)
    mask=cv2.erode(mask,np.ones((3,3),np.uint8))
    mask=cv2.GaussianBlur(mask,(5,5),0)
    x,y,w,h=cv2.boundingRect(c)
    p=6
    x0,y0=max(0,x-p),max(0,y-p); x1,y1=min(img.shape[1],x+w+p),min(img.shape[0],y+h+p)
    rgba=cv2.cvtColor(img,cv2.COLOR_BGR2RGBA); rgba[:,:,3]=mask
    Image.fromarray(rgba[y0:y1,x0:x1]).save(f"{out}/card{i:02d}.png")
    print(i,f,int(thr),w,h)
