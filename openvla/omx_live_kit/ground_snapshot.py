"""Camera/YOLO-HSV preprocessing test; no robot control, no inference weights changed."""
import argparse
import json
from pathlib import Path
import time

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO


def expanded(box,w,h):
    x1,y1,x2,y2=map(float,box)
    dx,dy=(x2-x1)*0.1,(y2-y1)*0.1
    return max(0,int(x1-dx)),max(0,int(y1-dy)),min(w,int(x2+dx)),min(h,int(y2+dy))


def hsv_box(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,np.array([0,80,70],np.uint8),np.array([12,255,255],np.uint8))
    mask |= cv2.inRange(hsv,np.array([168,80,70],np.uint8),np.array([179,255,255],np.uint8))
    kernel=np.ones((5,5),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contours=[c for c in contours if cv2.contourArea(c)>=250]
    if not contours:return None
    x,y,w,h=cv2.boundingRect(max(contours,key=cv2.contourArea))
    return [x,y,x+w,y+h]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='/dev/omx_camera')
    p.add_argument('--weights',default='/weights/best.pt')
    p.add_argument('--out',required=True)
    p.add_argument('--frames',type=int,default=60)
    a=p.parse_args()
    dest=Path(a.out)
    if dest.exists():raise FileExistsError('Choose new --out')
    dest.mkdir(parents=True)
    model=YOLO(a.weights)
    red=next(int(k) for k,v in model.names.items() if str(v).lower()=='red')
    last=None;missing=0;counts=dict(YOLO=0,HSV=0,FALLBACK=0,ORIGINAL=0)
    previews=[];log=[]
    tick=time.perf_counter()
    with av.open(a.device,format='v4l2',options={'video_size':'640x480','framerate':'15'}) as inp:
        for i,frame in enumerate(inp.decode(video=0)):
            rgb=frame.to_ndarray(format='rgb24');h,w=rgb.shape[:2]
            assert (h,w)==(480,640)
            result=model.predict(rgb[:,:,::-1].copy(),conf=0.10,verbose=False,device=0)[0]
            candidates=[]
            if result.boxes is not None:
                candidates=[b for b in result.boxes if int(b.cls[0].item())==red]
            if candidates:
                b=max(candidates,key=lambda b:float(b.conf[0]))
                box=expanded(b.xyxy[0].cpu().numpy(),w,h)
                source='YOLO';last=box;missing=0
            else:
                detected=hsv_box(rgb)
                if detected is not None:
                    box=expanded(detected,w,h)
                    source='HSV';last=box;missing=0
                elif last is not None and missing<5:
                    box=last;missing+=1;source='FALLBACK'
                else:
                    box=None;missing+=1;source='ORIGINAL'
            counts[source]+=1
            grounded=(rgb.astype(np.float32)*0.10).astype(np.uint8) if box is not None else rgb.copy()
            if box is not None:
                x1,y1,x2,y2=box;grounded[y1:y2,x1:x2]=rgb[y1:y2,x1:x2]
            # Only the review image has a rectangle. Policy inputs never contain it.
            if i%10==0:
                review=rgb.copy()
                if box is not None:cv2.rectangle(review,(box[0],box[1]),(box[2],box[3]),(0,255,0),2)
                pair=Image.new('RGB',(640,260),'white')
                pair.paste(Image.fromarray(review).resize((320,240)),(0,0))
                pair.paste(Image.fromarray(grounded).resize((320,240)),(320,0))
                ImageDraw.Draw(pair).text((5,242),f'frame {i}: {source} | input on right',fill='black')
                previews.append(pair)
            log.append({'frame':i,'source':source,'bbox':box,'pts':frame.pts,'time_base':str(frame.time_base)})
            if i+1>=a.frames:break
    Image.fromarray(rgb).save(dest/'raw.png')
    Image.fromarray(grounded).save(dest/'grounded.png')
    sheet=Image.new('RGB',(640,260*len(previews)),'white')
    for i,pair in enumerate(previews):sheet.paste(pair,(0,260*i))
    sheet.save(dest/'grounding_preview.jpg',quality=92)
    report={'frames':len(log),'seconds':time.perf_counter()-tick,'counts':counts,'frame_log':log,
            'settings':{'conf':0.10,'bg_scale':0.10,'bbox_total_scale':1.20,'fallback_frames':5,'hsv_min_area':250},
            'note':'No actuator access. Confirm correct red target visually; counts are not detection accuracy.'}
    (dest/'grounding.json').write_text(json.dumps(report,indent=2))
    print('GROUNDING_CAPTURE_OK:',counts)
    print('REVIEW:',dest/'grounding_preview.jpg')
    print('MODEL_INPUT:',dest/'grounded.png')


if __name__=='__main__':main()
