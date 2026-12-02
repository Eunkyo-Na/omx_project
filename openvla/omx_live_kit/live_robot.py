"""OMX normalized-position closed-loop trial; --execute enables physical motion.

Requires the supplied OMX follower implementation and original calibration.
Ctrl+C stops predictions and attempts to hold the measured position. Torque is
left enabled on exit so the supported arm does not drop unexpectedly.
"""
import argparse
import base64
import json
from pathlib import Path
import threading
import time
from urllib.request import urlopen, Request

NAMES = ['shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos',
         'wrist_flex.pos','wrist_roll.pos','gripper.pos']


def capped_goal(current, target, arm_delta=0.5, gripper_delta=1.0):
    import numpy as np
    current, target = np.asarray(current,float), np.asarray(target,float)
    if current.shape != (6,) or target.shape != (6,) or not np.isfinite([current,target]).all():
        raise ValueError('Invalid joint positions')
    if np.any(np.abs(current[:5])>100) or not 0<=current[5]<=100:
        raise ValueError('Current position outside the verified normalized range')
    limits = np.array([arm_delta]*5+[gripper_delta])
    goal = current + np.clip(target-current,-limits,limits)
    goal[:5] = np.clip(goal[:5],-100,100)
    goal[5] = np.clip(goal[5],0,100)
    return goal


class LatestCamera:
    def __init__(self, device):
        import cv2
        self.cv2=cv2; self.lock=threading.Lock(); self.stop=threading.Event()
        self.value=None; self.error=None
        self.cap=cv2.VideoCapture(device,cv2.CAP_V4L2)
        if not self.cap.isOpened(): raise RuntimeError('Cannot open camera')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        self.cap.set(cv2.CAP_PROP_FPS,15); self.cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        self.thread=threading.Thread(target=self.loop,daemon=True); self.thread.start()
    def loop(self):
        try:
            while not self.stop.is_set():
                ok,bgr=self.cap.read()
                if not ok: raise RuntimeError('Camera read failed')
                if bgr.shape != (480,640,3): raise RuntimeError(f'Wrong camera resolution: {bgr.shape}')
                with self.lock: self.value=(time.monotonic(),self.cv2.cvtColor(bgr,self.cv2.COLOR_BGR2RGB))
        except Exception as exc: self.error=exc
    def latest(self):
        if self.error: raise self.error
        with self.lock:
            if self.value is None: return None
            stamp,rgb=self.value
            return stamp,rgb.copy()
    def close(self):
        self.stop.set(); self.thread.join(timeout=1)
        if not self.thread.is_alive(): self.cap.release()


class Grounding:
    def __init__(self, camera, weights):
        import torch
        from ultralytics import YOLO
        self.camera=camera; self.model=YOLO(weights)
        self.device=0 if torch.cuda.is_available() else 'cpu'
        self.red=next(int(k) for k,v in self.model.names.items() if str(v).lower()=='red')
        self.lock=threading.Lock(); self.stop=threading.Event(); self.value=None; self.error=None
        self.thread=threading.Thread(target=self.loop,daemon=True); self.thread.start()
    def loop(self):
        import numpy as np
        from ground_snapshot import expanded,hsv_box
        last=None; missing=0; previous=-1
        try:
            while not self.stop.is_set():
                tick=time.monotonic(); item=self.camera.latest()
                if item is None or item[0]<=previous:
                    self.stop.wait(0.01); continue
                stamp,rgb=item; previous=stamp
                if tick-stamp>1: raise RuntimeError('Stale camera frame')
                result=self.model.predict(rgb[:,:,::-1].copy(),conf=0.10,verbose=False,device=self.device)[0]
                boxes=[] if result.boxes is None else [b for b in result.boxes if int(b.cls[0].item())==self.red]
                if boxes:
                    b=max(boxes,key=lambda b:float(b.conf[0]))
                    box=expanded(b.xyxy[0].cpu().numpy(),640,480); source='YOLO';last=box;missing=0
                else:
                    hsv=hsv_box(rgb)
                    if hsv is not None:
                        box=expanded(hsv,640,480);source='HSV';last=box;missing=0
                    elif last is not None and missing<5:
                        box=last;source='FALLBACK';missing+=1
                    else: box=None;source='ORIGINAL';missing+=1
                grounded=rgb.copy() if box is None else (rgb.astype(np.float32)*0.1).astype(np.uint8)
                if box is not None:
                    x1,y1,x2,y2=box; grounded[y1:y2,x1:x2]=rgb[y1:y2,x1:x2]
                with self.lock: self.value=(stamp,grounded,source,box,rgb)
                self.stop.wait(max(0,1/15-(time.monotonic()-tick)))
        except Exception as exc: self.error=exc
    def latest(self):
        if self.error: raise self.error
        with self.lock: return self.value
    def close(self): self.stop.set(); self.thread.join(timeout=5)


def main():
    import numpy as np
    from PIL import Image
    from lerobot.robots.omx_follower.config_omx_follower import OmxFollowerConfig
    from lerobot.robots.omx_follower.omx_follower import OmxFollower
    p=argparse.ArgumentParser()
    p.add_argument('--port',default='/dev/ttyACM0')
    p.add_argument('--camera',default='/dev/video0')
    p.add_argument('--robot-id',default='omx_follower_arm')
    p.add_argument('--weights',default='/workspace/lerobot/yolo_rgb/runs/rgb_detector_v2/weights/best.pt')
    p.add_argument('--server',default='http://172.17.0.1:8765')
    p.add_argument('--token-file',default=str(Path(__file__).with_name('access_token.txt')))
    p.add_argument('--seconds',type=float,default=20)
    p.add_argument('--out',required=True)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not 0<a.seconds<=60: raise ValueError('Trial duration must be 0..60 seconds')
    # All dependencies, model, camera and initial red detection checked before motor connection.
    token=Path(a.token_file).read_text().strip()
    headers={'Content-Type':'application/json','Authorization':'Bearer '+token}
    with urlopen(Request(a.server+'/health',headers=headers),timeout=5) as response: health=json.load(response)
    if health.get('names')!=NAMES or health.get('use_degrees') is not False:
        raise RuntimeError('Policy protocol/unit mismatch')
    dest=Path(a.out); dest.mkdir(parents=True,exist_ok=False)
    (dest/'policy.json').write_text(json.dumps(health,indent=2))
    robot=OmxFollower(OmxFollowerConfig(port=a.port,id=a.robot_id,
        use_degrees=False,cameras={},max_relative_target=0.5,disable_torque_on_disconnect=False))
    if not robot.calibration or not robot.calibration_fpath.exists():
        raise RuntimeError(f'Missing original calibration: {robot.calibration_fpath}')
    for name,motor in robot.bus.motors.items():
        c=robot.calibration[name]
        if c.id!=motor.id or c.homing_offset!=0 or c.range_min!=0 or c.range_max!=4095 or c.drive_mode!=0:
            raise RuntimeError(f'Calibration differs from the verified configuration: {name}')
    camera=None; grounding=None; connected=False; sent=0
    try:
        camera=LatestCamera(a.camera); grounding=Grounding(camera,a.weights)
        deadline=time.monotonic()+60
        item=None
        while time.monotonic()<deadline:
            item=grounding.latest()
            if item is not None and time.monotonic()-item[0]<1: break
            time.sleep(0.05)
        else: raise RuntimeError('No fresh camera frame before connection; no motor commands sent')
        Image.fromarray(item[4]).save(dest/'initial_raw.png')
        Image.fromarray(item[1]).save(dest/'initial_grounded.png')
        print('CAMERA_READY',item[2],item[3],flush=True)
        robot.connect(calibrate=False); connected=True
        if not robot.is_calibrated: raise RuntimeError('Motor calibration mismatch; automatic recalibration disabled')
        def read_state():
            obs=robot.get_observation()
            state=np.array([obs[k] for k in NAMES],dtype=np.float64)
            capped_goal(state,state)
            return state
        initial=read_state()
        print('CURRENT_STATE:',dict(zip(NAMES,initial.tolist())),flush=True)
        if a.execute:
            robot.send_action(dict(zip(NAMES,initial.tolist())))
            robot.bus.enable_torque()
            print('ROBOT_EXECUTION_STARTED | normalized positions | Ctrl+C: hold and exit',flush=True)
        else: print('DRY_RUN | no goal commands; connect/configure can change torque/motor configuration',flush=True)
        end=time.monotonic()+a.seconds; seq=0
        with (dest/'trial.jsonl').open('w',buffering=1) as log:
            while time.monotonic()<end:
                item=grounding.latest()
                if item is None or time.monotonic()-item[0]>1: raise RuntimeError('Grounded image stale')
                stamp,rgb,source,box,_=item
                state=read_state(); seq+=1
                payload={'id':seq,'names':NAMES,'state':state.tolist(),
                         'rgb':base64.b64encode(rgb.tobytes()).decode()}
                start=time.monotonic()
                req=Request(a.server+'/predict',data=json.dumps(payload).encode(),headers=headers)
                with urlopen(req,timeout=5) as response: result=json.load(response)
                latency=time.monotonic()-start
                if result['id']!=seq or time.monotonic()-stamp>3:
                    raise RuntimeError('Prediction stale or request ID mismatch')
                chunk=np.asarray(result['actions'],float)
                if chunk.shape!=(8,6) or not np.isfinite(chunk).all(): raise RuntimeError('Invalid predicted chunk')
                log.write(json.dumps({'id':seq,'source':source,'bbox':box,'state':state.tolist(),
                    'prediction':chunk.tolist(),'latency':latency})+'\n')
                # Replan after at most four actions; do not stretch all eight steps over inference time.
                for target in chunk[:4]:
                    if time.monotonic()>=end: break
                    fresh=grounding.latest()
                    if fresh is None or time.monotonic()-fresh[0]>1:
                        raise RuntimeError('Grounding stopped updating')
                    tick=time.monotonic(); current=read_state()
                    goal=capped_goal(current,target)
                    if a.execute:
                        actual=robot.send_action(dict(zip(NAMES,goal.tolist())))
                        sent+=1
                    else: actual=dict(zip(NAMES,goal.tolist()))
                    log.write(json.dumps({'id':seq,'sent':a.execute,'goal':actual})+'\n')
                    time.sleep(max(0,1/15-(time.monotonic()-tick)))
                print(f'cycle={seq} grounding={source} inference={latency:.2f}s commands={sent}',flush=True)
        print(f'TRIAL_FINISHED | commands={sent} | results={dest}',flush=True)
    except KeyboardInterrupt: print('\nSTOP_REQUESTED',flush=True)
    finally:
        if connected and a.execute:
            try:
                obs=robot.get_observation()
                hold={name:float(obs[name]) for name in NAMES}
                capped_goal(list(hold.values()),list(hold.values()))
                robot.send_action(hold)
                print('HOLD_POSITION_SENT | torque remains enabled; support arm before removing motor power',flush=True)
            except Exception as exc:
                print(f'HOLD_FAILED: {exc} | use physical motor power stop if needed',flush=True)
        if connected: robot.disconnect()
        if grounding: grounding.close()
        if camera: camera.close()

if __name__=='__main__': main()
