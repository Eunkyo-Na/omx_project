"""Local-only inference server; has no robot device access."""
import argparse
import base64
import json
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
import time


def main():
    import numpy as np
    import torch
    from PIL import Image
    from verify_omx import load_policy, inverse
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--step', default='1000')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--token-file', default=str(Path(__file__).with_name('access_token.txt')))
    a = p.parse_args()
    token_path=Path(a.token_file)
    token=secrets.token_urlsafe(32)
    token_path.write_text(token)
    token_path.chmod(0o600)
    args = SimpleNamespace(run=a.run, step=a.step,
        runs='/workspace/openvla_work/runs', kit_root='/workspace/openvla_work/omx_oft_kit')
    predict, processor, manifest, cfg = load_policy(args)
    names = ['shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos',
             'wrist_flex.pos','wrist_roll.pos','gripper.pos']
    if manifest['action_names'] != names:
        raise RuntimeError('Checkpoint joint order differs from the verified robot')
    def normalized(x):
        b = manifest['bounds']['state']
        lo, hi = np.array(b['min'],np.float32), np.array(b['max'],np.float32)
        span = hi-lo
        return np.where(span>1e-6, 2*(x-lo)/np.maximum(span,1e-6)-1, 0).astype(np.float32)
    prompt = f'In: What action should the robot take to {manifest["tasks"]["0"].lower()}?\nOut: '
    prefix = processor.tokenizer(prompt, add_special_tokens=True).input_ids
    slots = [31744]*48
    eos = processor.tokenizer.eos_token_id
    def inference(rgb, state):
        batch = dict(input_ids=torch.tensor([prefix+slots+[eos]],dtype=torch.long),
            labels=torch.tensor([[-100]*len(prefix)+slots+[eos]],dtype=torch.long),
            attention_mask=torch.ones((1,len(prefix)+49),dtype=torch.long),
            pixel_values=processor.image_processor.apply_transform(Image.fromarray(rgb)).unsqueeze(0),
            proprio=torch.from_numpy(normalized(state)).unsqueeze(0))
        pred = predict(batch)
        # Training action bounds are a prediction clamp, not mechanical limits.
        return inverse(np.clip(pred,-1,1), manifest['bounds']['action'])
    print('Warming up inference ...', flush=True)
    state_mid = (np.array(manifest['bounds']['state']['min'])+np.array(manifest['bounds']['state']['max']))/2
    inference(np.zeros((480,640,3),np.uint8),state_mid)
    class Handler(BaseHTTPRequestHandler):
        def answer(self, code, value):
            raw = json.dumps(value,allow_nan=False).encode()
            self.send_response(code); self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
        def authorized(self):
            if not secrets.compare_digest(self.headers.get('Authorization',''), 'Bearer '+token):
                self.answer(401,{'error':'Unauthorized'}); return False
            return True
        def do_GET(self):
            if not self.authorized(): return
            if self.path != '/health':
                self.answer(404,{'error':'Unknown route'}); return
            self.answer(200,{'ready':True,'names':names,'use_degrees':False,
                             'step':int(a.step),'run':str(Path(a.run))})
        def do_POST(self):
            if not self.authorized(): return
            try:
                if self.path != '/predict':
                    self.answer(404,{'error':'Unknown route'}); return
                size = int(self.headers.get('Content-Length','0'))
                if not 0 < size < 1500000: raise ValueError('Invalid request length')
                self.connection.settimeout(10)
                data = json.loads(self.rfile.read(size))
                if data['names'] != names: raise ValueError('Wrong joint order')
                state = np.array(data['state'],np.float32)
                if state.shape != (6,) or not np.isfinite(state).all(): raise ValueError('Invalid state')
                rgb = np.frombuffer(base64.b64decode(data['rgb'],validate=True),np.uint8).reshape(480,640,3)
                tick = time.monotonic()
                chunk = inference(rgb,state)
                self.answer(200,{'id':data['id'],'actions':chunk.tolist(),
                                 'seconds':time.monotonic()-tick})
            except Exception as exc:
                self.answer(400,{'error':str(exc)})
        def log_message(self,*args): pass
    with HTTPServer(('0.0.0.0',a.port),Handler) as server:
        print(f'POLICY_READY port={a.port} | step={a.step} | action=(8,6)',flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass

if __name__ == '__main__': main()
