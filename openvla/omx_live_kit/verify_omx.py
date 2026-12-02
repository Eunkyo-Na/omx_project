"""Read-only checkpoint/offline evaluation; never imports robot actuators."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

WORK = Path('/workspace/openvla_work')


def records(path):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def list_runs(root):
    return sorted([p for p in root.glob('*') if (p/'run.json').is_file()],
                  key=lambda p: (p/'run.json').stat().st_mtime, reverse=True)


def checkpoints(run):
    return sorted([p for p in run.glob('step-*') if p.is_dir()], key=lambda p: int(p.name.split('-')[-1]))


def status(args):
    runs = list_runs(Path(args.runs))
    if not runs:
        raise RuntimeError(f'No runs under {args.runs}')
    for run in runs:
        cfg = json.loads((run/'run.json').read_text())
        rows = records(run/'metrics.jsonl')
        cps = checkpoints(run)
        print('\nRUN:', run)
        print('TARGET:', cfg['steps'], '| LAST_STEP:', rows[-1]['step'] if rows else 'none')
        print('CHECKPOINT_FOLDERS:', [p.name for p in cps])
        if rows:
            recent = rows[-min(20,len(rows)):]
            print('RECENT_MEAN_LOSS:', sum(x['loss'] for x in recent)/len(recent))
            print('RECENT_SECONDS_PER_STEP:', sum(x['seconds_per_optimizer_step'] for x in recent)/len(recent))
        if (run/'validation.json').exists():
            print('VALIDATION:', (run/'validation.json').read_text())
        else:
            print('VALIDATION: not saved')
    print('\nSTATUS LIST COMPLETE (a checkpoint folder alone does not prove a complete save)')


def select(args):
    if args.run == 'auto':
        candidates = [p for p in list_runs(Path(args.runs))
                      if json.loads((p/'run.json').read_text()).get('steps') == 2000]
        if not candidates:
            raise RuntimeError('No 2000-step run. Specify --run explicitly if using a different run.')
        run = candidates[0]
    else:
        run = Path(args.run).resolve()
    cfg = json.loads((run/'run.json').read_text())
    step = int(args.step) if args.step != 'final' else int(cfg['steps'])
    cp = run/f'step-{step:06d}'
    required = [run/'dataset_manifest.json', run/'omx_oft_runtime/hf/modeling_prismatic.py',
                cp/'heads.pt', cp/'training_state.pt', cp/'lora_adapter/adapter_config.json',
                cp/'processor/preprocessor_config.json', cp/'processor/tokenizer_config.json']
    for f in required:
        if not f.is_file() or f.stat().st_size == 0:
            raise RuntimeError(f'Missing/empty checkpoint component: {f}')
    weights = list((cp/'lora_adapter').glob('*.safetensors'))
    if not weights:
        raise RuntimeError('No adapter safetensors')
    manifest = json.loads((run/'dataset_manifest.json').read_text())
    assert cfg['action_dim'] == manifest['action_dim'] == 6
    assert cfg['chunk_size'] == 8
    expected_hash = cfg.get('manifest_sha256')
    if expected_hash:
        assert hashlib.sha256((run/'dataset_manifest.json').read_bytes()).hexdigest() == expected_hash
    print('SELECTED_RUN:', run, flush=True)
    print('SELECTED_CHECKPOINT:', cp, flush=True)
    return run, cp, cfg, manifest


def inspect(args):
    import torch
    from safetensors import safe_open
    run, cp, cfg, manifest = select(args)
    total, lora = 0, 0
    for file in (cp/'lora_adapter').glob('*.safetensors'):
        with safe_open(str(file), framework='pt', device='cpu') as weights:
            for name in weights.keys():
                tensor = weights.get_tensor(name)
                assert torch.isfinite(tensor).all(), f'Non-finite adapter tensor: {name}'
                total += 1
                lora += int('lora_' in name)
    assert lora > 0
    heads = torch.load(cp/'heads.pt', map_location='cpu', weights_only=True)
    for name, state in heads.items():
        if state is not None:
            for key, value in state.items():
                assert torch.isfinite(value).all(), f'Non-finite {name}.{key}'
    assert heads['action_head'] is not None
    assert (heads['proprio_projector'] is not None) == cfg['use_proprio']
    training_state = torch.load(cp/'training_state.pt', map_location='cpu', weights_only=True)
    assert training_state['step'] == int(cp.name.split('-')[-1])
    del training_state
    print('ADAPTER_TENSORS:', total, '| LORA_TENSORS:', lora)
    print('ACTION_NAMES:', manifest['action_names'])
    print('CHECKPOINT_FILES_OK (base/head shapes are additionally checked on reload)')


def load_policy(args):
    import numpy as np
    import torch
    from transformers import AutoProcessor
    from peft import PeftModel
    run, cp, cfg, manifest = select(args)
    # Exact saved runtime takes priority over the original training kit.
    sys.path.insert(0, str(Path(args.kit_root)))
    sys.path.insert(0, str(run))
    from omx_oft_runtime.hf.configuration_prismatic import OpenVLAConfig
    from omx_oft_runtime.hf.modeling_prismatic import OpenVLAForActionPrediction
    from omx_oft_runtime.models.action_heads import L1RegressionActionHead
    from omx_oft_runtime.models.projectors import ProprioProjector
    from omx_oft_runtime.training.train_utils import get_current_action_mask, get_next_actions_mask
    assert torch.cuda.is_available(), 'CUDA unavailable'
    processor = AutoProcessor.from_pretrained(cp/'processor', trust_remote_code=True)
    base_cfg = OpenVLAConfig.from_pretrained(cfg['model'])
    base_cfg.use_cache = False
    base_cfg.text_config.use_cache = False
    base, loading = OpenVLAForActionPrediction.from_pretrained(
        cfg['model'], config=base_cfg, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, attn_implementation='eager', output_loading_info=True)
    assert not loading['missing_keys'] and not loading['unexpected_keys'] and not loading.get('mismatched_keys'), loading
    base.vision_backbone.set_num_images_in_input(1)
    base.cuda().eval()
    model = PeftModel.from_pretrained(base, cp/'lora_adapter', is_trainable=False).eval()
    hidden = base.llm_dim
    heads = torch.load(cp/'heads.pt', map_location='cpu', weights_only=True)
    head = L1RegressionActionHead(input_dim=hidden, hidden_dim=hidden, action_dim=6).cuda().eval()
    head.load_state_dict(heads['action_head'], strict=True)
    proprio = None
    if cfg['use_proprio']:
        proprio = ProprioProjector(llm_dim=hidden, proprio_dim=6).cuda().eval()
        proprio.load_state_dict(heads['proprio_projector'], strict=True)
    patches = base.vision_backbone.get_num_patches() + int(proprio is not None)

    def predict(batch):
        labels = batch['labels'].cuda()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            result = model(input_ids=batch['input_ids'].cuda(),
                attention_mask=batch['attention_mask'].cuda(),
                pixel_values=batch['pixel_values'].cuda().to(torch.bfloat16), labels=labels,
                output_hidden_states=True, use_cache=False, return_dict=True,
                proprio=batch['proprio'].cuda() if proprio is not None else None,
                proprio_projector=proprio, use_film=False)
            ids = labels[:,1:]
            mask = get_current_action_mask(ids) | get_next_actions_mask(ids)
            assert torch.all(mask.sum(1) == 48)
            states = result.hidden_states[-1][:,patches:-1]
            assert states.shape[:2] == mask.shape
            prediction = head.predict_action(states[mask].reshape(1,48,hidden))
            assert prediction.shape == (1,8,6) and torch.isfinite(prediction).all()
            return prediction.float().cpu().numpy()[0]
    print('RELOAD_OK | LoRA + 6D head + proprio projector + normalization', flush=True)
    return predict, processor, manifest, cfg


def inverse(x, bounds):
    import numpy as np
    lo, hi = np.asarray(bounds['min']), np.asarray(bounds['max'])
    return np.where(hi-lo > 1e-6, (x+1)*0.5*(hi-lo)+lo, lo)


def evaluate(args):
    import numpy as np
    import torch
    from PIL import Image
    destination = Path(args.out)
    if destination.exists():
        raise FileExistsError(f'Choose a new --out: {destination}')
    predict, processor, manifest, cfg = load_policy(args)
    from train_omx import OMXDataset, normalize
    from torch.utils.data._utils.collate import default_collate
    cache = Path(args.cache)
    if cfg.get('manifest_sha256'):
        assert hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest() == cfg['manifest_sha256'], 'Wrong cache for this run'
    train = OMXDataset(cache,'train',processor)
    val = OMXDataset(cache,'val',processor)
    raw = np.load(cache/'signals.npz')
    train_targets = np.stack([train.actions[s:s+8] for s in train.starts])
    mean_action = train_targets.mean(0)
    # A simple state-only ridge predictor is diagnostic, not an equivalent VLA.
    x = np.concatenate([train.states[train.starts], np.ones((len(train),1))],axis=1)
    y = train_targets.reshape(len(train),-1)
    reg = np.eye(x.shape[1])*1e-3
    reg[-1,-1] = 0
    ridge = np.linalg.solve(x.T@x+reg,x.T@y)
    errors, raw_errors, probe_errors, predictions = {}, [], {}, []
    episode_ids = {}
    for split,dataset in [('train',train),('val',val)]:
        chosen = []
        for eid in sorted(set(dataset.episode[dataset.starts].tolist())):
            candidates = [i for i,s in enumerate(dataset.starts) if dataset.episode[s] == eid]
            count = min(args.train_per_episode if split == 'train' else args.per_episode,len(candidates))
            chosen.extend(np.asarray(candidates)[np.linspace(0,len(candidates)-1,count,dtype=int)].tolist())
        episode_ids[split] = sorted(set(int(dataset.episode[dataset.starts[i]]) for i in chosen))
        collected = {k:[] for k in ['model','hold_position','train_mean','state_only_ridge']}
        for k,i in enumerate(chosen):
            s = dataset.starts[i]
            sample = dataset[i]
            batch = default_collate([sample])
            tick = time.perf_counter()
            pred = predict(batch)
            seconds = time.perf_counter()-tick
            target = dataset.actions[s:s+8]
            hold = np.broadcast_to(normalize(raw['states'][s],manifest['bounds']['action']), (8,6))
            state_pred = (np.r_[dataset.states[s],1.0] @ ridge).reshape(8,6)
            for name,value in [('model',pred),('hold_position',hold),('train_mean',mean_action),('state_only_ridge',state_pred)]:
                collected[name].append(float(np.abs(value-target).mean()))
            raw_pred = inverse(pred,manifest['bounds']['action'])
            if split == 'val':
                raw_errors.append(np.abs(raw_pred-raw['actions'][s:s+8]))
                row = {'episode':int(dataset.episode[s]),'global_frame':int(s),'seconds':seconds,
                       'normalized_l1':collected['model'][-1]}
                row.update({f'pred0_{name}':float(raw_pred[0,j]) for j,name in enumerate(manifest['action_names'])})
                row.update({f'target0_{name}':float(raw['actions'][s,j]) for j,name in enumerate(manifest['action_names'])})
                predictions.append(row)
                if args.vision_probe:
                    black = Image.new('RGB',(manifest['image_shape'][1],manifest['image_shape'][0]),'black')
                    black_batch = dict(batch)
                    black_batch['pixel_values'] = processor.image_processor.apply_transform(black).unsqueeze(0)
                    black_pred = predict(black_batch)
                    probe_errors.setdefault('black_image_l1',[]).append(float(np.abs(black_pred-target).mean()))
                    probe_errors.setdefault('prediction_change_from_black',[]).append(float(np.abs(black_pred-pred).mean()))
                    # Swap with a sample from the other held-out episode if available.
                    alternatives = [j for j,t in enumerate(dataset.starts) if dataset.episode[t] != dataset.episode[s]]
                    if alternatives:
                        alt = alternatives[min(len(alternatives)-1,round(k/max(1,len(chosen)-1)*(len(alternatives)-1)))]
                        swapped = dict(batch)
                        swapped['pixel_values'] = dataset[alt]['pixel_values'].unsqueeze(0)
                        swap_pred = predict(swapped)
                        probe_errors.setdefault('other_episode_image_l1',[]).append(float(np.abs(swap_pred-target).mean()))
                        probe_errors.setdefault('prediction_change_from_swap',[]).append(float(np.abs(swap_pred-pred).mean()))
            if k % 10 == 0 or k+1 == len(chosen):
                print(f'{split} {k+1}/{len(chosen)} | model L1={np.mean(collected["model"]):.6f}',flush=True)
        errors[split] = {name:float(np.mean(values)) for name,values in collected.items()}
        errors[split]['samples'] = len(chosen)
    per_joint = np.mean(np.stack(raw_errors),axis=(0,1))
    report = {'checkpoint':str(select(args)[1]),'episodes':episode_ids,'normalized_l1':errors,
              'raw_unit_mae_per_joint':dict(zip(manifest['action_names'],per_joint.tolist())),
              'vision_probe':{k:float(np.mean(v)) for k,v in probe_errors.items()},
              'notes':['Raw units are recorded units, not verified degrees/radians.',
                       'All metrics are offline imitation errors, not grasp success.',
                       'Black/swapped images are diagnostic perturbations, not causal proof of shortcut absence.',
                       'Checkpoint selection on these validation episodes makes later scores selection-dependent.']}
    destination.mkdir(parents=True)
    (destination/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    with (destination/'predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(predictions[0]))
        writer.writeheader();writer.writerows(predictions)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print('OFFLINE_EVAL_OK:',destination,flush=True)


def camera(args):
    import av
    import numpy as np
    from PIL import Image
    dest = Path(args.out)
    if dest.exists():
        raise FileExistsError('Choose a new --out')
    dest.mkdir(parents=True)
    with av.open(args.device,format='v4l2',options={'video_size':'640x480','framerate':str(args.fps)}) as inp:
        for i,frame in enumerate(inp.decode(video=0)):
            if i == 15:
                rgb=frame.to_ndarray(format='rgb24')
                assert rgb.shape==(480,640,3)
                Image.fromarray(rgb).save(dest/'camera_rgb.png')
                print('CAMERA_OK:',rgb.shape,'->',dest/'camera_rgb.png')
                return
    raise RuntimeError('Camera did not yield enough frames')


def snapshot(args):
    import numpy as np
    import torch
    from PIL import Image
    if not args.image:
        raise ValueError('Pass --image /path/to/grounded.png')
    if not args.state_file and args.reference_frame is None:
        raise ValueError('Pass verified --state-file, or explicit --reference-frame for recorded-state dry run')
    destination=Path(args.out)
    if destination.exists():raise FileExistsError('Choose new --out')
    predict,processor,manifest,cfg=load_policy(args)
    from train_omx import normalize
    if args.state_file:
        saved=json.loads(Path(args.state_file).read_text())
        assert saved['names']==manifest['action_names'], 'State names/order mismatch'
        raw_state=np.asarray(saved['positions'],dtype=np.float32)
        state_source='provided state file; operator must verify units and freshness'
    else:
        with np.load(Path(args.cache)/'signals.npz') as data:
            raw_state=data['states'][args.reference_frame].copy()
        state_source=f'RECORDED frame {args.reference_frame}; not current robot state'
    assert raw_state.shape==(6,) and np.isfinite(raw_state).all()
    prompt=f'In: What action should the robot take to {manifest["tasks"]["0"].lower()}?\nOut: '
    prefix=processor.tokenizer(prompt,add_special_tokens=True).input_ids
    slots=[31744]*48
    eos=processor.tokenizer.eos_token_id
    batch={'input_ids':torch.tensor([prefix+slots+[eos]],dtype=torch.long),
           'labels':torch.tensor([[-100]*len(prefix)+slots+[eos]],dtype=torch.long),
           'attention_mask':torch.ones((1,len(prefix)+49),dtype=torch.long),
           'pixel_values':processor.image_processor.apply_transform(Image.open(args.image).convert('RGB')).unsqueeze(0),
           'proprio':torch.from_numpy(normalize(raw_state,manifest['bounds']['state'])).unsqueeze(0)}
    normalized=predict(batch)
    raw_prediction=inverse(normalized,manifest['bounds']['action'])
    lo=np.array(manifest['bounds']['action']['min']);hi=np.array(manifest['bounds']['action']['max'])
    outside=bool(((raw_prediction<lo)|(raw_prediction>hi)).any())
    result={'state_source':state_source,'names':manifest['action_names'],
            'input_state':raw_state.tolist(),'predicted_position_chunk':raw_prediction.tolist(),
            'predicted_first_step_delta':(raw_prediction[0]-raw_state).tolist(),
            'outside_training_bounds':outside,
            'note':'DRY RUN ONLY. Training bounds are not mechanical joint limits. No robot commands were sent.'}
    destination.mkdir(parents=True)
    (destination/'dryrun_prediction.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(json.dumps(result,indent=2,ensure_ascii=False))
    print('SNAPSHOT_DRYRUN_OK | action_shape=(8,6) | ROBOT_COMMANDS_SENT=0')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['status','inspect','evaluate','camera','snapshot'])
    p.add_argument('--runs',default=str(WORK/'runs'))
    p.add_argument('--run',default='auto',help='auto selects latest run configured for 2000 steps, not best run')
    p.add_argument('--step',default='final')
    p.add_argument('--kit-root',default=str(WORK/'omx_oft_kit'))
    p.add_argument('--cache',default=str(WORK/'omx_red_grounded_cache'))
    p.add_argument('--out',default=str(WORK/'test_results/offline_final'))
    p.add_argument('--per-episode',type=int,default=20)
    p.add_argument('--train-per-episode',type=int,default=2)
    p.add_argument('--vision-probe',action='store_true')
    p.add_argument('--device',default='/dev/omx_camera')
    p.add_argument('--fps',type=int,default=15)
    p.add_argument('--image')
    p.add_argument('--state-file')
    p.add_argument('--reference-frame',type=int)
    a=p.parse_args()
    assert a.per_episode>0 and a.train_per_episode>0
    {'status':status,'inspect':inspect,'evaluate':evaluate,'camera':camera,'snapshot':snapshot}[a.command](a)


if __name__=='__main__':
    main()
