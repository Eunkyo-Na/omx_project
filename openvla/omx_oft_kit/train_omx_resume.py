"""Single-GPU OMX LoRA + OFT L1 action-head training, without RLDS/TF.

All 6 channels retain their recorded position semantics. Images are processed
using OpenVLA's published image processor, with one camera and no random crop.
The eight-step target never crosses an episode boundary.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


_boot_parser = argparse.ArgumentParser(add_help=False)
_boot_parser.add_argument('--resume')
_boot, _ = _boot_parser.parse_known_args()
if _boot.resume:
    sys.path.insert(0, str(Path(_boot.resume).resolve().parent))

from omx_oft_runtime.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, ACTION_TOKEN_BEGIN_IDX


def normalize(x, bounds):
    low, high = np.array(bounds['min'], np.float32), np.array(bounds['max'], np.float32)
    span = high-low
    return np.where(span > 1e-6, 2*(x-low)/np.maximum(span, 1e-6)-1, 0).astype(np.float32)


class OMXDataset(Dataset):
    def __init__(self, cache, split, processor=None):
        self.cache = Path(cache)
        self.manifest = json.loads((self.cache/'manifest.json').read_text())
        self.images = np.load(self.cache/'images.npy', mmap_mode='r')
        with np.load(self.cache/'signals.npz') as a:
            self.actions = normalize(a['actions'], self.manifest['bounds']['action'])
            self.states = normalize(a['states'], self.manifest['bounds']['state'])
            self.episode, self.task = a['episode'].copy(), a['task'].copy()
        self.processor = processor
        self.starts = []
        val = set(self.manifest['validation_episodes'])
        for ep in self.manifest['segments']:
            if (ep['id'] in val) != (split == 'val'):
                continue
            # Drop final seven samples instead of padding or crossing episodes.
            self.starts.extend(range(ep['start'], ep['end']-NUM_ACTIONS_CHUNK+1))
        if not self.starts:
            raise ValueError('No valid samples in this split')

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        end = start+NUM_ACTIONS_CHUNK
        assert np.all(self.episode[start:end] == self.episode[start])
        assert np.all(self.task[start:end] == self.task[start])
        sample = {
            'actions': torch.from_numpy(self.actions[start:end].copy()),
            'proprio': torch.from_numpy(self.states[start].copy()),
        }
        if self.processor is None:
            return sample
        instruction = self.manifest['tasks'][str(int(self.task[start]))].lower()
        prompt = f'In: What action should the robot take to {instruction}?\nOut: '
        prefix = self.processor.tokenizer(prompt, add_special_tokens=True).input_ids
        # OFT zeroes action-token embeddings before its L1 forward pass.
        # These fixed action slots thus never expose ground-truth actions.
        slots = [ACTION_TOKEN_BEGIN_IDX+1]*(ACTION_DIM*NUM_ACTIONS_CHUNK)
        ids = prefix+slots+[self.processor.tokenizer.eos_token_id]
        labels = [-100]*len(prefix)+slots+[self.processor.tokenizer.eos_token_id]
        assert len(ids) == len(labels)
        sample.update(
            input_ids=torch.tensor(ids, dtype=torch.long),
            labels=torch.tensor(labels, dtype=torch.long),
            attention_mask=torch.ones(len(ids), dtype=torch.long),
            pixel_values=self.processor.image_processor.apply_transform(
                Image.fromarray(np.array(self.images[start]))
            ),
        )
        return sample


def data_check(cache):
    for split in ('train','val'):
        d = OMXDataset(cache, split)
        for i in range(len(d)):
            sample = d[i]
            assert sample['actions'].shape == (8,6)
            assert sample['proprio'].shape == (6,)
            assert torch.isfinite(sample['actions']).all()
        print(f'{split}: {len(d)} samples, action=(8,6), state=(6,), boundaries OK')


def train(args):
    from transformers import AutoProcessor
    from peft import PeftModel
    from omx_oft_runtime.hf.configuration_prismatic import OpenVLAConfig
    from omx_oft_runtime.hf.modeling_prismatic import OpenVLAForActionPrediction
    from omx_oft_runtime.models.action_heads import L1RegressionActionHead
    from omx_oft_runtime.models.projectors import ProprioProjector
    from omx_oft_runtime.training.train_utils import get_current_action_mask, get_next_actions_mask


    resume = Path(args.resume).resolve()
    source_run = resume.parent
    old = json.loads((source_run/'run.json').read_text())

    for key in ('model', 'accum', 'rank', 'lr', 'seed', 'no_proprio'):
        if key not in old:
            raise RuntimeError(f'Original configuration missing: {key}')
        setattr(args, key, old[key])

    for f in (
        resume/'training_state.pt',
        resume/'heads.pt',
        resume/'lora_adapter/adapter_config.json',
        resume/'processor/tokenizer_config.json',
        source_run/'omx_oft_runtime/hf/modeling_prismatic.py',
    ):
        if not f.is_file():
            raise FileNotFoundError(f)

    manifest_bytes = (Path(args.cache)/'manifest.json').read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != old.get('manifest_sha256'):
        raise RuntimeError('Cache differs from the original run')
    if (source_run/'dataset_manifest.json').read_bytes() != manifest_bytes:
        raise RuntimeError('Dataset normalization differs')

    training_state = torch.load(
        resume/'training_state.pt',
        map_location='cpu',
        weights_only=True,
    )
    start_step = int(training_state['step'])
    if resume.name != f'step-{start_step:06d}' or args.steps <= start_step:
        raise RuntimeError('Invalid resume step or total target')

    print(f'RESUME_SOURCE: {resume}', flush=True)
    print(
        f'RESUME_CONFIG: accum={args.accum} rank={args.rank} lr={args.lr}',
        flush=True,
    )
    print('Data order restarts with a fresh shuffle.', flush=True)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This training recipe requires a CUDA GPU with BF16 support')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Choose a new run --out; existing checkpoints are never overwritten')
    out.mkdir(parents=True)
    cache = Path(args.cache)
    manifest_bytes = (cache/'manifest.json').read_bytes()
    config_record = vars(args).copy()
    config_record.update(action_dim=6, chunk_size=8, use_proprio=not args.no_proprio,
                         manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                         batch_size=1, precision='bfloat16', recipe='OMX adapted OpenVLA-OFT L1 + LoRA')
    (out/'run.json').write_text(json.dumps(config_record, indent=2))
    shutil.copyfile(cache/'manifest.json', out/'dataset_manifest.json')
    # Keep exact model logic and constants alongside checkpoints.
    shutil.copytree(source_run/'omx_oft_runtime', out/'omx_oft_runtime',
                    ignore=shutil.ignore_patterns('__pycache__'))
    print('Loading processor and cached base model ...', flush=True)
    processor = AutoProcessor.from_pretrained(resume/'processor', trust_remote_code=True)
    cfg = OpenVLAConfig.from_pretrained(args.model)
    cfg.use_cache = False
    cfg.text_config.use_cache = False
    base, loading = OpenVLAForActionPrediction.from_pretrained(
        args.model, config=cfg, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation='eager', output_loading_info=True,
    )
    if loading['missing_keys'] or loading['unexpected_keys'] or loading.get('mismatched_keys'):
        raise RuntimeError(f'Base weights did not match OFT model: {loading}')
    base.vision_backbone.set_num_images_in_input(1)
    base = base.to('cuda')
    model = PeftModel.from_pretrained(
        base, resume/'lora_adapter', is_trainable=True
    )
    adapter_cfg = model.peft_config['default']
    if adapter_cfg.r != args.rank or adapter_cfg.lora_alpha != min(args.rank,16):
        raise RuntimeError('Adapter configuration mismatch')
    model.get_base_model().language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant': False})
    model.get_base_model().enable_input_require_grads()
    model.print_trainable_parameters()
    hidden = base.llm_dim
    head = L1RegressionActionHead(input_dim=hidden, hidden_dim=hidden, action_dim=6).cuda()
    proprio = None if args.no_proprio else ProprioProjector(llm_dim=hidden, proprio_dim=6).cuda()

    saved_heads = torch.load(
        resume/'heads.pt', map_location='cpu', weights_only=True
    )
    head.load_state_dict(saved_heads['action_head'], strict=True)
    if proprio is not None:
        proprio.load_state_dict(saved_heads['proprio_projector'], strict=True)
    elif saved_heads['proprio_projector'] is not None:
        raise RuntimeError('Proprio configuration mismatch')
    del saved_heads
    n_patches = base.vision_backbone.get_num_patches() + int(proprio is not None)
    params = [p for p in model.parameters() if p.requires_grad]+list(head.parameters())
    if proprio is not None:
        params += list(proprio.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, foreach=False)
    optimizer.load_state_dict(training_state['optimizer'])
    for parameter in params:
        state = optimizer.state.get(parameter, {})
        for name in ('exp_avg', 'exp_avg_sq'):
            if name in state:
                if state[name].shape != parameter.shape:
                    raise RuntimeError('Optimizer tensor shape mismatch')
                if not torch.isfinite(state[name]).all():
                    raise RuntimeError('Non-finite optimizer state')
        if 'step' in state and int(state['step'].item()) != start_step:
            raise RuntimeError('Optimizer step mismatch')

    restored = sum(bool(optimizer.state.get(p)) for p in params)
    expected = sum(
        bool(v) for v in training_state['optimizer']['state'].values()
    )
    if restored != expected:
        raise RuntimeError('Saved optimizer states were not fully restored')
    print(
        f'OPTIMIZER_RESTORED: {restored}/{expected} saved states; '
        f'{len(params)-restored} parameters had no saved state',
        flush=True,
    )
    names = {id(p): n for n,p in model.named_parameters()}
    names.update({id(p): 'action_head.'+n for n,p in head.named_parameters()})
    if proprio is not None:
        names.update({id(p): 'proprio.'+n for n,p in proprio.named_parameters()})
    print(
        'PARAMETERS_WITHOUT_SAVED_STATE:',
        [names.get(id(p), 'unknown') for p in params
         if not optimizer.state.get(p)],
        flush=True,
    )

    torch.set_rng_state(training_state['torch_rng'])
    torch.cuda.set_rng_state_all(training_state['cuda_rng'])
    del training_state

    print(
        f'RESUME_OK | saved_step={start_step} | '
        f'next_step={start_step+1} | target={args.steps} | '
        f'optimizer_states={restored}',
        flush=True,
    )

    train_data, val_data = OMXDataset(cache,'train',processor), OMXDataset(cache,'val',processor)
    loader = DataLoader(train_data, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=0)
    print(f'Train samples={len(train_data)}; validation samples={len(val_data)}', flush=True)

    def forward(batch):
        labels = batch['labels'].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = model(
                input_ids=batch['input_ids'].cuda(), attention_mask=batch['attention_mask'].cuda(),
                pixel_values=batch['pixel_values'].cuda().to(torch.bfloat16), labels=labels,
                output_hidden_states=True, use_cache=False, return_dict=True,
                proprio=batch['proprio'].cuda() if proprio is not None else None,
                proprio_projector=proprio, use_film=False,
            )
            shifted = labels[:,1:]
            mask = get_current_action_mask(shifted) | get_next_actions_mask(shifted)
            assert torch.all(mask.sum(1) == 48), 'Unexpected number of action slots'
            text_states = result.hidden_states[-1][:, n_patches:-1]
            assert text_states.shape[:2] == mask.shape
            selected = text_states[mask].reshape(1,48,hidden)
            prediction = head.predict_action(selected)
            target = batch['actions'].cuda()
            assert prediction.shape == target.shape == (1,8,6)
            loss = torch.nn.functional.l1_loss(prediction.float(),target.float())
        return loss

    def save(step):
        dest = out/f'step-{step:06d}'
        dest.mkdir()
        model.save_pretrained(dest/'lora_adapter', safe_serialization=True)
        processor.save_pretrained(dest/'processor')
        torch.save({'action_head': head.state_dict(),
                    'proprio_projector': proprio.state_dict() if proprio is not None else None}, dest/'heads.pt')
        torch.save({'step': step, 'optimizer': optimizer.state_dict(),
                    'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}, dest/'training_state.pt')
        print(f'Checkpoint saved: {dest}', flush=True)

    model.train()
    head.train()
    if proprio is not None:
        proprio.train()
    iterator = iter(loader)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    for step in range(start_step+1,args.steps+1):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        value = 0.0
        for _ in range(args.accum):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            loss = forward(batch)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            (loss/args.accum).backward()
            value += loss.detach().item()/args.accum
            del loss
        if step == start_step+1:
            for name,module in [('LoRA',model),('action_head',head),('proprio',proprio)]:
                if module is None:
                    continue
                grads = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
                assert grads and all(torch.isfinite(g).all() for g in grads), f'Invalid gradients: {name}'
                assert any(torch.count_nonzero(g).item() for g in grads), f'Zero gradients: {name}'
                print(f'Gradient check OK: {name}', flush=True)
        torch.nn.utils.clip_grad_norm_(params,1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter()-tick
        record = {'step':step, 'loss':value, 'seconds_per_optimizer_step':seconds,
                  'peak_allocated_GiB':torch.cuda.max_memory_allocated()/1024**3}
        print(json.dumps(record), flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        if step % args.save_every == 0 or step == args.steps:
            save(step)
    model.eval()
    head.eval()
    if proprio is not None:
        proprio.eval()
    losses = []
    with torch.no_grad():
        for i,batch in enumerate(val_loader):
            if i >= args.val_batches:
                break
            losses.append(forward(batch).item())
    validation = {'batches':len(losses),'mean_normalized_l1':float(np.mean(losses)),
                  'note':'Limited held-out episode check; does not measure robot success'}
    (out/'validation.json').write_text(json.dumps(validation,indent=2))
    print('Validation:', validation, flush=True)
    print('TRAINING FINISHED', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--resume',required=True)
    p.add_argument('--cache',required=True)
    p.add_argument('--out',default='runs/omx-smoke')
    p.add_argument('--model',default='openvla/openvla-7b')
    p.add_argument('--steps',type=int,default=10)
    p.add_argument('--accum',type=int,default=1)
    p.add_argument('--rank',type=int,default=16)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--save-every',type=int,default=500)
    p.add_argument('--val-batches',type=int,default=10)
    p.add_argument('--no-proprio',action='store_true')
    p.add_argument('--check-data',action='store_true')
    a = p.parse_args()
    assert a.steps > 0 and a.accum > 0 and a.rank > 0 and a.save_every > 0 and a.val_batches > 0
    if a.check_data:
        data_check(a.cache)
    else:
        train(a)
