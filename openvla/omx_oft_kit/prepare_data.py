"""Read this project's single-camera LeRobot v3 dataset without TensorFlow.

Writes a lossless RGB memmap plus original actions/state and episode indices.
No source dataset files are changed. A manifest is written only after validation.
"""
import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw


def rows_under(path):
    files = sorted(path.rglob('*.parquet'))
    if not files:
        raise ValueError(f'No parquet files: {path}')
    return pa.concat_tables([pq.read_table(p) for p in files]).to_pylist()


def prepare(root, out):
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(f'Output already exists; choose a new --out: {out}')
    info = json.loads((root / 'meta/info.json').read_text())
    assert info['codebase_version'] == 'v3.0'
    key = 'observation.images.image'
    videos = sorted((root / 'videos').rglob('*.mp4'))
    assert len(videos) == 1, 'This adapter explicitly supports this one-video dataset only'
    rows = sorted(rows_under(root / 'data'), key=lambda r: r['index'])
    eps = sorted(rows_under(root / 'meta/episodes'), key=lambda r: r['episode_index'])
    tasks = {int(r['task_index']): r['task'] for r in pq.read_table(root / 'meta/tasks.parquet').to_pylist()}
    n, fps = len(rows), float(info['fps'])
    assert n == info['total_frames'] and len(eps) == info['total_episodes']
    assert [r['index'] for r in rows] == list(range(n)), 'Global index must be contiguous'
    actions = np.asarray([r['action'] for r in rows], dtype=np.float32)
    states = np.asarray([r['observation.state'] for r in rows], dtype=np.float32)
    assert actions.shape == states.shape == (n, 6)
    assert np.isfinite(actions).all() and np.isfinite(states).all()
    episode = np.asarray([r['episode_index'] for r in rows], dtype=np.int64)
    task = np.asarray([r['task_index'] for r in rows], dtype=np.int64)
    assert set(task.tolist()) <= set(tasks)
    cursor, segments = 0, []
    prefix = f'videos/{key}'
    for ep in eps:
        ci, fi = int(ep[f'{prefix}/chunk_index']), int(ep[f'{prefix}/file_index'])
        expected_video = root / f'videos/{key}/chunk-{ci:03d}/file-{fi:03d}.mp4'
        assert expected_video == videos[0]
        start = round(float(ep[f'{prefix}/from_timestamp']) * fps)
        end = round(float(ep[f'{prefix}/to_timestamp']) * fps)
        length, eid = int(ep['length']), int(ep['episode_index'])
        assert start == cursor and end - start == length
        selected = rows[start:end]
        assert len(selected) == length
        assert [r['frame_index'] for r in selected] == list(range(length))
        assert all(r['episode_index'] == eid for r in selected)
        assert np.allclose([r['timestamp'] for r in selected], np.arange(length)/fps, atol=1e-4)
        segments.append({'id': eid, 'start': start, 'end': end})
        cursor = end
    assert cursor == n
    out.mkdir(parents=True)
    h, w, c = info['features'][key]['shape']
    print(f'Decoding {n} frames; RGB cache: {n*h*w*c/1024**3:.2f} GiB', flush=True)
    cache = np.lib.format.open_memmap(out/'images.npy', mode='w+', dtype=np.uint8, shape=(n,h,w,c))
    count = 0
    with av.open(str(videos[0])) as inp:
        stream = inp.streams.video[0]
        assert abs(float(stream.average_rate) - fps) < 1e-5
        assert (stream.height, stream.width) == (h,w)
        for frame in inp.decode(stream):
            assert count < n, 'Video has more frames than actions'
            assert frame.pts is not None and frame.time_base is not None
            assert abs(float(frame.pts * frame.time_base) - count/fps) < 0.01, 'Video PTS mismatch'
            cache[count] = frame.to_ndarray(format='rgb24')
            count += 1
            if count % 500 == 0:
                print(f'Decoded {count}/{n}', flush=True)
    assert count == n, f'Video/action frame mismatch: {count} != {n}'
    cache.flush()
    np.savez(out/'signals.npz', actions=actions, states=states, episode=episode, task=task)
    val_ids = [e['id'] for e in segments[-2:]]
    train_mask = ~np.isin(episode, val_ids)
    bounds = {}
    for name, values in [('action', actions), ('state', states)]:
        bounds[name] = {'min': values[train_mask].min(0).tolist(), 'max': values[train_mask].max(0).tolist()}
    # A contact sheet for all episode starts, midpoints and ends.
    sheet = Image.new('RGB', (3*240, len(segments)*200), '#ffffff')
    draw = ImageDraw.Draw(sheet)
    for y, ep in enumerate(segments):
        for x, idx in enumerate([ep['start'], (ep['start']+ep['end'])//2, ep['end']-1]):
            thumb = Image.fromarray(np.array(cache[idx])).resize((240,180))
            sheet.paste(thumb, (x*240, y*200))
            draw.text((x*240+3, y*200+182), f"episode {ep['id']} | frame {idx}", fill='black')
    sheet.save(out/'grounding_review.jpg', quality=90)
    manifest = {
        'source': str(root.resolve()), 'video': str(videos[0].relative_to(root)),
        'frames': n, 'fps': fps, 'image_shape': [h,w,c], 'action_dim': 6,
        'action_names': info['features']['action']['names'],
        'tasks': tasks, 'segments': segments, 'validation_episodes': val_ids,
        'normalization': 'train-only min/max to [-1,1]; constant dimensions map to zero',
        'bounds': bounds,
        'note': '6 recorded position channels; unit semantics retained, not converted. Visual correctness requires review.'
    }
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f'PREPARE OK | frames={n} episodes={len(eps)} action_dim=6', flush=True)
    print(f'Visual check: {out / "grounding_review.jpg"}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    prepare(a.root, a.out)
