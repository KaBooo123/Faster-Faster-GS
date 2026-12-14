"""Benchmarks the external baselines of Table 1 / Table 4 and records them in the same registry as the Faster-GS variants.

  3dgs    official 3DGS (graphdeco-inria/gaussian-splatting, main) with its original rasterizer
  taming  the same code with the 3dgs_accel rasterizer (Taming-3DGS drop-in), default Adam: only the parts that do
          not change quality, i.e. Taming-3DGS-dagger in the Faster-GS paper

Each run: timed training (ext/train_3dgs_timed.py), test-set rendering with the official render.py, metrics with
eval_images.py (same code as NeRFICG), then the point cloud is deleted. Settings follow the official full_eval.py:
--eval (every 8th image is a test view), images_4 for outdoor and images_2 for indoor Mip-NeRF360 scenes, native
resolution for Tanks and Temples and Deep Blending. Fused SSIM is used by both (installed in each venv).

usage: python run_external.py 3dgs,taming [--scenes all13] [--seeds 0,1,2] [--gpu 0]
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from common import (BENCH, DEEPBLENDING, GPU_INDEX, OUTDOOR, PYTHON, ROOT, TANDT, append_registry, git, load_registry,
                    stable_hash)
from run_bench import gpu_busy, gpu_name, parse_scenes, telemetry_summary

BASE = ROOT / 'baselines'
REPO = BASE / 'gaussian-splatting'
METHODS = {
    '3dgs': {'venv': BASE / 'venv_3dgs', 'rasterizer': REPO / 'submodules' / 'diff-gaussian-rasterization'},
    'taming': {'venv': BASE / 'venv_taming', 'rasterizer': BASE / 'dgr_3dgs_accel'},
}


def scene_args(scene: str) -> tuple[Path, list[str]]:
    if scene in TANDT:
        return ROOT / 'dataset' / 'tandt_db' / 'tandt' / scene, []
    if scene in DEEPBLENDING:
        return ROOT / 'dataset' / 'tandt_db' / 'db' / scene, []
    return ROOT / 'dataset' / 'mipnerf360' / scene, ['-i', 'images_4' if scene in OUTDOOR else 'images_2']


def ext_hash(venv: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(venv.rglob('*.so')):
        h.update(f.name.encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


def run_env(gpu: int) -> dict:
    env = dict(os.environ)
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env.pop('PYTHONPATH', None)
    hub = ROOT / 'variants' / 'baseline' / 'nerficg' / '.cache'  # already holds the VGG weights used by LPIPS
    if hub.exists():
        env.setdefault('FFGS_TORCH_HUB', str(hub))
    return env


def run_one(method: str, scene: str, seed: int, gpu: int) -> dict | None:
    m = METHODS[method]
    py = str(m['venv'] / 'bin' / 'python')
    data, extra = scene_args(scene)
    train_args = ['-s', str(data), '--eval', *extra, '--quiet', '--optimizer_type', 'default']
    key = {'variant': method, 'commit': git(['rev-parse', 'HEAD'], REPO), 'rasterizer_commit': git(['rev-parse', 'HEAD'], m['rasterizer']),
           'config': stable_hash(train_args[2:]), 'scene': scene, 'seed': seed, 'gpu': gpu_name(gpu), 'ext_hash': ext_hash(m['venv'])}
    for e in load_registry():
        if all(e.get(k) == v for k, v in key.items()):
            print(f'[skip] {method} {scene} seed {seed}: already recorded')
            return None
    while gpu_busy(gpu):
        print(f'[wait] GPU {gpu} is in use by another process, waiting 60 s')
        time.sleep(60)
    stamp = f'{datetime.datetime.now():%Y%m%d_%H%M%S}'
    out = BASE / 'output' / method / f'{scene}_s{seed}_{stamp}'
    out.mkdir(parents=True)
    log_path = BENCH / 'logs' / f'ext_{method}_{scene}_s{seed}_{stamp}.log'
    telemetry_path = log_path.with_suffix('.gpu.csv')
    print(f'[run] {method} {scene} seed {seed} -> {log_path}')
    t0 = time.time()
    loads, stop = [], threading.Event()

    def sample_load():
        while not stop.wait(10.0):
            loads.append(os.getloadavg()[0])

    threading.Thread(target=sample_load, daemon=True).start()
    env = run_env(gpu)
    timing = out / 'timing.json'
    with open(telemetry_path, 'w') as tel, open(log_path, 'w') as log:
        telemetry = subprocess.Popen(['nvidia-smi', '-i', str(gpu), '--query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,'
                                      'utilization.gpu,clocks_throttle_reasons.active', '--format=csv,noheader,nounits', '-lms', '2000'],
                                     stdout=tel, stderr=subprocess.DEVNULL)
        r = subprocess.run([py, str(BENCH / 'ext' / 'train_3dgs_timed.py'), str(REPO), str(seed), str(timing), *train_args, '-m', str(out)],
                           env=env, stdout=log, stderr=subprocess.STDOUT)
        telemetry.terminate()
        stop.set()
        if r.returncode == 0:
            r = subprocess.run([py, 'render.py', '-m', str(out), '--skip_train', '--quiet'], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode == 0:
            test_dir = out / 'test' / 'ours_30000'
            r = subprocess.run([str(PYTHON), str(BENCH / 'eval_images.py'), str(test_dir / 'renders'), str(test_dir / 'gt'), '--gpu', str(gpu),
                                '--out', str(out / 'metrics.json')], env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(f'[fail] {method} {scene} seed {seed}, see {log_path}')
        return None
    res = json.loads(timing.read_text())
    metrics = json.loads((out / 'metrics.json').read_text())
    shutil.rmtree(out / 'point_cloud', ignore_errors=True)  # ~0.2-1 GB per run; metrics and renders are kept
    entry = {**key, 'train_s': res['train_s'], 'total_s': res['total_s'], 'scene_s': res['scene_s'], 'save_s': res['save_s'],
             'vram_alloc_bytes': res['vram_alloc_bytes'], 'vram_reserved_bytes': res['vram_reserved_bytes'], 'n_gaussians': res['n_gaussians'],
             'psnr': metrics['psnr'], 'ssim': metrics['ssim'], 'lpips': metrics['lpips'], 'n_test_images': metrics['n_images'],
             'train_args': train_args, 'output_dir': str(out), 'log': str(log_path), 'gpu_index': gpu,
             **telemetry_summary(telemetry_path), 'load_mean': sum(loads) / max(len(loads), 1), 'load_max': max(loads, default=0.0),
             'wall_s': time.time() - t0, 'finished': f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}'}
    append_registry(entry)
    print(f'[done] {method} {scene} s{seed}: PSNR {entry["psnr"]:.2f} SSIM {entry["ssim"]:.3f} LPIPS {entry["lpips"]:.3f} '
          f'train {entry["train_s"]:.1f}s VRAM {entry["vram_alloc_bytes"] / 2**30:.2f}GiB #Gs {entry["n_gaussians"]:,}')
    return entry


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('methods', help='comma-separated, e.g. 3dgs,taming (interleaved per scene in rotating order)')
    parser.add_argument('--scenes', default='all13')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--gpu', type=int, default=GPU_INDEX)
    args = parser.parse_args()
    methods = args.methods.split(',')
    if any(m not in METHODS for m in methods):
        sys.exit(f'unknown method in {methods}; choose from {sorted(METHODS)}')
    k = 0
    for seed in [int(s) for s in args.seeds.split(',')]:
        for scene in parse_scenes(args.scenes):
            for m in methods[k % len(methods):] + methods[:k % len(methods)]:
                run_one(m, scene, seed, args.gpu)
                sys.stdout.flush()
            k += 1
