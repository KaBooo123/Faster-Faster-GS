"""Runs the official 3DGS training (train.training, unmodified) with a given seed and measures it like NeRFICG does.

The training time excludes scene loading (images are uploaded to VRAM there, as in Faster-GS) and saving the final
point cloud; the tqdm progress bar, densification and everything else inside the official loop are included.
Peak VRAM is torch.cuda.max_memory_allocated over the whole training, so it includes the preloaded images.
Testing during training is disabled (--test_iterations -1), as in the Faster-GS benchmark.

usage: <venv python> train_3dgs_timed.py <gaussian-splatting repo> <seed> <out.json> <train.py arguments...>
"""
import json
import os
import random
import sys
import time

repo, seed, out_json, rest = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
sys.path.insert(0, repo)
os.chdir(repo)
sys.argv = ['train.py'] + rest

from argparse import ArgumentParser  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import train as T  # noqa: E402
from arguments import ModelParams, OptimizationParams, PipelineParams  # noqa: E402

# same arguments and defaults as the __main__ block of train.py; the network viewer is never started
parser = ArgumentParser(description='Training script parameters')
lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
parser.add_argument('--debug_from', type=int, default=-1)
parser.add_argument('--detect_anomaly', action='store_true', default=False)
parser.add_argument('--test_iterations', nargs='+', type=int, default=[-1])
parser.add_argument('--save_iterations', nargs='+', type=int, default=[])
parser.add_argument('--quiet', action='store_true')
parser.add_argument('--checkpoint_iterations', nargs='+', type=int, default=[])
parser.add_argument('--start_checkpoint', type=str, default=None)
args = parser.parse_args(sys.argv[1:])
args.save_iterations.append(args.iterations)
T.safe_state(args.quiet)
# safe_state seeds everything with 0; reseed with the requested seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.autograd.set_detect_anomaly(args.detect_anomaly)

timers = {'scene_s': 0.0, 'save_s': 0.0}
holder = {}


class TimedScene(T.Scene):
    def __init__(self, *a, **k):
        t = time.perf_counter()
        super().__init__(*a, **k)
        torch.cuda.synchronize()
        timers['scene_s'] += time.perf_counter() - t

    def save(self, *a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        super().save(*a, **k)
        timers['save_s'] += time.perf_counter() - t


class CapturedGaussianModel(T.GaussianModel):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        holder['gaussians'] = self


T.Scene = TimedScene
T.GaussianModel = CapturedGaussianModel
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t0 = time.perf_counter()
T.training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations,
           args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
torch.cuda.synchronize()
total = time.perf_counter() - t0
res = {
    'train_s': total - timers['scene_s'] - timers['save_s'], 'total_s': total, **timers,
    'vram_alloc_bytes': torch.cuda.max_memory_allocated(), 'vram_reserved_bytes': torch.cuda.max_memory_reserved(),
    'n_gaussians': int(holder['gaussians'].get_xyz.shape[0]), 'seed': seed, 'optimizer_type': args.optimizer_type,
    'sparse_adam_available': T.SPARSE_ADAM_AVAILABLE, 'fused_ssim_available': T.FUSED_SSIM_AVAILABLE,
}
with open(out_json, 'w') as f:
    json.dump(res, f, indent=2)
print('timed training:', json.dumps(res))
