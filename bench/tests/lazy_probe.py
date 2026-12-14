"""Diagnostics of LazyAdam-Exact on a normal training run (no change to the variant; LazyAdam is patched in process).

modes:
  oracle  Candidate-test verification. Every Gaussian is caught up before every forward pass, so the run
          follows the dense-equivalent trajectory and the rasterizer sees the true parameters. A shadow copy of
          means/scales/rotations keeps what FFGS would hold instead: the geometry as of each Gaussian's last catch-up
          (it is refreshed for the candidates of the step and for the Gaussians updated in the step). The candidate test
          runs on the shadow geometry. Counted per step: Gaussians that are visible with the true parameters but are not
          candidates. Also: the same count for tighter inflations (on the same shadow geometry), and the screen-space
          drift between shadow and true geometry of the non-candidates.
  gaps    Distribution of the catch-up length k = step - last_step of the candidates (every 10th step) and of all
          Gaussians at every global flush (long invisibility).
  mem     Peak allocated memory per iteration, split into training_iteration and the callbacks before it
          (densification etc.), plus optimizer-state sizes.

usage: python lazy_probe.py --mode oracle --variant combofull3_amp --scene garden --gpu 0 --out out.json
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True, choices=['oracle', 'gaps', 'mem'])
    parser.add_argument('--variant', required=True)
    parser.add_argument('--scene', default='garden')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--max-iter', type=int, default=None)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    args.out = str(Path(args.out).resolve())
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    sys.dont_write_bytecode = True
    bench = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(bench))
    from common import backend_dir, variant_dir
    sys.path.insert(0, str(backend_dir(args.variant)))
    if os.environ.get('FFGS_EXTRA_PYTHONPATH'):
        sys.path.insert(0, os.environ['FFGS_EXTRA_PYTHONPATH'])
    nerficg = variant_dir(args.variant) / 'nerficg'
    os.chdir(nerficg)
    sys.path.insert(0, str(nerficg / 'scripts'))
    sys.path.insert(0, str(nerficg / 'src'))
    import torch
    import yaml
    import run_bench
    import Framework

    cfg = run_bench.scene_config(args.variant, args.scene, args.seed, {})
    name = f'probe_{args.mode}_{args.variant}_{args.scene}_s{args.seed}'
    cfg['TRAINING']['MODEL_NAME'] = name
    cfg['TRAINING']['BACKUP']['FINAL_CHECKPOINT'] = False
    cfg['TRAINING']['BACKUP']['RENDER_TESTSET'] = False
    total_iters = cfg['TRAINING']['NUM_ITERATIONS']
    if args.max_iter:
        cfg['TRAINING']['NUM_ITERATIONS'] = min(total_iters, args.max_iter)
    cfg_path = nerficg / 'configs' / f'{name}.yaml'
    yaml.safe_dump(cfg, open(cfg_path, 'w'), sort_keys=False)
    Framework.setup(config_path=str(cfg_path), require_custom_config=True)
    from Implementations import Methods as MI
    from Implementations import Datasets as DI
    trainer = MI.get_training_instance(method='FasterGS', checkpoint=None)
    dataset = DI.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE, path=Framework.config.DATASET.PATH)
    import Methods.FasterGS.Trainer as T
    adam_modules = [m for n, m in list(sys.modules.items()) if n.endswith('torch_bindings.adam')]
    rec = {'it': -1, 'rows': [], 'events': [], 'drift': [], 'flushes': [], 'gap_rows': [], 'mem_rows': [], 'mem_info': []}

    # ---------------------------------------------------------------- oracle
    ALT = [(1.0, 0.0), (1.1, 4.0), (1.25, 8.0)]  # tighter inflations, evaluated on the same shadow geometry

    def install_oracle(mod):
        Lazy, _C = mod.LazyAdam, mod._C
        orig_flush, orig_step = Lazy.flush, getattr(Lazy.step, '__wrapped__', Lazy.step)
        st = {'shadow': None, 'internal': False, 'cand': None, 'alt': None, 'params': None, 'pending': []}

        def flush(self):
            orig_flush(self)
            if not st['internal']:
                st['shadow'] = None  # a global flush of FFGS: every Gaussian holds its true parameters

        def internal_flush(self):
            st['internal'] = True
            orig_flush(self)
            st['internal'] = False

        def candidates(self, S, settings, scale, pad, out):
            _C.lazy_candidates(S['means'], S['scales'], S['rot'], settings.w2c, out, settings.width, settings.height,
                               settings.focal_x, settings.focal_y, settings.center_x, settings.center_y,
                               settings.near_plane, settings.far_plane, scale, pad)
            return out.bool()

        def project(means, settings):
            W = settings.w2c.reshape(-1)[:12].view(3, 4)
            cam = means @ W[:, :3].T + W[:, 3]
            z = cam[:, 2]
            return torch.stack([cam[:, 0] / z * settings.focal_x + settings.center_x, cam[:, 1] / z * settings.focal_y + settings.center_y], 1), z

        @torch.no_grad()
        def prepare_forward(self, means, scales, rotations, settings):
            if not self.exact or self.step_count == 0:
                return
            self._ensure_last_step()
            n = self.n_gaussians()
            internal_flush(self)  # true (dense-equivalent) parameters for every Gaussian
            S = st['shadow']
            if S is None or S['means'].shape[0] != n:
                S = st['shadow'] = {'means': means.detach().clone(), 'scales': scales.detach().clone(), 'rot': rotations.detach().clone(),
                                    't': torch.full((n,), self.step_count, dtype=torch.int32, device='cuda')}
                st['buf'] = torch.zeros(n, dtype=torch.uint8, device='cuda')
            st['alt'] = [candidates(self, S, settings, s, p, st['buf']).clone() for s, p in ALT]
            cand = candidates(self, S, settings, self.extent_scale, self.extent_pad, st['buf']).clone()
            if rec['it'] % 10 == 0:
                lag = ~cand
                if lag.any():
                    k = (self.step_count - S['t'])[lag]
                    pix_s, z_s = project(S['means'][lag], settings)
                    pix_t, z_t = project(means[lag], settings)
                    near = 0.5 * settings.near_plane
                    w, h = settings.width, settings.height
                    ok = (z_s > near) & (z_t > near) & (pix_t[:, 0] > -0.5 * w) & (pix_t[:, 0] < 1.5 * w) & (pix_t[:, 1] > -0.5 * h) & (pix_t[:, 1] < 1.5 * h)
                    d = (pix_t - pix_s).norm(dim=1)[ok]
                    growth = (scales[lag] - S['scales'][lag]).max(dim=1).values.exp()
                    world = (means[lag] - S['means'][lag]).norm(dim=1)
                    if d.numel() == 0:
                        d = torch.zeros(1, device='cuda')
                    rec['drift'].append(torch.stack([torch.tensor(float(rec['it']), device='cuda'), lag.sum().float(), k.max().float(), k.float().mean(),
                                                     d.max(), d.mean(), (d > 1).sum().float(), (d > 4).sum().float(), (d > 16).sum().float(),
                                                     growth.max(), (growth > 1.1).sum().float(), (growth > 1.5).sum().float(), world.max()]))
            # FFGS catches the candidates up before rendering: their stored geometry is now the true one
            S['means'][cand] = means[cand]
            S['scales'][cand] = scales[cand]
            S['rot'][cand] = rotations[cand]
            S['t'][cand] = self.step_count
            st['cand'], st['params'], st['settings'] = cand, (means, scales, rotations), settings

        @torch.no_grad()
        def pre_step(self):
            cand = st['cand']
            vis = None
            if cand is not None and self.step_count > 0 and self.visibility_buffer().shape[0] == cand.shape[0]:
                vis = self.visibility_buffer().bool().clone()  # filled by the backward pass of this step (true parameters)
                missed = vis & ~cand
                row = [torch.tensor(float(rec['it']), device='cuda'), torch.tensor(float(cand.shape[0]), device='cuda'), cand.sum().float(), vis.sum().float(), missed.sum().float()]
                row += [(vis & ~a).sum().float() for a in st['alt']]
                st['pending'].append(torch.stack(row))
                if len(rec['events']) < 200 and bool(missed.any()):
                    S = st['shadow']
                    means = st['params'][0]
                    idx = missed.nonzero().flatten()[:20]
                    pix_s, z_s = project(S['means'][idx], st['settings'])
                    pix_t, z_t = project(means[idx], st['settings'])
                    rec['events'].append({'iteration': rec['it'], 'n_missed': int(missed.sum()), 'lag': (self.step_count - S['t'][idx]).tolist(),
                                          'pix_shadow': pix_s.tolist(), 'pix_true': pix_t.tolist(), 'z_shadow': z_s.tolist(), 'z_true': z_t.tolist(),
                                          'width': st['settings'].width, 'height': st['settings'].height})
            return vis, cand

        @torch.no_grad()
        def post_step(self, vis, cand):
            if vis is not None:
                S = st['shadow']
                upd = vis & cand  # updated in this step by FFGS as well (missed ones stay lagging, so they keep counting)
                means, scales, rotations = st['params']
                S['means'][upd] = means[upd]
                S['scales'][upd] = scales[upd]
                S['rot'][upd] = rotations[upd]
                S['t'][upd] = self.step_count
            st['cand'] = None
            if len(st['pending']) >= 100:
                rec['rows'] += torch.stack(st['pending']).tolist()
                st['pending'].clear()

        def step(self):
            vis, cand = pre_step(self)
            orig_step(self)
            post_step(self, vis, cand)

        Lazy.flush, Lazy.prepare_forward, Lazy.step = flush, prepare_forward, step
        rec['oracle_state'] = st

    # ---------------------------------------------------------------- gaps
    def install_gaps(mod):
        Lazy = mod.LazyAdam
        orig_flush, orig_prepare = Lazy.flush, Lazy.prepare_forward
        edges = None

        def hist(k):
            nonlocal edges
            if edges is None:
                edges = torch.tensor([1, 2, 11, 101, 1001, 10001], device='cuda')
            return torch.bincount(torch.bucketize(k, edges, right=True), minlength=7)

        def flush(self):
            if self.last_step is not None and self.flushed_step != self.step_count and self.last_step.shape[0] == self.n_gaussians():
                k = self.step_count - self.last_step
                rec['flushes'].append({'iteration': rec['it'], 'step': self.step_count, 'n': int(k.numel()), 'max_k': int(k.max()),
                                       'mean_k': float(k.float().mean()), 'hist': hist(k).tolist()})
            orig_flush(self)

        def prepare_forward(self, means, scales, rotations, settings):
            ls = None
            if rec['it'] % 10 == 0 and self.exact and self.step_count > 0 and self.last_step is not None and self.last_step.shape[0] == self.n_gaussians():
                ls = self.last_step.clone()
            orig_prepare(self, means, scales, rotations, settings)
            if ls is not None:
                cand = self.candidates.bool()
                k = (self.step_count - ls)[cand]
                rec['gap_rows'].append(torch.cat([torch.tensor([rec['it'], ls.numel(), int(k.numel())], device='cuda'), k.max().view(1), hist(k)]).tolist())

        Lazy.flush, Lazy.prepare_forward = flush, prepare_forward

    for m in adam_modules:
        if args.mode == 'oracle':
            install_oracle(m)
        elif args.mode == 'gaps':
            install_gaps(m)

    # ---------------------------------------------------------------- training loop hook
    orig_iter = T.FasterGSTrainer.training_iteration
    MiB = 2 ** 20

    def opt_info(gs):
        opt = gs.optimizer
        info = {'n': int(gs.means.shape[0]), 'allocated': torch.cuda.memory_allocated()}
        par = mom = 0
        dtypes = set()
        for g in opt.param_groups:
            p = g['params'][0]
            par += p.numel() * p.element_size()
            stt = opt.state.get(p, {})
            for key in ('exp_avg', 'exp_avg_sq'):
                if key in stt:
                    mom += stt[key].numel() * stt[key].element_size()
                    dtypes.add(str(stt[key].dtype))
        info.update({'param_bytes': par, 'moment_bytes': mom, 'moment_dtypes': sorted(dtypes)})
        return info

    def training_iteration(self, iteration, ds):
        rec['it'] = iteration
        if args.mode == 'mem':
            pre = torch.cuda.max_memory_allocated()  # callbacks since the end of the last training_iteration
            alloc = torch.cuda.memory_allocated()
            dt = None
            if iteration % 50 == 0 or iteration in (14901, 14999, 15001, 20000, 29999):
                info = opt_info(self.model.gaussians)
                info['iteration'] = iteration
                rec['mem_info'].append(info)
            torch.cuda.reset_peak_memory_stats()
            orig_iter(self, iteration, ds)
            it_peak = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            rec['mem_rows'].append((iteration, pre, alloc, it_peak, int(self.model.gaussians.means.shape[0])))
            return
        orig_iter(self, iteration, ds)

    for attr in ['callback_type', 'active', 'priority', 'start_iteration', 'end_iteration', 'iteration_stride']:
        setattr(training_iteration, attr, getattr(orig_iter, attr))
    training_iteration.__name__ = 'training_iteration'
    T.FasterGSTrainer.training_iteration = training_iteration
    if args.mode == 'mem':
        torch.cuda.reset_peak_memory_stats()
    trainer.run(dataset)

    out = {'args': vars(args)}
    if args.mode == 'oracle':
        st = rec['oracle_state']
        if st['pending']:
            rec['rows'] += torch.stack(st['pending']).tolist()
        out['columns'] = ['iteration', 'n', 'n_candidates', 'n_visible', 'missed'] + [f'missed_{s}x_{p}px' for s, p in ALT]
        out['rows'] = rec['rows']
        out['drift_columns'] = ['iteration', 'n_lagging', 'max_k', 'mean_k', 'max_px', 'mean_px', 'n_gt1px', 'n_gt4px', 'n_gt16px', 'max_growth', 'n_growth_gt1.1', 'n_growth_gt1.5', 'max_world']
        out['drift'] = torch.stack(rec['drift']).tolist() if rec['drift'] else []
        out['events'] = rec['events']
    elif args.mode == 'gaps':
        out['gap_columns'] = ['iteration', 'n', 'n_candidates', 'max_k', 'k0', 'k1', 'k2_10', 'k11_100', 'k101_1000', 'k1001_10000', 'k_gt10000']
        out['gap_rows'] = rec['gap_rows']
        out['flushes'] = rec['flushes']
    else:
        out['mem_columns'] = ['iteration', 'peak_before_iteration', 'allocated_at_start', 'peak_in_iteration', 'n']
        out['mem_rows'] = rec['mem_rows']
        out['mem_info'] = rec['mem_info']
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w'))
    print(f'wrote {args.out}')
    sys.stdout.flush()
    Framework.teardown()


if __name__ == '__main__':
    main()
