"""Figure 1 of the paper: per-iteration time of Faster-GS and FFGS split into five stages.

Reads the nsys captures written by fig2_nsys.sh (fig2_<variant>_<scene>.<k>.sqlite, k = 1..3 for iterations
500 / 5000 / 20000) and stores {variant: {iteration: {scene: stages}}} in out/fig2_data.json.

Stages (ms per iteration, mean over the 50 captured iterations after dropping the ones that also ran a periodic
callback such as densification or Morton ordering, see analyze_nsys.summarize):
  fwd        every kernel inside the rasterizer forward (preprocess, sorting, blend forward, memsets)
  loss       loss forward and its backward (outside the rasterizer backward)
  bwd        every kernel inside the rasterizer backward (blend backward, preprocess backward, autograd adds)
  bwd_fused  the part of bwd that is the preprocess backward of FFGS, which also runs the SH rest Adam update
  opt        Adam step plus the LazyAdam-Exact catch-up before rendering and anything outside the ranges above
  idle       iteration period minus GPU busy time: the GPU waits for the CPU

usage: python fig2_stages.py [--iters 500,5000,20000] [--scenes bicycle,garden,kitchen,bonsai] [--variants baseline,combofull3]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import analyze_nsys as A

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out' / 'fig2_data.json'
FUSED_SH = {'combofull3', 'combofull3_amp'}  # variants whose preprocess backward also performs the SH rest Adam update


def stage_of(name, t, ranges):
    # backward kernels first: FFGS's preprocess_backward_cu carries the fused SH Adam in its template arguments
    if 'preprocess_backward' in name:
        return 'prebwd'
    if 'blend_backward' in name:
        return 'bwd'
    if re.search(r'lazy_|adam', name):
        return 'opt'
    if A.inside(t, ranges['raster_bwd']):
        return 'prebwd' if 'preprocess_backward' in name else 'bwd'
    if A.inside(t, ranges['raster_fwd']):
        return 'fwd'
    if A.inside(t, ranges['loss_fwd']) or A.inside(t, ranges['backward']):
        return 'loss'
    return 'opt'


def summarize(db_path, fused):
    gpu, ranges = A.load(db_path)
    iters = sorted(ranges['iter'])
    per = []
    for (s, _, label), (s_next, _, _) in zip(iters[:-1], iters[1:]):
        items = [g for g in gpu if s <= g[3] < s_next]
        st = defaultdict(float)
        for gs, ge, name, t in items:
            st[stage_of(name, t, ranges)] += (ge - gs) / 1e6
        wall = (s_next - s) / 1e6
        busy = A.busy_union([(max(g[0], s), min(g[1], s_next)) for g in items if g[1] > s]) / 1e6
        st['idle'] = max(0.0, wall - busy)
        st['wall'] = wall
        per.append((int(label.split(' ')[1]), st))
    walls = sorted(p['wall'] for _, p in per)
    med = walls[len(walls) // 2]
    kept = [p for _, p in per if p['wall'] <= 2.0 * med]
    mean = {k: sum(p.get(k, 0.0) for p in kept) / len(kept) for k in ('fwd', 'loss', 'bwd', 'prebwd', 'opt', 'idle', 'wall')}
    out = {'fwd': mean['fwd'], 'loss': mean['loss'], 'bwd': mean['bwd'] + mean['prebwd'], 'opt': mean['opt'], 'idle': mean['idle'],
           'wall': mean['wall'], 'n_iters': len(kept), 'first_iter': per[0][0]}
    out['bwd_fused'] = mean['prebwd'] if fused else 0.0
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--iters', default='500,5000,20000')
    p.add_argument('--scenes', default='bicycle,garden,kitchen,bonsai')
    p.add_argument('--variants', default='baseline,combofull3')
    p.add_argument('--suffix', default='')  # file-name suffix of the captures, e.g. _g1 for another GPU
    p.add_argument('--gpu-key', default='blackwell')  # blackwell | a100 | a6000
    a = p.parse_args()
    iters = a.iters.split(',')
    data = {'ms': {}}
    for v in a.variants.split(','):
        vk = v.removesuffix('_amp')  # Ampere builds are the same commits
        data['ms'][vk] = {}
        for sc in a.scenes.split(','):
            for k, it in enumerate(iters, 1):
                db = HERE / 'nsys' / f'fig2_{v}_{sc}{a.suffix}.{k}.sqlite'
                if not db.exists():
                    continue
                res = summarize(str(db), v in FUSED_SH)
                data['ms'][vk].setdefault(it, {})[sc] = res
                print(f"{v:10s} {sc:8s} iter {it:>5s}: wall {res['wall']:.2f} = fwd {res['fwd']:.2f} loss {res['loss']:.2f} "
                      f"bwd {res['bwd']:.2f} (fused {res['bwd_fused']:.2f}) opt {res['opt']:.2f} idle {res['idle']:.2f}")
    d = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {}
    # merge per variant, so a later capture of another variant (e.g. FasterGSFused) does not drop earlier ones
    new = {v: m for v, m in data['ms'].items() if m}
    if a.gpu_key == 'blackwell':
        d['fig2_data'] = {'ms': {**((d.get('fig2_data') or {}).get('ms') or {}), **new}}
    else:
        old = (d.setdefault('fig2_gpu', {}).get(a.gpu_key) or {}).get('ms') or {}
        d['fig2_gpu'][a.gpu_key] = {'ms': {**old, **new}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
