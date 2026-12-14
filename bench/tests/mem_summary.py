"""Summary of the memory probe (lazy_probe.py --mode mem): where the peak is and the steady state after densification.

usage: python mem_summary.py [directory with mem_<variant>_<scene>.json, default results/probe]
"""
import json, os, sys
DIR = sys.argv[1] if len(sys.argv) > 1 else 'results/probe'
G = 2 ** 30
S = ['bicycle', 'flowers', 'garden', 'stump', 'treehill', 'room', 'counter', 'kitchen', 'bonsai', 'truck', 'train', 'drjohnson', 'playroom']
tot = {}
print('scene      var   data  | peak(all) at it [phase]      | densify-phase peak: callbacks / iteration | after 15k: peak  alloc-at-start | N final | moments fp32 at start of it (count/50-sampled) | mom bytes/G late')
for sc in S:
    for var in ['baseline_amp', 'combofull3_amp']:
        f = os.path.join(DIR, f'mem_{var}_{sc}.json')
        if not os.path.exists(f):
            continue
        d = json.load(open(f)); r = d['mem_rows']; info = d['mem_info']
        data = r[0][2]  # allocated at the start of iteration 0: preloaded images + initial model
        pk_cb = max(r, key=lambda x: x[1]); pk_it = max(r, key=lambda x: x[3])
        overall = max(pk_cb[1], pk_it[3])
        where = ('callbacks', pk_cb[0]) if pk_cb[1] >= pk_it[3] else ('iteration', pk_it[0])
        late = [x for x in r if x[0] >= 15001]
        late_peak = max(max(x[1], x[3]) for x in late); late_alloc = max(x[2] for x in late)
        dens = [x for x in r if x[0] < 15000]
        fp32 = sum(1 for i in info if 'torch.float32' in i['moment_dtypes']); li = [i for i in info if i['iteration'] >= 20000][0]
        tot.setdefault(var, []).append((overall, late_peak, late_alloc, data, r[-1][4]))
        print(f'{sc:10s} {var[:4]:5s} {data/G:5.2f} | {overall/G:5.2f} at {where[1]:5d} [{where[0]:9s}] | {max(x[1] for x in dens)/G:5.2f} / {max(x[3] for x in dens)/G:5.2f} | {late_peak/G:5.2f} {late_alloc/G:5.2f} | {r[-1][4]/1e6:.2f}M | {fp32}/{len(info)} | {li["moment_bytes"]/li["n"]:.0f} B, params {li["param_bytes"]/li["n"]:.0f} B, dtypes {li["moment_dtypes"]}')
for var, v in tot.items():
    n = len(v)
    print(f'{var}: {n} scenes | overall peak {sum(x[0] for x in v)/n/G:.2f} | after-15k peak {sum(x[1] for x in v)/n/G:.2f} | after-15k allocated {sum(x[2] for x in v)/n/G:.2f} | data {sum(x[3] for x in v)/n/G:.2f} | minus data: peak {sum(x[0]-x[3] for x in v)/n/G:.2f}, late peak {sum(x[1]-x[3] for x in v)/n/G:.2f}, late alloc {sum(x[2]-x[3] for x in v)/n/G:.2f}')
