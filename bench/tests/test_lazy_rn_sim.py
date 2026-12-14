"""Does round-to-nearest bfloat16 storage of Adam's second moment still bias v under the *lazy* update of FFGS?

Emulates the storage format only (all arithmetic in float32): an element is updated only in steps where it is visible;
on reappearance the k-1 skipped decays are applied at once (v *= beta2^(k-1)), then the regular update. Reference:
float32 dense Adam (identical to float32 lazy Adam, since skipped steps have zero gradient). Same setting as
test_lazy_sr.py: visibility probability 5%..65% per element, log-uniform gradient scales, final flush after T steps.
Also runs the dense bf16 variants for comparison (the original HalfMoments-SR unit test used the dense kernel).

usage: python test_lazy_rn_sim.py [--gpu 4] [--steps 3000]
"""
import argparse, os


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--steps', type=int, default=3000)
    a = ap.parse_args()
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'; os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    import torch
    torch.manual_seed(0)
    dev = 'cuda'; N, T, b2 = 1 << 18, a.steps, 0.999
    p_vis = torch.rand(N, device=dev) * 0.6 + 0.05
    scale = 10.0 ** (-8.0 + 6.0 * torch.rand(N, device=dev))

    def rn(x): return x.to(torch.bfloat16).float()

    def sr(x):
        bits = x.view(torch.int32)
        u = torch.randint(0, 1 << 16, x.shape, device=dev, dtype=torch.int32)
        return ((bits + u) & ~0xFFFF).view(torch.float32)

    store = {'fp32': lambda x: x, 'bf16-RN': rn, 'bf16-SR': sr}
    ref = torch.zeros(N, device=dev)
    v = {f'{mode}/{s}': torch.zeros(N, device=dev) for mode in ('dense', 'lazy') for s in store}
    last = torch.zeros(N, device=dev)  # last step at which the lazy element was updated
    gen = torch.Generator(device=dev); gen.manual_seed(1)
    for t in range(1, T + 1):
        vis = torch.rand(N, device=dev, generator=gen) < p_vis
        g = torch.where(vis, torch.randn(N, device=dev, generator=gen) * scale, torch.zeros(N, device=dev))
        ref = b2 * ref + (1 - b2) * g * g
        for s, f in store.items():
            k = f'dense/{s}'; v[k] = f(b2 * v[k] + (1 - b2) * g * g)
            k = f'lazy/{s}'
            caught = torch.where(vis, f(v[k] * b2 ** (t - 1 - last)), v[k])          # catch up the skipped decays at once
            v[k] = torch.where(vis, f(b2 * caught + (1 - b2) * g * g), v[k])
        last = torch.where(vis, torch.full_like(last, t), last)
    for s, f in store.items():                                                      # final flush of the lazy elements
        k = f'lazy/{s}'; v[k] = f(v[k] * b2 ** (T - last))
    ok = ref > 0
    print(f'{"storage":18s} {"mean bias of v":>15s} {"spread (std)":>13s}')
    for k, x in v.items():
        r = x[ok] / ref[ok] - 1
        print(f'{k:18s} {100 * r.mean().item():14.1f}% {100 * r.std().item():12.1f}%')


if __name__ == '__main__':
    main()
