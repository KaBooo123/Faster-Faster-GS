"""Creates the Full - X leave-one-out variants of FFGS (commit a8138a4) for the leave-one-out ablation (Table 6 of the paper).

Each variant removes one method; methods that build on it are removed with it:
  fullx_syncfree    no cached camera tensors, generic loss path without the zero-weight shortcut (FusedLoss still runs)
  fullx_fusedloss   loss through the generic L1 + fused DSSIM path (the SyncFree shortcut stays)
  fullx_leanloop    revert of LeanLoop (b20614a)
  fullx_warpsync    revert of WarpSync (c31e649)
  fullx_lazyexact   dense fused Adam instead of LazyAdam-Exact, so WarpLazy and FusedShAdam go too; HalfMoments-SR is
                    kept in its dense form (ec0dcac, ab6bf7b)
  fullx_halfmomsr   float32 Adam moments in the lazy kernels
  fullx_warplazy    revert of FusedShAdam (a8138a4) and WarpLazy (05a5586)
  fullx_fusedsh     revert of FusedShAdam (a8138a4)
  fullx_host        SyncFree, FusedLoss and LeanLoop removed together (experiment E6)
The existing cfnols (- LeanShuffle - BwdHoist) and cfnobh (- BwdHoist) complete the table.

usage: python make_fullx.py [names...]
"""
import subprocess
import sys

from common import method_dir, variant_dir

BASE = 'a8138a4'


def sh(args, cwd):
    subprocess.run(args, cwd=cwd, check=True)


def replace(path, old, new):
    s = path.read_text()
    if old not in s:
        raise SystemExit(f'{path}: pattern not found: {old[:70]!r}')
    path.write_text(s.replace(old, new, 1))


def cut(path, start, end):
    """removes the text from the line starting with `start` up to (not including) the line starting with `end`"""
    s = path.read_text()
    i, j = s.index(start), s.index(end)
    path.write_text(s[:i] + s[j:])


def syncfree(d):
    replace(d / 'Renderer.py', 'settings = self.cached_training_settings(view, bg_color)  # Faster-GS+SyncFree: no per-iteration camera upload',
            'settings = extract_settings(view, self.model.gaussians.active_sh_bases, bg_color, self.PROPER_ANTIALIASING)')
    cut(d / 'Renderer.py', '    def cached_training_settings(', '    def render_image_training(')
    cut(d / 'Loss.py', '        if not self.activate_logging:\n            # Faster-GS+SyncFree', '        return super().forward({')


def fusedloss(d):
    cut(d / 'Loss.py', '        weights = {item.name: item.weight for item in self.loss_metrics}', '        if not self.activate_logging:\n            # Faster-GS+SyncFree')
    replace(d / 'Loss.py', 'from Methods.FasterGS.FasterGSCudaBackend import fused_l1_dssim\n', '')


def lazyexact(d):
    sh(['git', 'cherry-pick', '-n', 'ec0dcac', 'ab6bf7b'], d)
    replace(d / 'Model.py', """        self.optimizer = LazyAdam(param_groups, lr=0.0, eps=1e-15, num_steps=training_wrapper.NUM_ITERATIONS,
                                  lr_schedules={'means': self.lr_means_scheduler}, exact=True)""",
            "        self.optimizer = FusedAdam(param_groups, lr=0.0, eps=1e-15)  # Full - LazyAdam-Exact: dense fused Adam (bfloat16 moments, SR)")


def halfmomsr(d):
    replace(d / 'FasterGSCudaBackend/FasterGSCudaBackend/torch_bindings/adam.py', 'self.moment_dtypes = (torch.bfloat16, torch.bfloat16)',
            'self.moment_dtypes = (torch.float32, torch.float32)  # Full - HalfMoments-SR')


def host(d):
    fusedloss(d)  # first: its cut ends at the SyncFree block that syncfree() removes
    syncfree(d)
    sh(['git', 'revert', '--no-commit', 'b20614a'], d)


VARIANTS = {
    'fullx_syncfree': ('Full - SyncFree: per-iteration camera upload and generic loss path again', syncfree),
    'fullx_fusedloss': ('Full - FusedLoss: generic L1 + fused DSSIM loss', fusedloss),
    'fullx_leanloop': ('Full - LeanLoop: revert b20614a', ['b20614a']),
    'fullx_warpsync': ('Full - WarpSync: revert c31e649', ['c31e649']),
    'fullx_lazyexact': ('Full - LazyAdam-Exact - WarpLazy - FusedShAdam: dense fused Adam with bfloat16 moments (SR)', lazyexact),
    'fullx_halfmomsr': ('Full - HalfMoments-SR: float32 Adam moments', halfmomsr),
    'fullx_warplazy': ('Full - WarpLazy - FusedShAdam: revert a8138a4 and 05a5586', ['a8138a4', '05a5586']),
    'fullx_fusedsh': ('Full - FusedShAdam: revert a8138a4', ['a8138a4']),
    'fullx_host': ('Full - SyncFree - FusedLoss - LeanLoop: all host-side optimizations removed (E6)', host),
}

if __name__ == '__main__':
    names = sys.argv[1:] or list(VARIANTS)
    for name in names:
        msg, change = VARIANTS[name]
        if not variant_dir(name).exists():
            sh([sys.executable, 'variants.py', 'create', name, '--base', BASE], '.')
        d = method_dir(name)
        if callable(change):
            change(d)
        else:
            for c in change:
                sh(['git', 'revert', '--no-commit', c], d)
        sh(['git', 'add', '-A'], d)
        sh(['git', 'commit', '-q', '-m', msg], d)
        print(name, subprocess.run(['git', 'log', '--oneline', '-1'], cwd=d, capture_output=True, text=True).stdout.strip())
