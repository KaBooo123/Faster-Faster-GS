# FFGS: Eliminating Optimizer and Host-Synchronization Overheads in 3D Gaussian Splatting Training

FFGS makes [Faster-GS](https://github.com/nerficg-project/faster-gaussian-splatting) train about 2× faster without changing image quality.

Once the rasterizer is fast, two overheads dominate 3DGS training:
- a dense optimizer that updates every Gaussian in every iteration;
- host synchronization that leaves the GPU idle.

FFGS removes both:
- It takes host–device synchronization out of the training loop.
- It replaces dense Adam with an exact sparse update that touches only the visible Gaussians and stores the moments in bfloat16 with stochastic rounding.
- It fuses the Adam update of the spherical-harmonics coefficients into the rasterizer's backward kernel.

On 13 scenes from Mip-NeRF 360, Tanks and Temples and Deep Blending, FFGS trains **2.18× faster than Faster-GS** and **8.9× faster than 3DGS** on an NVIDIA RTX PRO 6000 Blackwell GPU. Quality stays the same.

## Results

These results were measured on an NVIDIA RTX PRO 6000 Blackwell with three seeds per scene and averaged over the scenes of each dataset.
- Quality is the mean over seeds.
- Time and memory are the per-scene median over seeds.
- Time covers the 30,000 training iterations only. It excludes data loading, evaluation and checkpointing.

| Dataset | Method | PSNR↑ | SSIM↑ | LPIPS↓ | Time (s) | Peak memory (GiB) | #Gaussians (M) |
|---|---|---|---|---|---|---|---|
| Mip-NeRF 360 | 3DGS | 27.52 | 0.814 | 0.256 | 904 (0.26×) | 8.84 | 2.73 |
| | Faster-GS | 27.54 | 0.814 | 0.254 | 232 (1.00×) | 5.96 | 2.70 |
| | **FFGS** | 27.53 | 0.815 | 0.254 | **107 (2.17×)** | 5.76 | 2.70 |
| Tanks and Temples | 3DGS | 23.84 | 0.850 | 0.203 | 573 (0.25×) | 4.74 | 1.57 |
| | Faster-GS | 23.81 | 0.850 | 0.205 | 143 (1.00×) | 3.25 | 1.53 |
| | **FFGS** | 23.82 | 0.850 | 0.204 | **76 (1.88×)** | 3.07 | 1.53 |
| Deep Blending | 3DGS | 29.80 | 0.906 | 0.305 | 981 (0.20×) | 8.16 | 2.51 |
| | Faster-GS | 29.77 | 0.906 | 0.305 | 192 (1.00×) | 5.76 | 2.54 |
| | **FFGS** | 29.81 | 0.906 | 0.304 | **75 (2.55×)** | 5.38 | 2.54 |

Average training time in seconds over all 13 scenes on three GPUs. The same code runs unchanged on each:

| GPU | 3DGS | Faster-GS | FFGS | vs. Faster-GS | vs. 3DGS |
|---|---|---|---|---|---|
| RTX PRO 6000 Blackwell | 865 | 212 | 97 | 2.18× | 8.9× |
| RTX A6000 | 1604 | 389 | 214 | 1.81× | 7.5× |
| A100 80GB | 1235 | 253 | 177 | 1.43× | 7.0× |

## Techniques

FFGS consists of ten techniques applied to Faster-GS. They are grouped by the bottleneck they remove.

| Group | Technique | What it does |
|---|---|---|
| Host | SyncFree | Removes the CPU–GPU synchronizations caused by loss logging and camera uploads, so the CPU keeps enqueuing kernels ahead of the GPU. |
| | FusedLoss | Merges L1 and D-SSIM into one autograd node. The loss forward and backward go from 24 kernels to 6. |
| | LeanLoop | Removes per-iteration Python overhead from the training loop, such as mode switches, learning-rate lookups and optimizer-step wrappers. |
| Sparse optimizer | LazyAdam-Exact | Updates only the Gaussians visible in the current view. The skipped steps are applied in closed form before a Gaussian is rendered again, so the parameters follow dense Adam. |
| | WarpLazy | Runs the lazy Adam and catch-up kernels with one warp per 32 Gaussians. A warp whose 32 Gaussians are all invisible exits at once. |
| | HalfMoments-SR | Stores the Adam moments m and v in bfloat16. v uses stochastic rounding so that its decay stays unbiased. |
| Fusion | FusedShAdam | Performs the lazy Adam update of the higher-order SH coefficients inside the preprocess backward kernel, so their gradients are never written to global memory. |
| Raster kernels | WarpSync | Reconverges the warps of the blend forward kernel before the block barrier. The barrier no longer occupies every barrier unit of the SM, so each SM holds 8 blocks instead of 1. |
| | LeanShuffle | In blend backward, only the 4 per-pixel values that change between lanes go through warp shuffles. The other 5 constants are read from a ring buffer in shared memory. |
| | BwdHoist | Moves the per-Gaussian constant factors out of the pixel loop of blend backward and applies them once after the loop. |

## Requirements

- An NVIDIA GPU. We tested on RTX PRO 6000 Blackwell, RTX A6000 and A100.
- Linux.
- CUDA Toolkit 12.8 and a compatible C++ compiler.
- PyTorch 2.8. NVIDIA driver 580 was used for the results above.
- [Anaconda / Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install).

## Installation

FFGS is a method for the [NeRFICG](https://github.com/nerficg-project/nerficg) framework. It keeps the NeRFICG method name `FasterGS`.

1. Set up NeRFICG and its Conda environment by following its README.
2. Clone this repository into the NeRFICG method directory and install the CUDA extensions:
   ```shell
   git clone https://github.com/KaBooo123/Faster-Faster-GS.git src/Methods/FasterGS
   python ./scripts/install.py -m FasterGS
   ```
   The framework decides on the fly which extra modules to install, and sometimes this prints unnecessary errors. If so, run the command again before looking into the error.

## Usage

Training, inference and export work with the standard NeRFICG scripts in `scripts/`.

The example config is `fastergs_garden.yaml`. It trains the Mip-NeRF 360 garden scene for 30,000 iterations. The dataset path is set in its `PATH` entry.

```shell
python ./scripts/train.py -c src/Methods/FasterGS/fastergs_garden.yaml
```

See the [NeRFICG repository](https://github.com/nerficg-project/nerficg) for the other scripts: config generation, inference, `.ply` export and the GUI.

## Reproducing the measurements

`bench/` holds the benchmark and profiling harness used for the paper.

1. **Prepare a workspace.** Install NeRFICG as above and apply the timing patch, which records the wall-clock time of the training loop:
   ```shell
   git -C <nerficg> am <this repository>/bench/patches/0001-bench-record-wall-clock-time-of-the-training-loop.patch
   ```
   Then create a workspace directory containing:
   - `nerficg/`
   - `faster-gaussian-splatting/` (this repository)
   - `dataset/` (`mipnerf360/`, `tandt_db/tandt/`, `tandt_db/db/`)
   - an empty `variants/`

   Point `FFGS_ROOT` at the workspace.
2. **Set the optional environment variables.**

   | Variable | Meaning |
   |---|---|
   | `FFGS_CONDA_ENV` | Python environment |
   | `FFGS_GPU` | nvidia-smi index of the GPU |
   | `CUDA_HOME` | CUDA toolkit |
   | `FGS_ARCH` | CUDA architecture to compile for (default `12.0`) |
   | `FFGS_CC`, `FFGS_CXX` | host compilers |
   | `FFGS_REGISTRY` | result file (default `bench/results/registry.jsonl`) |

3. **Build and benchmark the variants.** Each variant gets its own NeRFICG clone and a git worktree of this repository. Runs of different variants are interleaved, and every run is appended to the registry.
   ```shell
   python bench/variants.py create ffgs --base main
   python bench/variants.py create baseline --base 4f8e186   # upstream Faster-GS
   python bench/variants.py build ffgs
   python bench/variants.py build baseline
   python bench/run_suite.py baseline,ffgs --scenes all --seeds 0,1,2
   python bench/summarize.py --no-dashboard
   ```

Other tools:

| Path | Purpose |
|---|---|
| `bench/make_fullx.py` | Builds the leave-one-out variants (FFGS minus one technique) |
| `bench/run_external.py` | Benchmarks 3DGS and Taming-3DGS† from `<FFGS_ROOT>/baselines/` |
| `bench/eval_images.py` | Computes PSNR, SSIM and LPIPS with the same code as NeRFICG |
| `bench/prof/` | nsys and ncu helpers; `fig2_nsys.sh` captures the per-stage breakdown of the training iteration |
| `bench/tests/` | Equivalence and precision tests of the techniques, plus `lazy_probe.py`, which checks the catch-up candidate set against the true visible set and records the memory of every iteration |

## Raw results

`results/` contains every run behind the paper. You can recompute the tables without training.

| File | Content |
|---|---|
| `registry.jsonl` | 1,356 training runs on the three GPUs: variant, scene, seed, quality, time, memory, number of Gaussians and GPU telemetry |
| `registry_scaling.jsonl` | Scalability sweep on garden, with different densification thresholds and resolutions |
| `paper_data.json` | Per-scene values used for the paper's tables and figures |

To print the per-scene and per-dataset tables:

```shell
FFGS_REGISTRY=results/registry.jsonl python bench/summarize.py --no-dashboard
```

The variant names in the registry are internal:
- `baseline` is Faster-GS.
- `combofull3` is FFGS.
- A `_amp` suffix marks the builds of the same commit for the A6000 and A100.

## Based on Faster-GS

FFGS is built on Faster-GS by Hahlbohm et al. ([project page](https://fhahlbohm.github.io/faster-gaussian-splatting), [repository](https://github.com/nerficg-project/faster-gaussian-splatting)). The upstream history is kept in this repository, and upstream commit `4f8e186` is the starting point of our changes. If you use this code, please also cite Faster-GS:

```bibtex
@misc{hahlbohm2026fastergs,
  title         = {Faster-GS: Analyzing and Improving Gaussian Splatting Optimization},
  author        = {Florian Hahlbohm and Linus Franke and Martin Eisemann and Marcus Magnor},
  year          = {2026},
  eprint        = {2602.09999},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2602.09999},
}
```

## Citation

The BibTeX entry for FFGS will be added with the camera-ready version of the paper.

## License

Apache License 2.0, the same as Faster-GS (see [LICENSE](LICENSE)). [NOTICE](NOTICE) lists the files this project modifies and adds.
