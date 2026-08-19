<div align="center">

# HyperCore: Coreset Selection under Noise via Hypersphere Models

[![arXiv](https://img.shields.io/badge/arXiv-2509.21746-b31b1b.svg)](https://arxiv.org/abs/2509.21746)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://brian-moser.github.io/hypercore_project/)
[![ICPR 2026](https://img.shields.io/badge/ICPR-2026-4b44ce.svg)](https://www.icpr2026.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Brian B. Moser](https://brian-moser.github.io/)<sup>1,2</sup> · [Arundhati S. Shanbhag](https://scholar.google.com/citations?user=g3lGVfYAAAAJ&hl=en)<sup>1,2</sup> · [Tobias C. Nauen](https://tobias.nauen-it.de)<sup>1,2</sup> · [Stanislav Frolov](https://stanifrolov.github.io/)<sup>2</sup> · [Federico Raue](https://scholar.google.de/citations?user=Jx9-sU0AAAAJ&hl=en)<sup>2</sup> · [Joachim Folz](https://scholar.google.com/citations?user=-AP9KwMAAAAJ&hl=en)<sup>2</sup> · [Andreas Dengel](https://agd.cs.uni-kl.de/)<sup>1,2</sup>

<sup>1</sup>University of Kaiserslautern-Landau (RPTU) · <sup>2</sup>German Research Center for Artificial Intelligence (DFKI)

**Accepted at ICPR 2026, Lyon, France**

<img src="assets/teaser.png" width="85%" alt="HyperCore teaser">

*Left: In-class samples are pulled toward the hypersphere center while out-of-class samples are pushed away, creating a clear separation. Right: Adaptive pruning-ratio selection via Youden's J statistic — the threshold with the higher J value wins.*

</div>

## Abstract

The goal of coreset selection methods is to identify representative subsets of datasets for efficient model training. Yet, existing methods often ignore the possibility of annotation errors and require fixed pruning ratios, making them impractical in real-world settings. We present **HyperCore**, a robust and adaptive coreset selection framework designed explicitly for noisy environments. HyperCore leverages lightweight hypersphere models learned per class, embedding in-class samples close to a hypersphere center while naturally segregating out-of-class samples based on their distance. By using **Youden's J statistic**, HyperCore can adaptively select pruning thresholds, enabling automatic, noise-aware data pruning without hyperparameter tuning. Our experiments reveal that HyperCore consistently surpasses state-of-the-art coreset selection methods, especially under noisy and low-data regimes. HyperCore effectively discards mislabeled and ambiguous points, yielding compact yet highly informative subsets suitable for scalable and noise-free learning.

## Highlights

- **+6.0 points** over training on the *full* dataset at 20% label noise — while using 29% less data.
- **0 pruning ratios to tune.** Youden's J statistic sets one threshold per class, so the pruning ratio is an output, not a hyperparameter.
- **Cheap and parallel.** No full-model backpropagation; classes train independently (≈ 4 min per class on CIFAR-10) and thresholding stays near-linear.

## Installation

```bash
pip install git+https://github.com/Brian-Moser/hypercore.git
```

Or from a local clone:

```bash
git clone https://github.com/Brian-Moser/hypercore.git
cd hypercore
pip install .
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.0.

## Quick Start

The package expects a standard PyTorch classification dataset that exposes `.targets` and `.classes` (as all `torchvision` classification datasets do).

### HyperCore (fixed pruning ratio)

```python
from hypercore import hypercore

selection = hypercore(
    dst_train=your_dataset,  # PyTorch dataset
    fraction=0.5,            # fraction of data to keep (0.0 < fraction <= 1.0)
)

print(selection["indices"])  # indices of the selected coreset
```

### Adaptive selection with Youden's J statistic

For noise-aware, adaptive coreset selection without choosing a pruning ratio:

```python
from hypercore import hypercore_youden

selection = hypercore_youden(
    dst_train=your_dataset,  # PyTorch dataset
)

print(selection["indices"])
```

`hypercore_youden` determines the optimal distance threshold for each class using Youden's J statistic, which maximizes the difference between true positive rate and false positive rate. The resulting pruning ratio automatically adapts to class density, ambiguity, and label noise.

## Reproducing the Paper Experiments

The experiments were run on a fork of the [DeepCore](https://github.com/PatrickZH/DeepCore) benchmark library, located in `benchmark/`. The HyperCore method implementations for the benchmark can be found under `benchmark/deepcore/methods/`:

- `hypercore.py` — HyperCore with a fixed pruning ratio
- `hypercoreYouden.py` — adaptive HyperCore using Youden's J statistic

### Setup

```bash
cd benchmark
pip install -r requirements.txt
```

### Running a single experiment

```bash
python -u main.py \
    --fraction 0.1 \
    --dataset CIFAR10 \
    --data_path ./data \
    --num_exp 5 \
    -se 100 \
    --selection HyperCore \
    --model ResNet18 \
    --lr 0.1 \
    --batch 128
```

Label noise is injected with `--relabel_percent` (percentage of training samples that are randomly relabeled), e.g. `--relabel_percent 10` for the 10%-corrupted-labels setting.

### Full experiment sweeps

- `run_hypercore_cifar10.sh` — HyperCore on CIFAR-10 over all pruning ratios (5 seeds each)
- `run_hypercore_cifar10_youden.sh` — adaptive HyperCore (Youden's J) on CIFAR-10 under 10–90% label noise

The scripts call `main.py` directly and can easily be adapted to a Slurm cluster.

## Results

### ImageNet-1K (ResNet-18 trained from scratch, full data: 69.52%)

| Fraction | 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|
| Herding | 29.17 | 41.26 | 48.71 | 54.65 | 58.92 |
| k-Center Greedy | 48.11 | 59.06 | 62.91 | 64.93 | 66.04 |
| Forgetting | **55.31** | **60.36** | 62.45 | 63.97 | 65.06 |
| CAL | 46.08 | 53.71 | 58.11 | 61.17 | 63.67 |
| Craig | 51.39 | 59.33 | 62.72 | 64.96 | **66.29** |
| GradMatch | 47.57 | 56.29 | 60.62 | 64.40 | 65.02 |
| Glister | 47.02 | 55.93 | 60.38 | 62.86 | 65.07 |
| **HyperCore** | 49.94 | 58.12 | **62.96** | **64.96** | 65.32 |

### CIFAR-10 under label noise

With 10% corrupted labels, gradient- and submodular-based selectors collapse, while HyperCore is the best method at every fraction from 0.5% upward. From 40% retained data on, it **beats training on the whole noisy dataset** (92.6% with half the data vs. 90.8% on all of it). In the adaptive setting, Youden's J selects a pruning ratio that closely tracks the injected noise level (from 0.6% at 0% noise to 50.5% at 40% noise) — with accuracy gains of up to 6.0 points over full-data training.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{moser2026hypercore,
  title     = {HyperCore: Coreset Selection under Noise via Hypersphere Models},
  author    = {Moser, Brian B. and Shanbhag, Arundhati S. and Nauen, Tobias and Frolov, Stanislav and Raue, Federico and Folz, Joachim and Dengel, Andreas},
  booktitle = {Pattern Recognition -- ICPR 2026},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  pages     = {213--226},
  year      = {2026},
  doi       = {10.1007/978-3-032-31335-5_15}
}
```

## Acknowledgements

The benchmark code builds on [DeepCore](https://github.com/PatrickZH/DeepCore) (see `benchmark/original_deepcore_README.md` and `benchmark/LICENSE.md`).

## License

This project is released under the [MIT License](LICENSE).
