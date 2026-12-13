# Early-Warning Detection of Dying ReLU Units in Small Networks

**Osman Goni** · School of Computer Science & Technology, Nanjing University of Information Science & Technology, Nanjing, China
[osmangoni.hq@gmail.com](mailto:osmangoni.hq@gmail.com) · ORCID [0009-0003-2400-6802](https://orcid.org/0009-0003-2400-6802)

📄 **Paper:** [`paper/Goni-2026-Early-Warning-Detection-of-Dying-ReLU-Units.pdf`](paper/Goni-2026-Early-Warning-Detection-of-Dying-ReLU-Units.pdf)

---

## Abstract

Dying rectified linear units (ReLUs) reduce the effective capacity of small neural networks, yet their emergence is rarely measured separately from initialisation. This repository contains the complete code, raw results and figures for a controlled study of ReLU death in one-hidden-layer and two-hidden-layer networks, together with an early-warning detector that predicts which units will die from the first fifty gradient steps.

Across **86,400 unit-level records** from six data sources, two hidden widths, two initialisation schemes and three optimisers:

- **No unit is born dead.** All death is created during training, matching the analytical prediction for symmetric inputs.
- **Death is absorbing under SGD but only quasi-absorbing under momentum and Adam**, because stored optimiser moments keep a dead unit drifting and can revive it.
- **He initialisation lowers the death rate under SGD**, while momentum and Adam raise it sharply and erase most of that advantage.
- A **logistic detector** using only initialisation-time quantities and the first 50 gradient steps predicts death with **AUC 0.979** (98.1% accuracy) and transfers to unseen data sources, widths and optimisers.
- **Repairing flagged units recovers capacity**, but only when the bottleneck is narrow: **+28.7 accuracy points on handwritten digits at width 4**, peaking when repair is applied at step 50 and persisting in two-layer networks.

## Key results

| Width | Control | After repair | Gain | Win rate |
|---:|---:|---:|---:|---:|
| 2 | 31.3% | 51.0% | +19.7 | 0.67 |
| 3 | 41.1% | 69.1% | +28.0 | 0.80 |
| 4 | 54.7% | 81.8% | +27.1 | 0.85 |
| 8 | 86.5% | 94.6% | +8.1 | 0.92 |

Handwritten digits, 60 seeds per width, detector-driven repair matching an oracle that repairs only units known to be dead.

Repair timing peaks at **step 50** for every width (48.9 / 78.9 / 95.0% against controls of 33.2 / 55.4 / 88.3%), is weaker at step 10 and decays by step 200.

A **capacity threshold** governs when death matters at all: losing one of two hidden units removes half of the piecewise-linear basis, while losing one of eight removes an eighth. At width 16, repair changes test error by −0.13% and wins in only 22% of runs.

## Repository structure

```
paper/     the paper (PDF)
code/      all experiments and figure generators
results/   raw per-run records (JSON; the 86,400-record file is gzipped)
figures/   figures as they appear in the paper
```

| File | Purpose |
|---|---|
| `code/core.py` | Data generators, MLP forward/backward, training loop |
| `code/experiment_1d_sweep.py` | Main 36-condition sweep with death trajectories |
| `code/experiment_early_warning.py` | Per-unit feature logging (50 steps) |
| `code/evaluate_detector.py` | Cross-validation, leave-one-source-out, width and optimiser transfer |
| `code/experiment_multisource.py` | Six-source sweep and logistic death predictor |
| `code/experiment_baselines.py` | He, He+bias, RAI-style, leaky ReLU, bias-aware |
| `code/experiment_capacity.py` | Width sweep with oracle repair |
| `code/experiment_repair_strategies.py` | Re-init vs prune vs He-bias repair |
| `code/experiment_timing_depth.py` | Repair-timing sweep and two-layer test |
| `code/experiment_three_datasets.py` | Digits, wine, breast cancer |
| `code/experiment_digits_e2e.py` | Detector-driven repair on digits |
| `code/experiment_intervention.py` | Oracle-repair intervention at width 16 |
| `code/figures_*.py` | Architecture and result figures |

## Reproducing

```bash
pip install -r requirements.txt
cd code
python experiment_1d_sweep.py        # main sweep (~minutes)
python experiment_early_warning.py   # 86,400 unit-level records
python evaluate_detector.py          # AUC, transfer
python experiment_digits_e2e.py      # real-task repair
```

All seeds are explicit: data seed `1000+s` and initialisation seed `2000+s` for `s = 0…99`. No non-determinism was observed within a fixed seed. The full study completes in roughly forty minutes on a single CPU core.

## Requirements

Python 3, NumPy, Matplotlib, scikit-learn, SciPy. No GPU required.

## Citation

```bibtex
@inproceedings{goni2027earlywarning,
  title     = {Early-Warning Detection of Dying ReLU Units in Small Networks:
               A From-Scratch Laboratory Sequence with a Validated Predictor},
  author    = {Goni, Osman},
  booktitle = {IV. International Conference on Electrical and Computer Engineering
               Researches (ICECER 2027)},
  address   = {Cancun, Mexico},
  year      = {2027}
}
```

## Licence

Code released under the MIT Licence (see `LICENSE`). The paper text and figures are © Osman Goni.

## Contact

Questions or corrections: [osmangoni.hq@gmail.com](mailto:osmangoni.hq@gmail.com).
