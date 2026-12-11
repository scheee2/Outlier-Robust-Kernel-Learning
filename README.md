# Outlier-Robust Kernel Ridge Regression via Random Fourier Features

Final project for CSCI 6220 Randomized Algorithms (RPI, Fall 2026), by Eric Scheer.

We study kernel ridge regression (KRR) when an adversary may replace an ε fraction of the training pairs. We show
why the obvious reduction to robust linear regression on random Fourier features (RFF) breaks down, give a ridge-floor
fix, and evaluate the resulting pipeline against nine attacks on a synthetic problem with an exactly known target.

## Deliverables

| | |
|---|---|
| **Paper** (ICLR workshop format, PDF) | [`paper/paper.pdf`](paper/paper.pdf), source in [`paper/`](paper/) |
| **Recorded talk** | _link to be added_ |
| **Slides** | _link to be added_ |
| **Code** | this repository: [`algorithms/`](algorithms/) and [`experiments/`](experiments/) |

## Quick start: rebuild the paper's figures and tables (about 1 minute)

Works on Linux, macOS and Windows with Python 3.10 or newer.

```bash
git clone https://github.com/scheee2/Outlier-Robust-Kernel-Learning.git
cd Outlier-Robust-Kernel-Learning
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
#   .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python paper/make_figures.py
```

This reads the cached results in `experiments/results/*_all.csv` and writes Figures 1 and 2
(`paper/figures/*.pdf`) and Tables 1 and 2 (`paper/tables/*.tex`). It also prints the numbers quoted in the text.

To rebuild the PDF you need a LaTeX distribution (TeX Live, MiKTeX or MacTeX):

```bash
cd paper
latexmk -pdf paper        # or: pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

## Reproducing the experiments from scratch

Each experiment script runs its (D, attack, ε, trial) draws in parallel with joblib and writes one CSV per draw under
`experiments/results/<name>/`, so an interrupted run resumes where it stopped. Every draw is seeded, so a rerun
reproduces the cached CSVs exactly. Run the scripts from the `experiments/` folder:

```bash
cd experiments
python agnostic_eval.py      # Figure 2, Table 1   (about 12 CPU-hours for the full grid)
python filter_study.py       # Table 2, filter rows (about 7 CPU-hours)
python trimmed_ridge.py      # Table 2, trimmed-ridge rows (under 1 CPU-hour)
python d_sweep.py            # effect of D and of cross-fitting quoted in Sec. 4-5 (about 1 CPU-hour)
```

Useful flags (all scripts): `--n-jobs N` (default: all cores), `--trials T`, `--eps ...`, `--rerun`. For a
one-minute smoke test:

```bash
python agnostic_eval.py --D 340 --eps 0.1 --trials 1 --attacks label_flip
```

To use your fresh results in the paper, merge the per-draw files into the `*_all.csv` that `make_figures.py` reads:

```bash
python -c "import glob, pandas as pd; pd.concat(map(pd.read_csv, glob.glob('results/agnostic/*.csv'))).to_csv('results/agnostic_all.csv', index=False)"
```

(The same works for `filter_study`, `trimmed_ridge` and `d_sweep`.) The `robust_rff_*.ipynb` notebooks load the same
CSVs and contain more plots and diagnostics than the paper.

## Repository layout

```
paper/                        Final report: paper.tex, paper.pdf, make_figures.py, figures/, tables/, ICLR style files
algorithms/                   The methods (importable package)
  itgd_ridge.py               Trimmed gradient descent with ridge-floored whitening and covariate filtering (Alg. 1)
  covariate_filtering.py      Covariate filtering (Dong, Hopkins & Li 2019), with exact or sketched MMW scores
  robust_covariance.py        Sample, geometric median-of-means and filter-based robust covariance estimators
  itgd_scaled.py              ITGD with whitening by the covariance (used by the earlier RFF notebooks)
  itgd.py                     Original spring 2026 ITGD / kernel ITGD implementation (kept for the April report)
experiments/
  rff_setup.py                Shared setup: exact Gaussian-kernel eigensystem, target f*, RFF map, attacks, CV of lambda
  agnostic_eval.py            Main evaluation: 9 attacks (tuning / held-out split), rule-based constants
  filter_study.py             Ablation: is the covariate filter useful?
  trimmed_ridge.py            Ablation: trimmed ridge without whitening, two starting points
  d_sweep.py                  Number of random features D, single split vs 5-fold cross-fitting
  band_options.py             Filter constant, filter reference, trimming level and sample-splitting variants
  robust_rff_itgd.py          Earlier RFF + ITGD pipeline (poster results)
  robust_rff_*.ipynb          Plotting notebooks for each script above, plus the ridge-floor and band-attack studies
  random_features_test.ipynb  First RFF experiments (covariance estimators, whitening counterexample)
  itgd_experiments.ipynb, covariate_filtering_test.ipynb   Spring 2026 kernel ITGD experiments
  results/                    Cached results (*_all.csv) for every figure and table
docs/                         Spring 2026 report and slides, fall 2026 prospectus
data/                         Social-media productivity dataset (used only by the spring 2026 notebooks)
```

## Notes

- **Settings used in the paper:** n = 2000, d = 10, X ~ N(0, I), Gaussian kernel of width 2√2, noise std 0.3,
  D ∈ {340, 1360}, ε ∈ {0, 0.02, 0.05, 0.1, 0.15, 0.2}, 5 trials (3 for the ablations). The target f* is built
  exactly in the kernel's Hermite eigenbasis, so errors are exact L² distances rather than test-set proxies.
- **Defaults changed since the spring notebooks:** `covariate_filtering` now defaults to `C=20` (it was 500, at which
  the filter never fires). The saved outputs of `itgd_experiments.ipynb` and `covariate_filtering_test.ipynb` were
  produced with the old default.
- Importing `rff_setup.py` builds the eigensystem and the CV curve, which takes 10 to 30 seconds.

