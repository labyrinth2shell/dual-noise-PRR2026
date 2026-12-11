# Single-pattern learning under neural and synaptic noise

Simulate an error-correcting recurrent neural network, freeze its learned connections, and measure recall after random synaptic perturbations. The code also computes the adiabatic mean-field (AMF) predictions. It covers Figs. 1, 2A–D and the single-pattern schematic in Appendix Fig. 4. Sequential multiple-pattern learning is maintained separately.

## Quick start

Run from this directory with Python 3.10 or newer. The numerical code uses NumPy and SciPy. Matplotlib writes plots without a display or a TeX installation. The scripts generate all data locally.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py demo --workers 4
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. Use one worker by omitting `--workers 4`. For the optional interactive walkthrough, install JupyterLab in the same environment and open [reproduce.ipynb](reproduce.ipynb).

Open `results/demo/fig2.png` first. The demo runs a **small, short simulation** to exercise the complete pipeline. Its finite-size effects and transient dynamics can be substantial. Figs. 1 and 4 and the AMF curves use the same parameters across modes.

| Command | Output in `results/<mode>/` |
|---|---|
| `python reproduce.py fig1` | Learning trajectory for 1,000 neurons, with ten activities and the population overlap |
| `python reproduce.py theory` | Fig. 1, Fig. 2 theory curves, and Fig. 4 |
| `python reproduce.py demo --workers 4` | All panels, with reduced Fig. 2 simulations |
| `python reproduce.py paper --workers 4` | All panels, with the full Fig. 2 protocol below |

Each mode writes PNG and vector PDF figures, CSV data and `run.json`. Use `--output other_results` to change the base directory. Run `python reproduce.py --help` for all options.

## What each panel measures

| Panel | Calculation | Principal data files |
|---|---|---|
| 1 | Learning with $D_s=0$ and $D_n=0.1$ | `fig1.csv` |
| 2A | Time-averaged training overlap, AMF fixed point and one-step prediction | `fig2_full.csv`, `fig2_amf.csv` |
| 2B | Noiseless recall overlap against perturbation amplitude $p$ | `fig2_recall_full.csv`, `fig2_recall_amf.csv` |
| 2C | First crossing of $m(p)=0.95$ and log–log scaling guides | `pc` columns of `fig2_full.csv` and `fig2_amf.csv` |
| 2D | Distribution of $s_i$ at the four corners of the noise grid | `fig2_histograms.csv`, `fig2_density_amf.csv` |
| 4 | Two parts of the effective potential and the stationary density | `fig4.csv` |

## Full-size simulations

| Fig. 2 setting | Demo | Paper |
|---|---:|---:|
| Neurons | 64 | 1,000 |
| Unique noise pairs | 16 | 32 |
| Independently initialized networks per pair | 2 | 10 |
| End of training | 500 | 32,000 |
| Training averaging window | 300–500 | 12,500–32,000 |
| Training sampling interval | 5 | 500 |
| Perturbation amplitudes | 0 to 3 by 0.2 | 0 to 3 by 0.1 |
| Perturbation trials per amplitude and network | 2 | 5 |

The full sweep is computationally expensive. At the default time step each of the 320 jobs makes 640,000 updates of a $1000\times1000$ matrix, including fresh synaptic noise. Budget about 2.6 GB for final weight files plus temporary space. Benchmark one job on your hardware before launching the sweep.

```bash
# Run one example. A subsequent full run reuses it.
python reproduce.py paper --job 0

# Run all remaining jobs locally, then assemble the figures.
python reproduce.py paper --workers 4
```

For a cluster, assign indices 0 through 319 to separate processes with `--job INDEX`. All tasks must use the same output directory and settings. Once every task has finished, run `python reproduce.py paper --collect`. The collector checks that all jobs are present and compatible. It recomputes the short Fig. 1 trajectory and the theory curves without retraining Fig. 2. Avoid running the same job concurrently.

Each worker uses one BLAS thread. Rerunning the same command resumes long training runs from checkpoints and reuses completed jobs. To change parameters or source code, select a fresh output directory. The [numerical notes](METHODS.md) specify the equations, inferred settings, averaging conventions, saved arrays and reproducibility limits.

## Reproduction status

The full-size mode implements the protocol reconstructed from the manuscript and analysis notebook. Original per-network weight files and the complete historical random streams were unavailable. Expect statistical agreement and allow for the documented numerical choices. The repository contains no precomputed simulation data.

The regression tests check the update equations, AMF values from the original integration routine, recall timing, threshold extraction, checkpoint restoration and aggregation. The tested environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and threadpoolctl 3.6.0.
