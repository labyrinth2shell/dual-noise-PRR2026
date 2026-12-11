# Numerical conventions

## Learning dynamics

The input $\eta$ and target $\xi$ are independent random sign vectors. Initially $J_{ij}\sim\mathcal{N}(0,1/N)$ off the diagonal, $J_{ii}=0$, and $x_i\sim\mathcal{N}(0,0.1^2)$. The input remains on throughout training and recall.

For a time step $h$ in neural time units, the Euler–Maruyama updates implementing Eqs. (1) and (2) are

$$
\Delta x_i=h\left[\tanh\!\left(\beta[(Jx)_i+\eta_i]\right)-x_i\right]
+\sqrt{2D_nh}\,z_i,
$$

$$
\Delta J_{ij}=\frac{h}{\tau_J}\left[\frac{(\xi_i-x_i)x_j}{N}
+\alpha(1-R_i)J_{ij}\right]
+\frac{\sqrt{2D_sh/N}}{\tau_J}\,Z_{ij},
\qquad R_i=\sum_j J_{ij}^2 .
$$

The two drifts use the same pre-update state. The independent standard Gaussian draws $z_i,Z_{ij}$ are renewed every step. The diagonal of $J$ stays zero. The paper settings are $\beta=10$, $\tau_J=10$ and $\alpha=0.001$.

**Units.** The code accepts the paper's $D_s$ directly. The older simulation routine took $D_s/(N\tau_J^2)$ as its input diffusion coefficient. At $N=1000$, $\tau_J=10$, the conversion factor was $10^{-5}$. Likewise, the older routine placed the homeostatic coefficient inside a common $1/N$ factor. Its default coefficient 1 corresponds to the paper's $\alpha=0.001$ at $N=1000$. The reduced demo holds the physical coefficients fixed.

## Figure 1

The random generator is NumPy's MT19937 `RandomState(0)`. It draws $\eta$, $\xi$, $J$ and $x$ in that order. Synaptic noise is zero. For compatibility with the original plot, steps 1, 21, …, 2981 at $h=0.05$ are labeled 0, 1, …, 149. The actual post-update times equal the labels plus 0.05. The overlap uses all 1,000 neurons.

The default uses the stated $\alpha=0.001$. An alternative $\alpha=0.005$ closely matches the supplied figure's ten traces. This value was inferred from the plot. It is isolated to Fig. 1 and can be compared in a separate directory.

```bash
python reproduce.py fig1 --fig1-alpha 0.005 --output trace_comparison
```

## Figure 2, network simulations

- The full grid uses $0.01, 0.125, 0.25, \ldots, 1$. One intensity varies while the other is fixed at 0.01 or 1. Both sweeps share corner simulations. Jobs are ordered by $D_s$, then $D_n$, then network seed. Seeds 0–9 generate independent networks, with corresponding seeds reused across conditions for paired comparisons.
- **Timing assumptions.** The full single-pattern training files were unavailable. The default training step 0.05 follows the notebook setup. The recall step 0.1 follows the 500 updates and final 20 samples in the analysis code together with the manuscript's 50 and 2 time units. Both steps can be changed independently. The reported time windows stay fixed. Use a step that divides the relevant intervals exactly.
- **A.** The plotted $m$ is the mean of $\xi^T x/N$ at 40 equally spaced times from 12,500 through 32,000 inclusive, then averaged across networks. The 500-unit stride is inferred from the 40 stored samples and these endpoints. The extra column `m_dense` averages every integration step in the same window. No overlap threshold terminates training.
- **B.** Recall starts at $x=\xi$. Add $\Delta J_{ij}\sim\mathcal{N}(0,p^2/N)$ off the diagonal, freeze the perturbed matrix, and turn off both noises and learning. Each trial uses a fresh perturbation. Average post-update overlaps over $48<t\leq 50$, with each time point counted once. At $p=0$ the initial condition and trajectory are deterministic, so one result is repeated. The figure shows $D_s=0.01$ at $D_n=0.01,1$. All conditions are exported. Each perturbation uses `default_rng([seed, round(1000*Ds), round(1000*Dn), 2026, p_index, trial])`. This makes the output independent of worker scheduling.
- **C.** Average recall across networks and perturbation trials first. Find the first point below 0.95, then linearly interpolate with its preceding point. Set $p_c=0$ when the unperturbed mean is already below 0.95. A curve still above threshold at the end of the grid has an unresolved crossing, recorded as `nan`. The insets use positive values above the first noise level. The slope guides $D_n^{0.5}$ and $D_s^{0.18}$ illustrate Eq. (14) and use arbitrary vertical offsets. They are not fitted exponents.
- **D.** Pool $s_i=\xi_i[(J\xi)_i+\eta_i]$ from final, unperturbed matrices across networks. Normalize a 50-bin histogram on its full support before displaying $-5\le s\le 20$.

For example, this alternate job uses a common step of 0.05.

```bash
python reproduce.py paper --job 0 --train-dt 0.05 --recall-dt 0.05 --output alternate
```

## AMF and Figure 4

[amf.py](single_pattern/amf.py) implements Eqs. (6)–(13). It uses the high-gain error function in the potential and a finite-gain Gaussian average of $\tanh(\beta u)$ for the overlap. The latter is evaluated as a one-dimensional Gaussian filter with nearest-edge extension. This avoids forming a dense matrix for the original nested quadrature.

The stability grid has 1,500 points on $[-5,50]$. Both training intensities receive the original $10^{-5}$ numerical offset. The solver starts at $m=1$, damps by 0.5, and stops when the change is below $10^{-5}$, with a maximum of 50 iterations. The returned density is the one used for the final damped update. For the one-step curve, Eq. (13) uses $m=1$ and the stationary $R$ of Eq. (8), as in the plotting routine.

During AMF recall, use $\Sigma_{\rm rec}^2=2R(1-m_{\rm train})$. Convolve the learned density with a Gaussian of standard deviation $p$ and evaluate the overlap once. The convolution uses zero padding, a four-standard-deviation cutoff and renormalization on the finite grid. This convention affects the large-$p$ tail. For AMF, $p_c$ is the first sampled amplitude giving $m<0.95$ on a 0 to 3.5 grid with step 0.05. Panel A uses nine noise levels and C uses 61. CSV rows cover their union.

| $D_s$ | $D_n$ | AMF $m$ | One step | AMF $p_c$ |
|---:|---:|---:|---:|---:|
| 0.01 | 0.01 | 0.997554 | 0.999013 | 0.45 |
| 0.01 | 1 | 0.992826 | 0.992708 | 2.65 |
| 1 | 0.01 | 0.965962 | 0.971401 | 0.65 |
| 1 | 1 | 0.925838 | 0.926542 | 2.85 |

Fig. 4 illustrates the two components of Eq. (12) for $D_s=0.1$, $D_n=0.01$ from the single-pattern notebook. The additive constant in the quadratic term is omitted. The vertical lines indicate the density mode and the two characteristic width estimates. This schematic is regenerated from the equations.

## Files and resuming a sweep

Each mode writes a separate directory. Job indices are zero-based and padded to three digits. Use `numpy.load(path, allow_pickle=False)` to read the following files.

| Output | Contents |
|---|---|
| `jobs/progress_*.npz` | Temporary training state, RNG state and overlap accumulators. Full jobs checkpoint every 5% of training. |
| `jobs/trained_*.npz` | Final $J$, input `eta`, target `xi`, overlap samples, dense average and configuration key |
| `jobs/job_*.npz` | Noise pair, seed, samples, dense mean, stability vector, squared row norms, amplitudes and recall matrix of shape (amplitudes, trials) |
| `fig2_networks.csv` | One row per noise pair and network, including the mean squared row norm |
| `run.json` | Mode, numerical settings and package versions of the assembly run |

Training checkpoints are replaced atomically. Once training finishes, the weights persist and any interrupted recall stage can be restarted from them. Completed results are reused after a configuration check. Floating-point differences across BLAS libraries can grow along individual trajectories. Use ensemble statistics for comparisons.
