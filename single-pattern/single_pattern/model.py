"""Euler–Maruyama simulation of Eqs. (1)–(3), in neural time units."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model:
    n: int = 1000
    beta: float = 10.0
    tau_j: float = 10.0
    alpha: float = 0.001


def initialize(n, seed):
    """Match the draw order and random number generator used for Fig. 1."""
    rng = np.random.RandomState(seed)
    eta = rng.choice([-1, 1], size=n).astype(float)
    xi = rng.choice([-1, 1], size=n).astype(float)
    j = rng.randn(n, n) / np.sqrt(n)
    np.fill_diagonal(j, 0)
    x = 0.1 * rng.randn(n)
    return rng, eta, xi, j, x


def steps(duration, dt):
    """Convert a physical interval to an exact number of steps."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite.")
    count = round(duration / dt)
    if count < 0 or not np.isclose(count * dt, duration, rtol=1e-10, atol=1e-10):
        raise ValueError(f"Interval {duration} must be a nonnegative multiple of dt={dt}.")
    return count


class Network:
    """A single input–target pair. Both drifts use the pre-update state."""

    def __init__(self, model, seed, ds, dn, dt):
        if min(ds, dn) < 0 or dt <= 0:
            raise ValueError("Noise intensities must be nonnegative and dt positive.")
        self.model = model
        self.rng, self.eta, self.xi, self.j, self.x = initialize(model.n, seed)
        self.dt = dt
        self.neural_sd = np.sqrt(2 * dn * dt)
        self.synaptic_sd = np.sqrt(2 * ds * dt / model.n) / model.tau_j
        self.work = np.empty_like(self.j)

    def step(self):
        """Take one training step. Reuse the scratch matrix for the outer product."""
        j, x, cfg = self.j, self.x, self.model
        dx = np.tanh(cfg.beta * (j @ x + self.eta)) - x
        row_norm_sq = np.einsum("ij,ij->i", j, j)
        h = self.dt / cfg.tau_j
        np.multiply((h / cfg.n * (self.xi - x))[:, None], x, out=self.work)
        j *= (1 + h * cfg.alpha * (1 - row_norm_sq))[:, None]
        j += self.work
        x += self.dt * dx
        if self.neural_sd:
            x += self.neural_sd * self.rng.randn(cfg.n)
        if self.synaptic_sd:
            j += self.synaptic_sd * self.rng.randn(cfg.n, cfg.n)
        np.fill_diagonal(j, 0)

    def stability(self):
        return self.xi * (self.j @ self.xi + self.eta)

    def overlap(self):
        return self.x @ self.xi / self.model.n


def figure1(alpha=0.001):
    """Return 150 time labels, the first ten activities and the population overlap."""
    net = Network(Model(alpha=alpha), seed=0, ds=0, dn=0.1, dt=0.05)
    t = np.arange(150)
    traces = np.empty((len(t), 10))
    m = np.empty(len(t))
    stride = steps(1, net.dt)
    # The source plot labels the first post-update point t=0.
    for k in range((len(t) - 1) * stride + 1):
        net.step()
        if k % stride == 0:
            i = k // stride
            traces[i] = net.x[:10]
            m[i] = net.overlap()
    return t, traces, m


def recall(j, eta, xi, beta, dt, duration=50, start=48):
    """Recall from the target with frozen J, both noises off, input still on."""
    total = steps(duration, dt)
    window = steps(duration - start, dt)
    if not 0 < window <= total:
        raise ValueError("Require 0 <= start < duration.")
    x = xi.astype(float, copy=True)
    mean_x = np.zeros_like(x)
    for i in range(total):
        x += dt * (np.tanh(beta * (j @ x + eta)) - x)
        if i >= total - window:
            mean_x += x
    return mean_x @ xi / (window * xi.size)


def perturbed_recall(net, amplitudes, trials, dt, seed):
    """Return m[p index, trial]. Draw an independent frozen matrix per trial."""
    values = np.empty((len(amplitudes), trials))
    for i, p in enumerate(amplitudes):
        for trial in range(trials):
            if p == 0:
                j = net.j
            else:
                rng = np.random.default_rng([*seed, i, trial])
                j = net.j + (p / np.sqrt(net.model.n)) * rng.standard_normal(net.j.shape)
                np.fill_diagonal(j, 0)
            value = recall(j, net.eta, net.xi, net.model.beta, dt)
            if p == 0:  # All trials have identical initial state and dynamics.
                values[i, :] = value
                break
            values[i, trial] = value
    return values


def critical_p(p, m, threshold=0.95, *, interpolate=True):
    """First downward crossing of the mean curve, NaN if above the sampled range."""
    p, m = np.asarray(p), np.asarray(m)
    if (p.ndim != 1 or not p.size or m.shape != p.shape or p[0] != 0
            or np.any(np.diff(p) <= 0) or not np.isfinite([p, m]).all()):
        raise ValueError("Need finite 1D data on an increasing p grid starting at 0.")
    idx = np.flatnonzero(m < threshold)
    if not len(idx):
        return np.nan
    i = idx[0]
    if i == 0 or not interpolate:
        return float(p[i])
    fraction = (threshold - m[i-1]) / (m[i] - m[i-1])
    return float(p[i-1] + fraction * (p[i] - p[i-1]))
