"""Noise sweeps, deterministic work units and per-network checkpoints."""

from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from threadpoolctl import threadpool_limits

from .model import Model, Network, perturbed_recall, steps


@dataclass(frozen=True)
class Protocol:
    model: Model = Model()
    train_dt: float = 0.05
    recall_dt: float = 0.1
    duration: float = 32000
    start: float = 12500
    sample_interval: float = 500
    networks: int = 10
    trials: int = 5
    noise_intervals: int = 8
    p_intervals: int = 30

    @property
    def amplitudes(self):
        return np.linspace(0, 3, self.p_intervals + 1)

    @property
    def jobs(self):
        levels = noise_levels(self.noise_intervals)
        return [(ds, dn, seed) for ds, dn in conditions(levels)
                for seed in range(self.networks)]

    def validate(self):
        stride = steps(self.sample_interval, self.train_dt)
        total = steps(self.duration, self.train_dt)
        start = steps(self.start, self.train_dt)
        if not stride or start < 1 or start > total or (total - start) % stride:
            raise ValueError("Invalid training sampling window.")
        steps(50, self.recall_dt)
        steps(2, self.recall_dt)


PAPER = Protocol()
DEMO = Protocol(model=Model(n=64), duration=500, start=300, sample_interval=5,
                networks=2, trials=2, noise_intervals=4, p_intervals=15)


def noise_levels(intervals):
    """The first plotted intensity replaces the zero endpoint."""
    return [0.01] + [i / intervals for i in range(1, intervals + 1)]


def conditions(levels):
    """Only the four edges of the noise grid are shown in Fig. 2."""
    return [(ds, dn) for ds, dn in product(levels, repeat=2)
            if ds in (0.01, 1) or dn in (0.01, 1)]


def atomic_npz(path, **arrays):
    """Publish only complete results, including when a run is interrupted."""
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        np.savez(f, **arrays)
    Path(f.name).replace(path)


def training_key(cfg, job):
    settings = asdict(cfg)
    for name in ("recall_dt", "trials", "p_intervals", "networks"):
        settings.pop(name)
    return json.dumps([1, settings, job], sort_keys=True)


def job_key(cfg, job):
    return json.dumps([1, asdict(cfg), job], sort_keys=True)


def train(net, cfg, key, checkpoint):
    """Accumulate the sampled and dense time averages. Resume exactly if possible."""
    total = steps(cfg.duration, cfg.train_dt)
    first = steps(cfg.start, cfg.train_dt)
    stride = steps(cfg.sample_interval, cfg.train_dt)
    n_samples = (total - first) // stride + 1
    samples = np.zeros(n_samples)
    next_step = 1
    dense_sum = 0.0
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as z:
            if z["key"].item() != key:
                raise ValueError(f"Incompatible checkpoint {checkpoint}. Choose another output.")
            net.x, net.j = z["x"], z["j"]
            samples = z["samples"]
            dense_sum = z["dense_sum"].item()
            next_step = z["step"].item() + 1
            net.rng.set_state(("MT19937", z["keys"], z["pos"].item(),
                               z["cached"].item(), z["gaussian"].item()))
    # For long jobs, losing a process costs at most 1/20 of its training time.
    every = max(total // 20, 25000)
    for k in range(next_step, total + 1):
        net.step()
        if k >= first:
            m = net.overlap()
            dense_sum += m
            if (k - first) % stride == 0:
                samples[(k - first) // stride] = m
        if k % every == 0 and k < total:
            _, keys, pos, cached, gaussian = net.rng.get_state()
            atomic_npz(checkpoint, key=key, x=net.x, j=net.j, step=k, samples=samples,
                       dense_sum=dense_sum, keys=keys, pos=pos, cached=cached, gaussian=gaussian)
            print(f"{checkpoint.stem}  {100*k/total:.0f}% trained", flush=True)
    if not np.isfinite(samples).all() or not np.isfinite(net.j).all():
        raise FloatingPointError("Non-finite training result. Check time steps and parameters.")
    return samples, dense_sum / (total - first + 1)


def result_path(folder, index):
    return folder / f"job_{index:03d}.npz"


def run_job(cfg, folder, index):
    """Train once for each (Ds, Dn, network), then reuse the frozen weights."""
    job = cfg.jobs[index]
    ds, dn, seed = job
    key = training_key(cfg, job)
    path = result_path(folder, index)
    weights = folder / f"trained_{index:03d}.npz"
    checkpoint = folder / f"progress_{index:03d}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if z["key"].item() == job_key(cfg, job):
                return index, "cached"
        raise ValueError(f"Incompatible result {path}. Choose another output.")

    with threadpool_limits(limits=1, user_api="blas"):
        net = Network(cfg.model, seed, ds, dn, cfg.train_dt)
        if weights.exists():
            with np.load(weights, allow_pickle=False) as z:
                if z["key"].item() != key:
                    raise ValueError(f"Incompatible weights {weights}. Choose another output.")
                net.j, net.xi, net.eta = z["j"], z["xi"], z["eta"]
                samples, dense = z["samples"], z["dense"].item()
        else:
            samples, dense = train(net, cfg, key, checkpoint)
            atomic_npz(weights, key=key, j=net.j, eta=net.eta, xi=net.xi,
                       samples=samples, dense=dense)
            checkpoint.unlink(missing_ok=True)
        # The perturbations are keyed independently of the process / job order.
        seed_parts = (seed, round(ds * 1000), round(dn * 1000), 2026)
        recall = perturbed_recall(net, cfg.amplitudes, cfg.trials, cfg.recall_dt, seed_parts)
        if not np.isfinite(recall).all():
            raise FloatingPointError("Non-finite recall result.")
        atomic_npz(path, key=job_key(cfg, job), ds=ds, dn=dn, seed=seed,
                   samples=samples, dense=dense, stability=net.stability(),
                   row_norm_sq=np.sum(net.j**2, axis=1), p=cfg.amplitudes, recall=recall)
    return index, "finished"
