"""Panel-level data for Fig. 2. All reported noise and p values are in paper units."""

import csv
from dataclasses import dataclass
from itertools import product

import numpy as np

from . import amf
from .experiment import conditions, job_key, noise_levels, result_path
from .model import critical_p


LIMITS = (0.01, 1.0)
CORNERS = tuple(product(LIMITS, repeat=2))


@dataclass
class Sweep:
    # Each dictionary is keyed by (Ds, Dn). Histograms use bin edges.
    m: dict
    pc: dict
    p: np.ndarray
    recall: dict
    density: dict
    one_step: dict | None = None


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([f"{x:.12g}" if isinstance(x, (float, np.floating)) else x
                             for x in row])


def write_recall(path, sweep):
    write_csv(path, "Ds Dn p m", ((ds, dn, p, overlap)
              for (ds, dn), curve in sweep.recall.items()
              for p, overlap in zip(sweep.p, curve)))


def theory(out):
    # A uses nine sampled noise levels. C uses a denser grid (61 values).
    # Keep the union to avoid interpolating either panel.
    levels = sorted(set(noise_levels(8) + noise_levels(60)))
    result = Sweep({}, {}, np.linspace(0, 3.5, 71), {}, {}, {})
    rows = []
    for key in conditions(levels):
        ds, dn = key
        state = amf.solve(ds, dn)
        result.m[key] = state.m
        result.one_step[key] = amf.one_step(ds, dn)
        r = amf.recall_curve(state, ds, result.p)
        result.recall[key] = r
        result.pc[key] = critical_p(result.p, r, interpolate=False)
        if key in CORNERS:
            result.density[key] = amf.S, state.density
        rows.append((ds, dn, state.m, result.one_step[key], result.pc[key],
                     state.sigma, state.gamma, state.diffusion, state.iterations))
    write_csv(out / "fig2_amf.csv", "Ds Dn m m_one_step pc Sigma gamma D_eff iterations", rows)
    write_recall(out / "fig2_recall_amf.csv", result)
    write_csv(out / "fig2_density_amf.csv", "Ds Dn s density",
              ((ds, dn, x, y) for (ds, dn), (grid, pdf) in result.density.items()
               for x, y in zip(grid, pdf)))
    return result


def aggregate(out, cfg):
    """Pool across networks and perturbations before applying the threshold."""
    folder = out / "jobs"
    jobs = cfg.jobs
    missing = [i for i in range(len(jobs)) if not result_path(folder, i).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} incomplete jobs. First missing index {missing[0]}.")
    result = Sweep({}, {}, cfg.amplitudes, {}, {})
    network_rows, rows = [], []
    for offset in range(0, len(jobs), cfg.networks):
        key = jobs[offset][:2]
        overlaps, stability, recalls, dense = [], [], [], []
        for i in range(offset, offset + cfg.networks):
            with np.load(result_path(folder, i), allow_pickle=False) as z:
                if z["key"].item() != job_key(cfg, jobs[i]):
                    raise ValueError(f"Incompatible configuration in job {i}.")
                overlaps.append(z["samples"].mean())
                dense.append(z["dense"].item())
                stability.append(z["stability"])
                recalls.append(z["recall"])
                network_rows.append((*jobs[i], overlaps[-1], dense[-1], z["row_norm_sq"].mean()))
        result.m[key] = np.mean(overlaps)
        result.recall[key] = np.mean(recalls, axis=(0, 2))
        result.pc[key] = critical_p(result.p, result.recall[key])
        if key in CORNERS:
            hist, edges = np.histogram(np.concatenate(stability), bins=50, density=True)
            result.density[key] = edges, hist
        rows.append((*key, result.m[key], np.mean(dense), result.pc[key]))
    write_csv(out / "fig2_full.csv", "Ds Dn m m_dense pc", rows)
    write_csv(out / "fig2_networks.csv", "Ds Dn seed m m_dense R", network_rows)
    write_recall(out / "fig2_recall_full.csv", result)
    write_csv(out / "fig2_histograms.csv", "Ds Dn s_left s_right density",
              ((ds, dn, left, right, y)
               for (ds, dn), (edges, hist) in result.density.items()
               for left, right, y in zip(edges, edges[1:], hist)))
    return result
