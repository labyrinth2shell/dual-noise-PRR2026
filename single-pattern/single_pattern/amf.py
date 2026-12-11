"""Adiabatic mean-field calculation for a single learned input–target pair."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import erf

from .model import Model


S = np.linspace(-5.0, 50.0, 1500)
DS_GRID = S[1] - S[0]
EPS = 1e-5  # Offset applied to both training intensities in the Fig. 2 notebook.


@dataclass
class Stationary:
    m: float
    density: np.ndarray
    sigma: float
    diffusion: float
    gamma: float
    iterations: int


def parameters(ds, dn, m, model=Model()):
    """R, gamma, Sigma and D' in Eqs. (6)–(10). Use paper noise units."""
    r = 0.5 + np.sqrt(0.25 + ds / (model.alpha * model.tau_j))
    gamma = model.alpha * (r - 1)
    sigma = np.sqrt(r * (dn + 2 * (1 - m)))
    diffusion = (ds + m**2 * dn) / model.tau_j
    return r, gamma, sigma, diffusion


def potential(s, m, gamma, sigma):
    """Return scaling and Hebbian components of Eq. (12), in that order."""
    scaling = 0.5 * gamma * s**2
    if sigma == 0:
        return scaling, m * (np.abs(s) - s)
    z = s / (np.sqrt(2.0) * sigma)
    hebbian = m * (s * (erf(z) - 1) + np.sqrt(2 / np.pi) * sigma * np.exp(-z**2))
    return scaling, hebbian


def response(sigma, beta):
    """Finite-gain Gaussian average of tanh on the uniform stability grid."""
    rate = np.tanh(beta * S)
    if sigma == 0:
        return rate
    return gaussian_filter1d(rate, sigma / DS_GRID, mode="nearest", truncate=6)


def solve(ds, dn, model=Model(), *, eps=EPS, tol=1e-5, max_iter=50):
    """Compute P_st and m using the damped iteration of Eqs. (7)–(12)."""
    if ds <= 0 or dn < 0 or eps < 0:
        raise ValueError("The confined stationary solution needs Ds > 0 and Dn >= 0.")
    m = 1.0
    for i in range(1, max_iter + 1):
        _, gamma, sigma, diffusion = parameters(ds + eps, dn + eps, m, model)
        a, b = potential(S, m, gamma, sigma)
        v = a + b
        pdf = np.exp(-(v - v.min()) / diffusion)
        pdf /= pdf.sum() * DS_GRID
        updated = 0.5 * (m + pdf @ response(sigma, model.beta) * DS_GRID)
        if abs(updated - m) < tol:
            # As in the notebook, keep the density used for this final update.
            return Stationary(updated, pdf, sigma, diffusion, gamma, i)
        m = updated
    raise RuntimeError(f"AMF failed to converge for Ds={ds}, Dn={dn}.")


def one_step(ds, dn, model=Model()):
    """Eq. (13), using the stationary R and m=1 as in the plotting code."""
    _, gamma, sigma, d = parameters(ds + EPS, dn + EPS, 1.0, model)
    return 1 - gamma * (np.sqrt(np.pi / 2) * sigma + np.sqrt(2 * d / (np.pi * gamma)))


def recall_curve(state, ds, p, model=Model()):
    """Broaden the learned density with N(0, p²) and evaluate recall once."""
    # Neural noise is off. The learned m and R determine the remaining field width.
    _, _, sigma, _ = parameters(ds, 0.0, state.m, model)
    rate = response(sigma, model.beta)
    overlaps = np.empty(len(p))
    for i, width in enumerate(p):
        density = state.density
        if width > 0:
            density = gaussian_filter1d(density, width / DS_GRID, mode="constant",
                                        cval=0.0, truncate=4)
        overlaps[i] = density @ rate / density.sum()
    return overlaps
