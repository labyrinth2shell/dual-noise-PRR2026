"""Matplotlib versions of the single-pattern panels. No external fonts or TeX."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullFormatter
import numpy as np

from . import amf
from .analysis import CORNERS, LIMITS, write_csv
from .experiment import noise_levels

INK = "#202938"
GREY = "#586878"
PAIRS = (("#2166ac", "#079784"), ("#8046a3", "#df571c"))
RECALL = ("#779f11", "#087642")
PAPER_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "mathtext.fontset": "dejavusans",
    "axes.labelsize": 11, "axes.titlesize": 10, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": GREY, "ytick.color": GREY,
    "axes.edgecolor": GREY, "axes.linewidth": 0.8, "pdf.fonttype": 42,
    "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
}


@mpl.rc_context(PAPER_STYLE)
def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(Path(out) / f"{name}.{ext}", dpi=180, facecolor="white",
                    bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


@mpl.rc_context(PAPER_STYLE)
def figure1(t, traces, m, alpha):
    fig, ax = plt.subplots(figsize=(5.7, 3.25))
    for i, color in enumerate(plt.get_cmap("tab10").colors):
        ax.plot(t, traces[:, i], color=color, lw=0.7, alpha=0.85)
    ax.set(xlabel="Time", ylabel=r"$x_i$", xlim=(-2, 151), xticks=[0, 50, 100, 150],
           yticks=[-2, -1, 0, 1, 2], ylim=(-2.4, 2.4))
    ax.set_title(rf"$D_s=0,\ D_n=0.1,\ \alpha={alpha:g}$", loc="left", pad=9)
    other = ax.twinx()
    other.spines["right"].set_visible(True)
    other.plot(t, m, color="#121821", lw=2.7)
    other.set(ylabel=r"$m$", ylim=(-0.07, 1.07), yticks=[0, 0.5, 1])
    return fig


def _line(values, axis, fixed, grid=None):
    points = sorted((key[1-axis], y) for key, y in values.items()
                    if key[axis] == fixed and (grid is None or key[1-axis] in grid))
    return np.array(points).T


def _inset(parent, axis, full):
    inset = parent.inset_axes([0.075, 0.72, 0.43, 0.265])
    for k, fixed in enumerate(LIMITS):
        if axis == 1 and k == 0:
            continue
        x, y = _line(full.pc, axis, fixed)
        mask = (x > 0.01) & (y > 0)
        inset.scatter(x[mask], y[mask], c=PAIRS[axis][k], s=9)
    x = np.geomspace(0.1, 1, 100)
    power = [0.5, 0.18][axis]
    inset.plot(x, [1.88, 2.70][axis] * x**power, color=GREY, lw=0.95)
    inset.set(xscale="log", yscale="log", xlim=(0.09, 1.15))
    for coord in (inset.xaxis, inset.yaxis):
        coord.set_major_formatter(NullFormatter())
        coord.set_minor_formatter(NullFormatter())
    inset.tick_params(which="both", length=1.8)
    inset.spines[["top", "right"]].set_visible(True)
    inset.text(1.08, 0.63, [r"$D_n^{0.5}$", r"$D_s^{0.18}$"][axis],
               transform=inset.transAxes, ha="left", va="center", fontsize=8)


def _panel(ax, letter):
    ax.text(-0.18, 1.08, letter, transform=ax.transAxes, fontweight="bold", fontsize=14)


@mpl.rc_context(PAPER_STYLE)
def figure2(theory, full=None, *, label="AMF only", point_label="Simulation"):
    """Build the four panels from an AMF sweep and optional simulation sweep."""
    fig = plt.figure(figsize=(12.8, 6.8))
    top = fig.add_gridspec(1, 4, left=.065, right=.99, bottom=.595, top=.894, wspace=.34)
    bottom = fig.add_gridspec(1, 5, left=.065, right=.99, bottom=.129, top=.39,
                             wspace=.40, width_ratios=[1.24, 1, 1, 1, 1])
    axes = [fig.add_subplot(cell) for cell in top]
    bot = [fig.add_subplot(cell) for cell in bottom]
    for ax, letter in zip([axes[0], axes[2], bot[0], bot[1]], "ACBD"):
        _panel(ax, letter)
    for axis in range(2):
        a, c = axes[axis], axes[2 + axis]
        variable = ["n", "s"][axis]
        constant = ["s", "n"][axis]
        for k, fixed in enumerate(LIMITS):
            color = PAIRS[axis][k]
            a.plot(*_line(theory.m, axis, fixed, noise_levels(8)), color=color,
                   label=rf"$D_{constant}={fixed:g}$")
            a.plot(*_line(theory.one_step, axis, fixed, noise_levels(8)),
                   color=color, ls="--", lw=1.35, alpha=.78)
            c.plot(*_line(theory.pc, axis, fixed, noise_levels(60)), color=color,
                   label=rf"$D_{constant}={fixed:g}$")
            if full is not None:
                for ax, data in [(a, full.m), (c, full.pc)]:
                    ax.scatter(*_line(data, axis, fixed), s=23, color=color,
                               edgecolor="white", lw=.35, zorder=4)
        for ax in (a, c):
            ax.set(xlabel=rf"$D_{variable}$", xticks=[0, .5, 1], xlim=(-.028, 1.04))
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.26),
                      frameon=False, ncol=2, fontsize=8.5, handlelength=1.4,
                      columnspacing=1.35, handletextpad=.5)
        lower = .90 if full is None else min(.90, min(full.m.values()) - .01)
        upper = 1.01 if full is None else max(1.01, max(full.m.values()) + .006)
        a.set(ylabel=r"$m$", ylim=(lower, upper))
        a.yaxis.set_major_locator(MaxNLocator(5))
        ceiling = 4.3 if axis == 1 and full is not None else 3.3
        c.set(ylabel=r"$p_c$", ylim=(-.1, ceiling), yticks=[0, 1, 2, 3])
        if full is not None:
            _inset(c, axis, full)

    b = bot[0]
    b.set(xlabel=r"$p$", ylabel=r"$m$", xlim=(-.05, 3.55), xticks=[0, 1, 2, 3],
          title=r"$D_s=0.01$")
    for dn, color in zip(LIMITS, RECALL):
        key = (0.01, dn)
        b.plot(theory.p, theory.recall[key], color=color, label=rf"$D_n={dn:g}$")
        if full is not None:
            b.scatter(full.p, full.recall[key], s=13, color=color, zorder=4,
                      edgecolor="white", lw=.25)
    b.set_ylim(min(-.035, b.get_ylim()[0]), 1.055)
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2, fontsize=8.5,
             frameon=False, handlelength=1.4, columnspacing=1.35, handletextpad=.5)
    for i, (ax, key) in enumerate(zip(bot[1:], CORNERS)):
        if full is not None:
            edges, hist = full.density[key]
            ax.stairs(hist, edges, fill=True, color="#abb5bd")
        ax.plot(*theory.density[key], color=INK)
        roman = ["i", "ii", "iii", "iv"][i]
        ax.set(title=rf"({roman})  $({key[0]:g}, {key[1]:g})$", xlabel=r"$s$",
               xlim=(-5, 20), xticks=[0, 10, 20])
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if i == 0:
            ax.set_ylabel(r"$P_{\rm st}(s)$")
    fig.text(.69, .01, r"Panel D shows $(D_s,D_n)$ above each distribution.",
             ha="center", color=GREY, fontsize=9)
    fig.text(.025, .988, label, fontsize=10, color=INK, va="top", fontweight="bold")
    handles = [Line2D([], [], color=INK, label="AMF"),
               Line2D([], [], color=INK, ls="--", label="One step (A)")]
    if full is not None:
        handles.insert(0, Line2D([], [], marker="o", ms=5, ls="", color=INK, label=point_label))
        handles.append(mpl.patches.Patch(color="#abb5bd", label="Histogram (D)"))
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False,
               bbox_to_anchor=(1., 1.004), handlelength=1.8, columnspacing=1.5)
    return fig


@mpl.rc_context(PAPER_STYLE)
def figure4(out):
    """Single-pattern potential schematic in Appendix 1."""
    ds, dn = 0.1, 0.01
    state = amf.solve(ds, dn)
    s = amf.S
    gamma, sigma, d = state.gamma, state.sigma, state.diffusion
    scaling, hebb = amf.potential(s, state.m, gamma, sigma)
    write_csv(out / "fig4.csv", "s scaling hebbian density",
              zip(s, scaling, hebb, state.density))
    fig, ax = plt.subplots(figsize=(6.1, 3.6))
    other = ax.twinx()
    other.spines["right"].set_visible(True)
    other.fill_between(s, state.density, color="#b5d8ef", alpha=.64)
    other.plot(s, state.density, color="#1567ac", lw=1.4)
    other.set(ylabel=r"$P_{\rm st}(s)$", ylim=(-.018, .54))
    other.tick_params(axis="y", colors="#1567ac")
    other.yaxis.label.set_color("#1567ac")
    ax.set_zorder(other.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot(s, hebb, color="#168041", label="Hebbian")
    ax.plot(s, scaling, color="#bf2686", label="Synaptic scaling")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .7))
    ax.set(xlabel=r"$s$", ylabel="Potential", xlim=(-1, 8), ylim=(-.07, 2.1))
    peak = s[np.argmax(state.density)]
    left = peak - np.sqrt(sigma*d)
    right = peak + np.sqrt(d/gamma)
    for x in (left, peak, right):
        ax.axvline(x, ymax=.94, color=GREY, lw=.8, ls="--")
    ax.text(peak + .05, .07, r"$s^*$", color=INK)
    ax.annotate(r"$\sqrt{\Sigma D'}$", xy=((peak + left)/2, 1.95),
                xytext=(peak - .6, 2.25), ha="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=.8), annotation_clip=False)
    ax.annotate("", xy=(peak, 1.97), xytext=(right, 1.97),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=.8))
    ax.text((peak+right)/2, 2.25, r"$\sqrt{D'/\gamma}$", ha="center")
    ax.text(.99, 1.055, r"$D_s=0.1,\ D_n=0.01$", ha="right", transform=ax.transAxes)
    return fig
