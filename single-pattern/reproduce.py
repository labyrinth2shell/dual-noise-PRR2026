"""Reproduce the single-pattern results from the command line or notebook."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
import multiprocessing
from pathlib import Path
import platform

import matplotlib
import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from single_pattern import analysis, experiment, model


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fig1", "theory", "demo", "paper"),
                        help="Fig. 1 only, theory, reduced simulation, or full-size simulation")
    parser.add_argument("--output", type=Path, default=Path("results"),
                        help="Base directory. Each mode has its own subdirectory.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Independent network simulations in parallel")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--job", type=int, help="Train and test only this zero-based job index")
    group.add_argument("--collect", action="store_true",
                       help="Assemble existing job files without starting any Fig. 2 simulations")
    parser.add_argument("--train-dt", type=float, help="Fig. 2 training time step")
    parser.add_argument("--recall-dt", type=float, help="Fig. 2 recall time step")
    parser.add_argument("--fig1-alpha", type=float, default=0.001,
                        help="Fig. 1 scaling coefficient (default 0.001)")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if not np.isfinite(args.fig1_alpha) or args.fig1_alpha <= 0:
        parser.error("--fig1-alpha must be positive and finite.")
    if args.mode in ("fig1", "theory") and (
        args.job is not None or args.collect or args.train_dt is not None
        or args.recall_dt is not None or args.workers != 1
    ):
        parser.error("Fig. 2 simulation options require the demo or paper mode.")
    if args.job is not None and args.workers != 1:
        parser.error("--job runs a single job, so omit --workers.")
    return args


def run_jobs(cfg, folder, workers):
    count = len(cfg.jobs)
    print(f"{count} jobs, {workers} worker(s). Completed jobs will be reused.", flush=True)
    if workers == 1:
        for i in range(count):
            _, status = experiment.run_job(cfg, folder, i)
            print(f"{i + 1}/{count}   job {i} {status}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = [pool.submit(experiment.run_job, cfg, folder, i) for i in range(count)]
            for n, future in enumerate(as_completed(tasks), 1):
                i, status = future.result()
                print(f"{n}/{count}   job {i} {status}", flush=True)


def main(argv=None):
    args = arguments(argv)
    out = args.output / args.mode
    out.mkdir(parents=True, exist_ok=True)
    cfg = None
    full = None
    label = "Adiabatic mean-field theory"
    if args.mode in ("paper", "demo"):
        base = experiment.PAPER if args.mode == "paper" else experiment.DEMO
        cfg = replace(base,
                      train_dt=base.train_dt if args.train_dt is None else args.train_dt,
                      recall_dt=base.recall_dt if args.recall_dt is None else args.recall_dt)
        cfg.validate()
        jobs = out / "jobs"
        jobs.mkdir(exist_ok=True)
        if args.job is not None:
            if not 0 <= args.job < len(cfg.jobs):
                raise SystemExit(f"Choose a job index from 0 through {len(cfg.jobs) - 1}.")
            index, status = experiment.run_job(cfg, jobs, args.job)
            print(f"Job {index} {status} in {jobs}")
            return out
        if not args.collect:
            run_jobs(cfg, jobs, args.workers)
        full = analysis.aggregate(out, cfg)
        description = "Reduced simulation" if args.mode == "demo" else "Single-pattern simulation"
        label = f"{description}   |   N = {cfg.model.n}, {cfg.networks} networks"

    # The plotting code is unnecessary in worker processes.
    from single_pattern import figures
    metadata = {
        "mode": args.mode,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "fig1": {"model": asdict(model.Model(alpha=args.fig1_alpha)), "seed": 0,
                 "Ds": 0, "Dn": 0.1, "dt": 0.05, "sample_interval": 1.0},
    }
    with threadpool_limits(limits=1, user_api="blas"):
        print("Computing Fig. 1 ...", flush=True)
        t, traces, m = model.figure1(args.fig1_alpha)
        analysis.write_csv(out / "fig1.csv", "t " + " ".join(f"x{i+1}" for i in range(10)) + " m",
                           np.column_stack((t, traces, m)))
        figures.save(figures.figure1(t, traces, m, args.fig1_alpha), out, "fig1")
        if args.mode != "fig1":
            metadata.update({
                "fig2_simulation": asdict(cfg) if cfg else None,
                "fig2_theory": {"beta": 10, "tau_j": 10, "alpha": 0.001, "epsilon": 1e-5},
                "pc_threshold": 0.95, "fig4": {"Ds": 0.1, "Dn": 0.01},
            })
            print("Computing the AMF noise sweeps and rendering Figs. 2 and 4 ...", flush=True)
            theory = analysis.theory(out)
            figures.save(figures.figure2(theory, full, label=label), out, "fig2")
            figures.save(figures.figure4(out), out, "fig4")
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Results in {out}")
    return out


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
