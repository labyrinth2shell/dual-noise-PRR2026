"""Regression checks for the stochastic model, the AMF solver and the pipeline."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from threadpoolctl import threadpool_limits

from single_pattern import amf, analysis, experiment as exp
from single_pattern.model import Model, Network, critical_p, initialize, recall


class Dynamics(unittest.TestCase):
    def test_euler_step_both_noise_sources(self):
        cfg = Model(n=11, beta=4, alpha=.003, tau_j=7)
        ds, dn, dt = .5, .25, .02
        net = Network(cfg, 13, ds, dn, dt)
        rng, eta, xi, j, x = initialize(cfg.n, 13)
        x_new = x + dt * (np.tanh(cfg.beta * (j @ x + eta)) - x)
        x_new += np.sqrt(2 * dn * dt) * rng.randn(cfg.n)
        change = np.outer(xi - x, x) / cfg.n
        change += cfg.alpha * (1 - np.sum(j*j, axis=1))[:, None] * j
        j_new = j + dt * change / cfg.tau_j
        j_new += np.sqrt(2 * ds * dt / (cfg.n * cfg.tau_j**2)) * rng.randn(cfg.n, cfg.n)
        np.fill_diagonal(j_new, 0)
        net.step()
        assert_allclose(net.j, j_new, atol=1e-14)
        assert_allclose(net.x, x_new, atol=1e-14)
        assert_allclose(net.stability(), xi * (j_new @ xi + eta), atol=1e-14)

    def test_first_trace_sample(self):
        with threadpool_limits(limits=1, user_api="blas"):
            net = Network(Model(), 0, 0., .1, .05)
            net.step()
        self.assertAlmostEqual(net.overlap(), .00990318872, places=9)
        assert_allclose(net.x[:3], [.09890408, .03145302, .18731588], atol=1e-8)

    def test_recall_window_and_frozen_synapses(self):
        j = np.zeros((4, 4))
        eta = np.ones(4)
        xi = -eta
        m = recall(j, eta, xi, 1.0, dt=.1, duration=.5, start=.3)
        # For J=0, x(k) = tanh(1) + (x0 - tanh(1))*0.9**k.
        expected = np.tanh(1) + (-1 - np.tanh(1)) * np.mean([.9**4, .9**5])
        self.assertAlmostEqual(m, -expected)
        assert_array_equal(j, 0)
        assert_array_equal(xi, -1)

    def test_first_crossing_and_censoring(self):
        p = np.arange(4)
        curve = [1., .9, .99, .8]
        self.assertAlmostEqual(critical_p(p, curve), .5)
        self.assertEqual(critical_p(p, curve, interpolate=False), 1.)
        self.assertEqual(critical_p(p, [.94, .9, .8, .7]), 0)
        self.assertTrue(np.isnan(critical_p(p, np.ones(4))))
        with self.assertRaises(ValueError):
            critical_p(p, [1., .9, np.nan, .5])


class Theory(unittest.TestCase):
    def test_notebook_reference_values(self):
        # Independently evaluated with the original nested u-grid quadrature.
        expected = [
            (.99755428, .99901350, .45, .4214708),
            (.99282639, .99270760, 2.65, .9363355),
            (.96596201, .97140090, .65, .6682452),
            (.92583763, .92654230, 2.85, .9404572),
        ]
        p = np.linspace(0, 3.5, 71)
        for (ds, dn), target in zip(analysis.CORNERS, expected):
            with self.subTest(ds=ds, dn=dn):
                state = amf.solve(ds, dn)
                self.assertAlmostEqual(state.density.sum() * amf.DS_GRID, 1.)
                self.assertGreaterEqual(state.density.min(), 0.)
                r = amf.recall_curve(state, ds, p)
                result = (state.m, amf.one_step(ds, dn),
                          critical_p(p, r, interpolate=False), r[60])
                assert_allclose(result, target, rtol=0, atol=2e-6)

    def test_stationary_domain_and_convergence(self):
        with self.assertRaises(ValueError):
            amf.solve(0, .1)
        with self.assertRaises(RuntimeError):
            amf.solve(.1, 1, max_iter=1)


class Pipeline(unittest.TestCase):
    def test_design(self):
        cfg = exp.PAPER
        cfg.validate()
        self.assertEqual(len(set(cfg.jobs)), 320)
        self.assertEqual(len(set(job[:2] for job in cfg.jobs)), 32)
        self.assertEqual((cfg.duration - cfg.start) / cfg.sample_interval + 1, 40)
        self.assertEqual(len(cfg.amplitudes), 31)
        with self.assertRaises(ValueError):
            replace(cfg, recall_dt=.17).validate()

    def test_interruption_preserves_rng_and_observables(self):
        # Split a small training trajectory after one sample. The odd neuron
        # count also exercises the cached Gaussian in the MT19937 state.
        cfg = replace(exp.DEMO, model=Model(n=7), duration=1, start=.15, sample_interval=.05)
        ds, dn, seed = cfg.jobs[0]
        with TemporaryDirectory() as folder:
            file = Path(folder) / "progress.npz"
            net = Network(cfg.model, seed, ds, dn, cfg.train_dt)
            other = Network(cfg.model, seed, ds, dn, cfg.train_dt)
            expected = exp.train(net, cfg, "test", file)
            for _ in range(3):
                other.step()
            _, keys, pos, cached, gaussian = other.rng.get_state()
            samples = np.zeros_like(expected[0])
            samples[0] = other.overlap()
            exp.atomic_npz(file, key="test", x=other.x, j=other.j, step=3, samples=samples,
                           dense_sum=samples[0], keys=keys, pos=pos, cached=cached,
                           gaussian=gaussian)
            resumed = Network(cfg.model, seed, ds, dn, cfg.train_dt)
            actual = exp.train(resumed, cfg, "test", file)
            assert_array_equal(actual[0], expected[0])
            self.assertEqual(actual[1], expected[1])
            assert_array_equal(net.j, resumed.j)
            assert_array_equal(net.x, resumed.x)

    def test_collect_and_cache(self):
        cfg = replace(exp.DEMO, model=Model(n=9), duration=1, start=.5, sample_interval=.1,
                      noise_intervals=1, p_intervals=2)
        with TemporaryDirectory() as folder:
            out = Path(folder)
            jobs = out / "jobs"
            jobs.mkdir()
            with self.assertRaises(FileNotFoundError):
                analysis.aggregate(out, cfg)
            for i in range(len(cfg.jobs)):
                self.assertEqual(exp.run_job(cfg, jobs, i), (i, "finished"))
            self.assertEqual(exp.run_job(cfg, jobs, 0), (0, "cached"))
            with self.assertRaises(ValueError):
                exp.run_job(replace(cfg, recall_dt=.05), jobs, 0)
            summary = analysis.aggregate(out, cfg)
            self.assertEqual(len(summary.m), 4)
            for edges, hist in summary.density.values():
                self.assertAlmostEqual(np.diff(edges) @ hist, 1.)
            with np.load(exp.result_path(jobs, 0)) as z:
                self.assertEqual(z["recall"].shape, (3, 2))
                self.assertEqual(z["samples"].shape, (6,))


if __name__ == "__main__":
    unittest.main()
