#!/usr/bin/env python3
"""Exact-identity tests for the hybrid randomized-smoothing reproduction (nf7JT1jCSy)."""
import os, sys
import numpy as np
import pytest
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import hybrid_rs_cr as h


def test_gaussian_limit_is_cohen_2019():
    """V(t*;r) with gamma=1 == Phi(Phi^{-1}(pA) - r/sigma)  (Cohen 2019, exact)."""
    pc, pa, g = h.trivial_discrete_channel()
    for pA in [0.7, 0.85, 0.95]:
        for r in [0.2, 0.5, 1.0]:
            ts = h.solve_t_star(pA, r, 0.5, pc, g)
            assert abs(h.V_sigma(ts, r, 0.5, pa, g) - h.gaussian_cert(pA, r, 0.5)) < 1e-6


def test_gaussian_certified_radius_is_cohen():
    """Certified radius with gamma=1 == sigma(Phi^{-1}(pA)-Phi^{-1}(tau)) (Cohen 2019)."""
    pc, pa, g = h.trivial_discrete_channel()
    for pA in [0.7, 0.9]:
        for tau in [0.1, 0.2]:
            r = h.certify_radius(pA, tau, 0.5, pc, pa, g, r_max=20.0)
            assert abs(r - h.gaussian_certified_radius(pA, tau, 0.5)) < 1e-3


def test_discrete_limit_staircase():
    """F(t;r) -> sum p_clean 1{gamma<=t} as sigma -> infinity."""
    pc, pa, g = h.generic_discrete_channel()
    t = 1.0
    staircase = float(np.sum(pc * (g <= t)))
    assert abs(h.F_sigma(t, 0.3, 1e5, pc, g) - staircase) < 1e-3


def test_certificate_tight_at_boundary():
    """At the certified radius r*, V(t*(r*);r*) == tau (tight lower bound)."""
    pc, pa, g = h.generic_discrete_channel()
    tau = 0.2
    for pA in [0.7, 0.8, 0.9]:
        r = h.certify_radius(pA, tau, 0.5, pc, pa, g, r_max=20.0)
        ts = h.solve_t_star(pA, r, 0.5, pc, g)
        assert abs(h.V_sigma(ts, r, 0.5, pa, g) - tau) < 1e-3


def test_hybrid_strictly_below_gaussian():
    """A non-trivial discrete channel tightens the cert (radius < pure-Gaussian)."""
    pc, pa, g = h.generic_discrete_channel()
    r_g = h.gaussian_certified_radius(0.8, 0.2, 0.5)
    r_h = h.certify_radius(0.8, 0.2, 0.5, pc, pa, g, r_max=20.0)
    assert 0 < r_h < r_g


def test_np_optimality_montecarlo():
    """Closed-form V == Monte-Carlo NP worst-case p_adv (generic channel)."""
    pc, pa, g = h.generic_discrete_channel()
    pA, r, sigma = 0.75, 0.4, 0.5
    ts = h.solve_t_star(pA, r, sigma, pc, g)
    V_closed = h.V_sigma(ts, r, sigma, pa, g)
    rng = np.random.default_rng(0); N = 1_000_000
    z1c = rng.choice(len(pc), size=N, p=pc); z2c = rng.normal(0, sigma, size=N)
    gjc = g[z1c] * np.exp((2 * r * z2c - r * r) / (2 * sigma * sigma))
    thr = np.sort(gjc)[int(pA * N) - 1]
    z1a = rng.choice(len(pa), size=N, p=pa); z2a = rng.normal(r, sigma, size=N)
    gja = g[z1a] * np.exp((2 * r * z2a - r * r) / (2 * sigma * sigma))
    V_mc = float(np.mean(gja <= thr))
    assert abs(V_closed - V_mc) / V_closed < 0.06


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
