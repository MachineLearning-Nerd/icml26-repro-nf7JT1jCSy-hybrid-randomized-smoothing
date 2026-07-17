#!/usr/bin/env python3
"""Clean-room hybrid randomized-smoothing certificate (ICML 2026,
"Certified Robustness under Heterogeneous Perturbations via Hybrid Randomized
Smoothing", Delattre et al.; arXiv 2605.12876; OpenReview nf7JT1jCSy).

Theorem 4.2 (closed form). Hybrid input (discrete z1, continuous z2 with Gaussian
noise N(0,sigma^2 I)). Clean smoothed class prob pA = g(x). Adversary shifts the
discrete channel by likelihood ratio gamma1_i = p1(z1_i|x_adv)/p1(z1_i|x) and the
continuous part by radius r = ||x2_adv - x2||_2. Then:

  F(t; r) = sum_i p_clean_i * Phi( (r^2/2 + sigma^2 (log t - log gamma1_i)) / (sigma r) )
  unique t*(r) solves  F(t*; r) = pA
  worst-case p_adv = V(t*; r) = sum_i p_adv_i * Phi( (r^2/2 + sigma^2(log t*-log gamma1_i))/(sigma r) - r/sigma )

Implemented in numpy/scipy (no torch), mirroring official src/hybrid_rs/utils_hybrid.py.
"""
import numpy as np
from scipy.stats import norm

Phi = norm.cdf
InvPhi = norm.ppf
_EPS = 1e-12


def F_sigma(t, r, sigma, p_clean, gamma):
    """F(t; r) = sum_i p_clean_i Phi((r^2/2 + sigma^2(log t - log gamma_i))/(sigma r))."""
    arg = (0.5 * r * r + sigma * sigma * (np.log(t + _EPS) - np.log(gamma + _EPS))) / (sigma * r + _EPS)
    return float(np.sum(p_clean * Phi(arg)))


def V_sigma(t, r, sigma, p_adv, gamma):
    """V(t; r) = sum_i p_adv_i Phi( (...)/(sigma r) - r/sigma)."""
    arg = (0.5 * r * r + sigma * sigma * (np.log(t + _EPS) - np.log(gamma + _EPS))) / (sigma * r + _EPS) - r / (sigma + _EPS)
    return float(np.sum(p_adv * Phi(arg)))


def solve_t_star(pA, r, sigma, p_clean, gamma):
    """Bisection: unique t*>0 with F(t*;r)=pA (F strictly increasing in t)."""
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if F_sigma(mid, r, sigma, p_clean, gamma) >= pA:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def certify_radius(pA, tau, sigma, p_clean, p_adv, gamma, r_max=20.0):
    """Largest certified radius r with V(t*(r); r) >= tau (paper's 1-tau threshold)."""
    lo, hi = 0.0, float(r_max)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        ts = solve_t_star(pA, mid, sigma, p_clean, gamma)
        if V_sigma(ts, mid, sigma, p_adv, gamma) >= tau:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gaussian_cert(pA, r, sigma):
    """Cohen et al. 2019 Gaussian randomized-smoothing cert: Phi(Phi^{-1}(pA) - r/sigma)."""
    return float(Phi(InvPhi(pA) - r / sigma))


def gaussian_certified_radius(pA, tau, sigma):
    """Cohen 2019 certified radius: sigma(Phi^{-1}(pA) - Phi^{-1}(tau))."""
    return float(sigma * (InvPhi(pA) - InvPhi(tau)))


def trivial_discrete_channel():
    """Gaussian limit: single atom, gamma=1, p_clean=p_adv=1 (no discrete perturbation)."""
    return np.array([1.0]), np.array([1.0]), np.array([1.0])  # p_clean, p_adv, gamma


def generic_discrete_channel():
    """A non-trivial discrete channel with distinct likelihood ratios gamma_i."""
    p_clean = np.array([0.35, 0.30, 0.20, 0.15])
    gamma = np.array([0.4, 0.9, 1.7, 3.0])               # distinct ratios
    p_adv = gamma * p_clean
    p_adv = p_adv / p_adv.sum()                          # normalized adversary dist
    return p_clean, p_adv, gamma
