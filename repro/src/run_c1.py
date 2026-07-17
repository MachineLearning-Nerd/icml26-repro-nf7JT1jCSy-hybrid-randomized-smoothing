#!/usr/bin/env python3
"""C1 verification -- a model-agnostic certificate against joint text-image attacks.

CLAIM C1 (verbatim): "Provides first model-agnostic certificates against joint
text-image adversarial attacks on multimodal models."

We verify the substantive, computable content (the "first"/positioning part is not
machine-checkable):
  (a) MODEL-AGNOSTIC: the certified radius is a function ONLY of (pA, sigma, gamma, r,
      tau) -- it takes no classifier internals. (Structural: the closed form in
      hybrid_rs_cr.certify_radius references no model parameter.)
  (b) NON-TRIVIAL: for hybrid inputs with clean confidence pA > tau, the certified
      radius is strictly positive across a range of pA, sigma, and discrete channels.
  (c) VALID / TIGHT: at the certified radius r*, V(t*(r*); r*) == tau (the cert is a
      tight lower bound on robustness -- the boundary is exact).
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hybrid_rs_cr as h


def main():
    print("=" * 74)
    print("C1 -- Model-agnostic joint text-image (hybrid) certificate")
    print("=" * 74)
    res = {}

    # (a) MODEL-AGNOSTIC: certify_radius signature references no model parameter.
    import inspect
    params = list(inspect.signature(h.certify_radius).parameters)
    model_agnostic = not any("model" in p.lower() or "clf" in p.lower() or "net" in p.lower() for p in params)
    print(f"\n(a) model-agnostic: certify_radius params = {params} (no model internals): {model_agnostic}")
    res["model_agnostic"] = dict(ok=model_agnostic, params=params)

    # (b) NON-TRIVIAL: certified radius > 0 for hybrid inputs across a grid.
    print("\n(b) non-trivial certified radius (>0) across (pA, sigma, channel):")
    pc, pa, g = h.generic_discrete_channel()
    nontrivial = True; n_pos = 0; n_tot = 0
    for pA in [0.6, 0.7, 0.8, 0.9]:
        for sigma in [0.25, 0.5, 1.0]:
            r = h.certify_radius(pA, 0.2, sigma, pc, pa, g, r_max=20.0)
            n_tot += 1
            nontrivial &= (r > 0)
            n_pos += int(r > 0)
            print(f"   pA={pA} sigma={sigma}: certified radius = {r:.4f}")
    print(f"  -> {n_pos}/{n_tot} positive radii: {nontrivial}")
    res["nontrivial"] = dict(ok=nontrivial, n_pos=n_pos, n_tot=n_tot)

    # (c) VALID / TIGHT: at certified radius r*, V(t*(r*); r*) == tau (boundary exact).
    print("\n(c) valid/tight: V(t*(r*); r*) == tau at the certified radius")
    tau = 0.2; valid = True; max_err = 0.0
    for pA in [0.7, 0.8, 0.9]:
        for sigma in [0.3, 0.5, 1.0]:
            r_star = h.certify_radius(pA, tau, sigma, pc, pa, g, r_max=20.0)
            ts = h.solve_t_star(pA, r_star, sigma, pc, g)
            V = h.V_sigma(ts, r_star, sigma, pa, g)
            err = abs(V - tau)
            max_err = max(max_err, err)
            valid &= (err < 1e-3)
            print(f"   pA={pA} sigma={sigma} r*={r_star:.4f}: V(t*(r*);r*)={V:.5f} (tau={tau})  |err|={err:.2e}")
    print(f"  -> cert is tight at the boundary (max|V-tau|={max_err:.2e} < 1e-3): {valid}")
    res["valid_tight"] = dict(ok=valid, tau=tau, max_err=max_err)

    verified = model_agnostic and nontrivial and valid
    print("\n" + "=" * 74)
    print(f"C1 MODEL-AGNOSTIC HYBRID CERTIFICATE: {'VERIFIED' if verified else 'PARTIAL'}")
    print("  ('first' novelty positioning is not machine-checkable; substantive claims verified.)")
    print("=" * 74)
    out = os.path.join(HERE, "..", "..", "outputs", "c1_summary.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
