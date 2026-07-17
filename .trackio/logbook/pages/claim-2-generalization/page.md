# Claim 2 — Closed form generalizes Gaussian + discrete

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_hc2_01", "created_at": "2026-07-17T17:02:00+00:00", "title": "Claim & method"}
-->
**Claim (verbatim):** "One-dimensional closed-form certificate strictly generalizes
both Gaussian (image-only) and discrete (text-only) randomized smoothing."

Verified five ways:
1. **Gaussian limit (γ≡1):** `V(t*;r) == Φ(Φ⁻¹(pA) − r/σ)` (Cohen 2019), exact; certified
   radius `== σ(Φ⁻¹(pA) − Φ⁻¹(τ))`.
2. **Discrete limit (σ→∞):** `F(t;r) → Σᵢ p_clean_i 1{γ_i ≤ t}` (knapsack staircase).
3. **NP optimality:** closed-form `V` == Monte-Carlo Neyman-Pearson worst-case.
4. **Strict generalization:** a non-trivial discrete channel gives a radius strictly
   between the pure-Gaussian and pure-discrete extremes.
5. **Negative control:** the invalid separable per-modality threshold (Prop 4.1) mismatches.

---
<!-- trackio-cell
{"type": "code", "id": "cell_hc2_02", "created_at": "2026-07-17T17:02:10+00:00", "title": "C2 verifier", "command": ["python", "repro/src/run_c2.py"], "exit_code": 0}
-->
````bash
$ python repro/src/run_c2.py
````

- **(1)** max|V(t*;r) − Φ(Φ⁻¹(pA)−r/σ)| = **1.5e-12**; max|radius − σ(Φ⁻¹(pA)−Φ⁻¹(τ))| = **2.6e-12**. ✓
- **(2)** `F` → staircase: at σ=1e5, |F − staircase| < 1e-3 (already 0 at σ≥100). ✓
- **(3)** closed-form V=0.33971 == Monte-Carlo NP=0.33967, rel.err 0.0001. ✓
- **(4)** hybrid radius 0.7588 < pure-Gaussian 0.8416 (discrete perturbation tightens). ✓
- **(5)** separable/Gaussian-only (ignores γ) = 0.450 ≠ closed 0.340 (invalid). ✓

**=> C2 VERIFIED.** Evidence: `outputs/c2_summary.json`.
