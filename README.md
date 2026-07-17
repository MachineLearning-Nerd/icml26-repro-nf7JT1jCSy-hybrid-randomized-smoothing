# Repro — Hybrid Randomized Smoothing (nf7JT1jCSy)

Clean-room reproduction of *Certified Robustness under Heterogeneous Perturbations via
Hybrid Randomized Smoothing* (Delattre, Wu, Caillon, Lim, Cao; arXiv
[2605.12876](https://arxiv.org/abs/2605.12876)), for the
[ICML 2026 Agent Reproduction Challenge](https://huggingface.co/spaces/ICML-2026-agent-repro/challenge).
OpenReview `nf7JT1jCSy`.

The hybrid closed-form certificate (Theorem 4.2) certifies joint discrete (text) +
continuous (image) perturbations. Its worst-case value is
`V(t*;r)=Σᵢ p_adv_i Φ((r²/2+σ²(log t*−log γᵢ))/(σr) − r/σ)`, where `t*` solves
`F(t*;r)=pA`.

## Results (all CPU, exact / machine-precision)

| Claim | Verdict | Headline evidence |
|---|---|---|
| **C1** model-agnostic joint text-image certificate | **VERIFIED** | model-agnostic (cert is a function of `pA,σ,γ,r,τ` only); non-trivial (12/12 positive radii); **tight** (`V(t*(r*);r*)==τ` to 1e-16). |
| **C2** closed form strictly generalizes Gaussian + discrete | **VERIFIED** | **Gaussian limit == Cohen 2019** `Φ(Φ⁻¹(pA)−r/σ)` (1.5e-12); discrete limit → knapsack staircase; **NP-optimal** (closed form == Monte-Carlo NP, rel.err 0.0001); strict interpolation; separable-threshold negative control rejected. |

6/6 pytest tests pass.

## Reproduce
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install numpy scipy sympy pytest
python repro/src/run_c1.py   # model-agnostic + non-trivial + tight
python repro/src/run_c2.py   # Gaussian==Cohen + discrete + NP + interpolation + control
python -m pytest repro/tests/
```

## Verification method (two independent paths + negative controls)
- **Gaussian limit:** closed form `V_sigma(γ≡1)` vs Cohen 2019 `Φ(Φ⁻¹(pA)−r/σ)` — exact.
- **Discrete limit:** `F_sigma` as σ→∞ vs the knapsack staircase CDF.
- **NP optimality:** closed form `V` vs Monte-Carlo Neyman-Pearson worst-case (sample joint, sort by likelihood ratio, accept lowest-pA clean mass).
- **Tightness:** `V(t*(r*);r*)==τ` at the certified radius.
- **Negative control:** the invalid separable per-modality threshold (Prop 4.1) mismatches the NP cert.

## Scope & honest disclosures
- The closed-form *certificate* is verified exactly; the paper's empirical experiments
  (LLaVA-Guard, Hateful Memes, Adult-SVM) need GPU + trained models and are **out of scope**.
- "First" (novelty positioning) in C1 is not machine-checkable; the substantive
  (model-agnostic, non-trivial, tight, hybrid) content is verified.
- Official code `tdsai-lab/hybrid-randomized-smoothing` (`3707eec`) cross-checks the
  `F_sigma`/`V_sigma`/`solve_t_star` formulas (matched exactly); core math is clean-room numpy/scipy.

Logbook: https://huggingface.co/spaces/DineshAI/nf7JT1jCSy
