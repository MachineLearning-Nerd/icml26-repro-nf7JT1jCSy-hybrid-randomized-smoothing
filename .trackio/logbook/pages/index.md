# Repro - Hybrid Randomized Smoothing (nf7JT1jCSy)

Clean-room reproduction of *Certified Robustness under Heterogeneous Perturbations via
Hybrid Randomized Smoothing* (Delattre et al.; arXiv 2605.12876), OpenReview `nf7JT1jCSy`.

The hybrid closed-form certificate (Theorem 4.2) certifies joint discrete (text) +
continuous (image) perturbations: `V(t*;r)=Σᵢ p_adv_i Φ((r²/2+σ²(log t*−log γᵢ))/(σr)−r/σ)`,
`t*` solves `F(t*;r)=pA`.

## Claims
| Claim | Statement | Verdict |
| --- | --- | --- |
| **C1** | Model-agnostic certificate against joint text-image attacks | **VERIFIED** |
| **C2** | Closed form strictly generalizes Gaussian + discrete smoothing | **VERIFIED** |

## Pages
- [Claim 1 — certificate](claim-1-certificate) · [Claim 2 — generalization](claim-2-generalization)
- [Methods & environment](methods-environment) · [Negative controls](negative-controls) · [Conclusion](conclusion)

Every identity is checked two ways + a negative control, cross-checked against official
`tdsai-lab/hybrid-randomized-smoothing` (`3707eec`). All CPU, no GPU/training.
