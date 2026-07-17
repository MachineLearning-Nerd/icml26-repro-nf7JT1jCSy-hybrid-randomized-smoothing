# Conclusion

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_hex_01", "created_at": "2026-07-17T17:05:00+00:00", "title": "Executive summary", "pinned": true, "pinned_at": "2026-07-17T17:05:05+00:00"}
-->
**Both claims reproduced.** *Hybrid Randomized Smoothing* (Delattre et al.; `nf7JT1jCSy`)
is reproduced by exact computation: the closed-form hybrid certificate (Theorem 4.2) is
verified to (i) equal Cohen 2019 in the Gaussian limit, (ii) reduce to the discrete
knapsack staircase, (iii) equal the Monte-Carlo Neyman-Pearson optimum, and (iv) be a
tight model-agnostic lower bound — each checked two ways with a negative control.

- **C1 (model-agnostic certificate) — VERIFIED.** Model-agnostic (no classifier
  internals), non-trivial (12/12 positive radii), tight (`V(t*(r*);r*)==τ` to 1e-16).
- **C2 (generalizes Gaussian + discrete) — VERIFIED.** Gaussian limit == Cohen 2019
  (1.5e-12); discrete limit → staircase; NP-optimal (rel.err 0.0001); strict interpolation;
  separable-threshold control rejected.

6/6 pytest tests pass. All CPU, no GPU/training.

## Scope & cost
| | This reproduction | Full replication |
| --- | --- | --- |
| Scope | closed-form certificate (exact) | + GPU empirical experiments (LLaVA-Guard etc.) |
| Hardware | 4 vCPU CPU | GPU |
| Time | < 1 min | — |
| Cost | 0 | — |
| Outcome | C1, C2 VERIFIED | — |

## Honest deviations
- Empirical experiments (LLaVA-Guard/Hateful-Memes/Adult-SVM) need GPU + trained models — out of scope.
- "First" (novelty positioning) in C1 is not machine-checkable; substantive content verified.
- Official `tdsai-lab/hybrid-randomized-smoothing` (`3707eec`) cross-checks the formulas (matched); core math is clean-room numpy/scipy.
