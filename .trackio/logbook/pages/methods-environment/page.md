# Methods & environment

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_hm_01", "created_at": "2026-07-17T17:03:00+00:00", "title": "Closed form (Theorem 4.2)"}
-->
**Theorem 4.2 (closed form).** Hybrid input: discrete `z1` (likelihood ratio
`γ_i = p1(z1_i|x_adv)/p1(z1_i|x)`) + continuous `z2` with Gaussian noise `N(0,σ²I)`.
Adversary budget: discrete `γ` + continuous radius `r=‖x2_adv−x2‖₂`. Clean smoothed
class prob `pA`. Then:
- `F(t;r)=Σ_i p_clean_i Φ((r²/2+σ²(log t−log γ_i))/(σr))` (strictly ↑ in t).
- unique `t*(r)` with `F(t*;r)=pA`.
- worst-case `V(t*;r)=Σ_i p_adv_i Φ((r²/2+σ²(log t*−log γ_i))/(σr)−r/σ)`.
- certified radius = largest `r` with `V(t*(r);r)≥τ`.

Clean-room numpy/scipy (`repro/src/hybrid_rs_cr.py`), mirroring official
`src/hybrid_rs/utils_hybrid.py` (`F_sigma`/`V_sigma`/`solve_t_star`) — formulas match exactly.

---
<!-- trackio-cell
{"type": "code", "id": "cell_hm_02", "created_at": "2026-07-17T17:03:10+00:00", "title": "Tests (6)", "command": ["python", "-m", "pytest", "repro/tests/test_hybrid_rs.py", "-q"], "exit_code": 0}
-->
````bash
$ python -m pytest repro/tests/test_hybrid_rs.py -q
6 passed
````

**Environment.** Python 3.12, numpy/scipy/sympy, pytest. CPU only (4 vCPU).

**Scope.** The closed-form *certificate* is verified exactly. The paper's empirical
experiments (LLaVA-Guard, Hateful Memes, Adult-SVM) need GPU + trained models — out of scope.
