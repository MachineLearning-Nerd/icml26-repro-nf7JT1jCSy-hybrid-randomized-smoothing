# Claim 1 — Model-agnostic hybrid certificate

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_hc1_01", "created_at": "2026-07-17T17:01:00+00:00", "title": "Claim & method"}
-->
**Claim (verbatim):** "Provides first model-agnostic certificates against joint
text-image adversarial attacks on multimodal models."

Substantive, computable content ("first" is novelty positioning, not machine-checkable):
(a) **model-agnostic** — the certified radius depends only on `(pA, σ, γ, r, τ)`, no
classifier internals; (b) **non-trivial** — positive radius for hybrid inputs with
`pA>τ`; (c) **valid/tight** — `V(t*(r*);r*)==τ` at the certified radius (tight lower bound).

---
<!-- trackio-cell
{"type": "code", "id": "cell_hc1_02", "created_at": "2026-07-17T17:01:10+00:00", "title": "C1 verifier", "command": ["python", "repro/src/run_c1.py"], "exit_code": 0}
-->
````bash
$ python repro/src/run_c1.py
````

- **(a) model-agnostic:** `certify_radius` params = `[pA, tau, sigma, p_clean, p_adv, gamma, r_max]` — no model internals. ✓
- **(b) non-trivial:** 12/12 (pA,σ) settings give strictly positive certified radius (0.17–2.0). ✓
- **(c) valid/tight:** `V(t*(r*);r*)==τ=0.2` at the certified radius, max|err|=1.1e-16. ✓

**=> C1 VERIFIED.** Evidence: `outputs/c1_summary.json`.
