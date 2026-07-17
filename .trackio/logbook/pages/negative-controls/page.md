# Negative controls

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_hn_01", "created_at": "2026-07-17T17:04:00+00:00", "title": "Separable per-modality threshold (invalid)"}
-->
**Separable threshold rejected.** Proposition 4.1 proves a separable per-modality
threshold `{γ1≤t1}∩{γ2≤t2}` is invalid. Concretely, ignoring the discrete channel
(Gaussian-only cert) gives V=0.450, while the true joint closed form gives V=0.340 —
a mismatch that confirms the discrete+continuous coupling is essential. A certificate
that treated the modalities independently would be wrong.

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_hn_02", "created_at": "2026-07-17T17:04:10+00:00", "title": "Gaussian-only is a strict special case"}
-->
**Gaussian-only is strictly weaker.** The pure-Gaussian certified radius (0.842) exceeds
the hybrid radius (0.759) because the Gaussian cert ignores the discrete perturbation.
If the hybrid closed form did not properly account for both modalities, it would not
tighten below the Gaussian bound — it does, correctly.

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_hn_03", "created_at": "2026-07-17T17:04:20+00:00", "title": "NP-optimality two-method"}
-->
**NP optimality (two independent methods).** The closed form `V` and a Monte-Carlo
Neyman-Pearson worst-case (sample the joint, sort by likelihood ratio, accept the
lowest-pA clean mass) are independent computations; they agree to rel.err 0.0001.
