# Claim 1 — Actual multimodal model certificate

---
<!-- trackio-cell
{"type":"markdown","id":"cell_actual_c1","created_at":"2026-07-19T03:30:00+00:00","title":"Exactly ten actual-model approaches"}
-->
**Claim:** model-agnostic certificates against joint text–image attacks on
multimodal models. The old `toy` verdict correctly noted that no actual model or
text–image data had been used. This repair uses pinned CLIP and real data.

| # | Frozen approach | Executed result |
|---:|---|---|
| 1 | Full Flickr30k classifier audit | 3,800 pairs; held-out AUROC .997462, balanced accuracy .9725 |
| 2 | Primary Flickr hybrid certificates | 100 balanced × 2,048; **97/100** positive |
| 3 | CIFAR cross-dataset certificate | 10,000-image baseline AUROC .967699; **74/100** positive |
| 4 | Text-rate sweep | 58/60 certified across β=.1,.25,.5 |
| 5 | Image-noise sweep | 58/60 certified across σ=.025,.05,.1 |
| 6 | Discrete-budget sweep | 18/80 positive across d=1,…,8; large-budget boundary retained |
| 7 | Uniform vs absorbing kernels | 19/20 certified under each |
| 8 | Official vs clean-room solver | 100 pA inputs; max radius error **4.25e-12** |
| 9 | Empirical joint attacks | 5 matches + 5 mismatches; **10/10 nonviolations** |
| 10 | Invalid unimodal composition | overstates joint radius in **100/100**, max .14297 |

Every zero-radius/adverse result is retained. Route numbers are exactly 1–10
once each; the code explicitly rejects route 11. The certificate consumes only
black-box class counts, not CLIP internals.

---
<!-- trackio-cell
{"type":"code","id":"cell_actual_verify","created_at":"2026-07-19T03:31:00+00:00","title":"Independent evidence verifier","command":["python","repro/src/verify_claim1_evidence.py"],"exit_code":0}
-->
```text
approaches_verified: 10
route_numbers: [1,2,3,4,5,6,7,8,9,10]
route11_rejected: true
evidence_rows_verified: 430
maximum_recomputed_radius_error: 0.0
official_kernel_max_error: 0.0
official_radius_max_error: 4.249434137904018e-12
all_checks_passed: true
```

The verifier does not import the production certificate module or runner.
