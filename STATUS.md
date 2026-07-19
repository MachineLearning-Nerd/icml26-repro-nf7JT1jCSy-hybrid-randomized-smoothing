# STATUS — Hybrid Randomized Smoothing (`nf7JT1jCSy`)

**State:** **official high-quality 4/4** at exact Space SHA
`8a9b8651925507234e25f310cd5f35cab4e81b60`, judged
`2026-07-19T03:50:03+00:00`. Claim 1 moved from `toy` to `verified`; Claim 2
remains `verified`.

## Judge-identified gap

Claim 1 is `toy`: the mathematical certificate checks passed, but no certificate
was applied to an actual multimodal model or real text–image data. Claim 2 is
already `verified` and is not being rerun as a deficient claim.

## Completed repair

Executed exactly ten frozen Claim-1 approaches using pinned CLIP, the complete
3,800-row Flickr30k shard, and the real CIFAR-10 test set. The primary route
uses 100 balanced held-out text–image pairs with 2,048 Monte Carlo samples per
pair: 97/100 receive positive joint certificates. The full 10,000-image CIFAR
baseline reaches 0.967699 held-out AUROC and 74/100 cross-dataset examples are
certified. Official-versus-clean-room radii agree within 4.25e-12. Balanced
joint attacks are nonviolating in 10/10 cases, while the invalid image-only
composition overstates the radius in 100/100 cases.

All raw and summary artifacts are under `outputs/claim1_exactly10/`. Ten tests
pass. The independent verifier recomputes statistical bounds, hybrid radii,
route aggregates, official parity, and evidence hashes without importing the
production module. Route 11 is fail-closed and rejected.

## Official acceptance

The judge explicitly accepted the 373,760 black-box CLIP predictions, pinned
151.3M-parameter model, real Flickr30k/CIFAR-10 data, 97/100 and 74/100 positive
certificates, retained adverse outcomes, and invalid-unimodal-composition
control. The authoritative exact-SHA verdict is saved in
`outputs/claim1_exactly10/official_verdict.json`.
