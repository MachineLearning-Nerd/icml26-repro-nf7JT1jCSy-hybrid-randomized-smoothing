# STATUS — Hybrid Randomized Smoothing (`nf7JT1jCSy`)

**State:** official 3/4 at the old Space SHA; Claim-1 actual-model repair
completed locally with exactly 10/10 approaches and awaiting exact-SHA
publication/re-judging.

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
