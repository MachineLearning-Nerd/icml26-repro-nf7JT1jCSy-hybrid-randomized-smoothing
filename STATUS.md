# STATUS — Hybrid Randomized Smoothing (`nf7JT1jCSy`)

**State:** official 3/4; Claim-1 actual-model repair frozen at exactly 10
approaches.

## Judge-identified gap

Claim 1 is `toy`: the mathematical certificate checks passed, but no certificate
was applied to an actual multimodal model or real text–image data. Claim 2 is
already `verified` and is not being rerun as a deficient claim.

## Current repair

Execute exactly ten frozen Claim-1 approaches using pinned CLIP, the complete
3,800-row Flickr30k shard, and the real CIFAR-10 test set. The primary route
uses 100 balanced held-out text–image pairs with 2,048 Monte Carlo samples per
pair. Parameter sweeps, official-code parity, joint attacks, and composition
controls remain within routes 4–10. Do not add route 11.
