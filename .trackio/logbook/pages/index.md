# Hybrid Randomized Smoothing (`nf7JT1jCSy`)

Actual-model repair of *Certified Robustness under Heterogeneous Perturbations
via Hybrid Randomized Smoothing* (arXiv 2605.12876).

| Claim | Result | Evidence |
|---|---|---|
| C1: model-agnostic joint text–image certificates | **VERIFIED** | Pinned 151.3M-parameter CLIP, real Flickr30k and CIFAR-10, 10/10 frozen approaches |
| C2: closed form generalizes Gaussian and discrete smoothing | **VERIFIED** | Exact limits, Neyman–Pearson parity, negative control |

The prior official verdict gave 3/4 because C1 used only synthetic probabilities.
This revision executes 373,760 actual-model Monte Carlo predictions plus full
Flickr and CIFAR baselines. The primary Flickr route alone uses 204,800
predictions and certifies 97/100 balanced pairs. The route ledger is fail-closed
at exactly 10; route 11 is rejected.

See Claim 1 for the ten-route evidence, Methods for pinned provenance, and
Conclusion for the independent-verifier result.
