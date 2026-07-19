# Claim 1 repair ledger — exactly 10 approaches

Target claim: the paper provides model-agnostic certificates against joint
text–image adversarial attacks on multimodal models. The official verdict is
`toy` because the first reproduction checked only synthetic certificate
parameters and never applied the certificate to an actual multimodal model or
text–image data.

The route list is frozen at exactly ten. Seeds, examples, confidence levels,
budgets, and supporting diagnostics within one row are subchecks—not additional
approaches.

Pinned primary sources:

- paper: arXiv `2605.12876v1`, SHA-256
  `a44a1d0dfa3b8684b3b004854933c94c37b0bb7dcdef8747156979e545d9138e`;
- official code: `tdsai-lab/hybrid-randomized-smoothing` at
  `3707eec87a65501692f57682e4853583685669f9`;
- multimodal model: `openai/clip-vit-base-patch32` at
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`;
- text–image data: `nlphuji/flickr30k` at
  `2b239befc81b6e3f035ce6bd52f5f4d60f5625f7`, fixed 3,800-row parquet shard
  SHA-256 `d3739eb8f763b43ea4150161b7282580fb5b2c4bcd08b7331a5f63111cc51879`.

| # | Approach | Decisive non-toy output | State |
|---:|---|---|---|
| 1 | Full-shard Flickr30k/CLIP classifier audit | 3,800 genuine caption–image pairs plus deterministic mismatches; held-out accuracy/AUROC | planned |
| 2 | Primary Flickr30k hybrid certificate | 100 balanced held-out pairs, 2,048 Monte Carlo samples each, joint text/image smoothing | planned |
| 3 | CIFAR-10/CLIP cross-dataset certificate | Real 10,000-image test set baseline plus 100-example hybrid certificate | planned |
| 4 | Text-corruption-rate sweep | Actual Flickr/CLIP predictions at β∈{0.1,0.25,0.5} | planned |
| 5 | Image-noise-scale sweep | Actual Flickr/CLIP predictions at σ∈{0.025,0.05,0.1} | planned |
| 6 | Discrete-budget sweep | Actual Flickr/CLIP certification for d=1,...,8 | planned |
| 7 | Uniform-versus-absorbing kernel audit | Both paper kernels on identical actual model/data probabilities | planned |
| 8 | Official-versus-clean-room certificate parity | Pinned official and independent solvers agree on every actual-model pA input | planned |
| 9 | Empirical joint-attack soundness audit | Image-direction plus suffix attacks fail to violate accepted certificates; boundary/adverse outcomes retained | planned |
| 10 | Unimodal-composition failure control | Actual CLIP cases compare joint NP certificate with invalid independently composed modality bounds | planned |

Fail-closed invariant: the final result must report
`approaches_executed == 10`, contain route numbers 1 through 10 exactly once,
and reject route 11 or higher. Failed, mixed, or adverse results remain in
their original route.
