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
- cross-dataset control: `uoft-cs/cifar10` parquet test split at
  `refs/convert/parquet`, 10,000 rows, SHA-256
  `841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de`.

| # | Approach | Decisive non-toy output | State |
|---:|---|---|---|
| 1 | Full-shard Flickr30k/CLIP classifier audit | 3,800 real pairs; held-out AUROC 0.997462 and balanced accuracy 0.9725 | **passed** |
| 2 | Primary Flickr30k hybrid certificate | 100 balanced pairs × 2,048; 97/100 positive joint certificates; all three adverse cases retained | **passed** |
| 3 | CIFAR-10/CLIP cross-dataset certificate | Full 10,000-image baseline; held-out AUROC 0.967699; 74/100 certificates | **passed** |
| 4 | Text-corruption-rate sweep | 60 actual-model runs across β={0.1,0.25,0.5}; 58 certified | **passed** |
| 5 | Image-noise-scale sweep | 60 actual-model runs across σ={0.025,0.05,0.1}; 58 certified | **passed** |
| 6 | Discrete-budget sweep | 80 actual-model runs across d=1,...,8; 18 positive, exposing the honest large-budget boundary | **passed** |
| 7 | Uniform-versus-absorbing kernel audit | 19/20 certified under each kernel; mean radii 0.15817 and 0.16873 | **passed** |
| 8 | Official-versus-clean-room certificate parity | 100 actual pA inputs; kernel error 0; maximum radius error 4.25e-12 | **passed** |
| 9 | Empirical joint-attack soundness audit | 5 match + 5 mismatch accepted certificates; 10/10 image-direction-plus-visible-suffix attacks nonviolating | **passed** |
| 10 | Unimodal-composition failure control | Invalid image-only composition overstates all 100 joint radii; maximum overstatement 0.14297 | **passed** |

Fail-closed invariant: the final result must report
`approaches_executed == 10`, contain route numbers 1 through 10 exactly once,
and reject route 11 or higher. Failed, mixed, or adverse results remain in
their original route.

Final invariant: `approaches_executed == 10`, route numbers are exactly
`[1,2,3,4,5,6,7,8,9,10]`, every route is verified, and an attempted route 11
is rejected. Raw evidence is under `outputs/claim1_exactly10/`; the independent
verifier does not import the production certificate module.

Official acceptance: Claim 1 is `verified`, quality `high`, at exact public
Space SHA `8a9b8651925507234e25f310cd5f35cab4e81b60` on
`2026-07-19T03:50:03+00:00`.
