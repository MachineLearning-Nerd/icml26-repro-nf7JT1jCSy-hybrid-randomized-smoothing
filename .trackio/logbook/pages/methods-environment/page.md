# Methods, provenance, and environment

---
<!-- trackio-cell
{"type":"markdown","id":"cell_methods_actual","created_at":"2026-07-19T03:32:00+00:00","title":"Pinned actual-model protocol"}
-->
**Pinned inputs.** Paper PDF SHA `a44a1d0…9138e`; official code
`3707eec87a65501692f57682e4853583685669f9`; CLIP
`openai/clip-vit-base-patch32@3d74acf9…` (151,277,313 parameters); Flickr30k
`2b239bef…`, fixed 3,800-row shard SHA `d3739eb8…51879`; CIFAR-10 fixed
10,000-row test parquet SHA `841389e6…84de`.

The runner refuses a data-hash mismatch. Flickr calibration uses rows 0–2799;
rows 2800–3799 are held out. The primary set contains 50 correctly classified
matches and 50 deterministic mismatches, each with 2,048 joint text/image
Monte Carlo samples. One-sided 99% Clopper–Pearson lower bounds feed Theorem
4.2 at τ=.01, β=.25, σ=.05, d=1. The CIFAR route uses a disjoint full test set
and 1,024 samples per certificate.

The independent verifier recomputes bounds, grouped kernels, log-domain hybrid
radii, all route aggregates, official-code parity, attack constraints, and
SHA-256 hashes from persisted CSV/NPZ/JSON evidence. Ten pytest tests pass.

Recorded environment: Python 3.12.13, NumPy 2.5.1, NVIDIA GTX 1050. A fresh
full run takes about 90 minutes. CLIP/Flickr is an independent actual-model test
of the model-agnostic claim; the paper's specific LLaVA-Guard/Hateful-Memes
benchmark is not claimed as rerun. “First” is novelty positioning, not tested.
