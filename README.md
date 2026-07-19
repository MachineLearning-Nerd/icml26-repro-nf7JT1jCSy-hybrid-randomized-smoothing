# Repro — Hybrid Randomized Smoothing (`nf7JT1jCSy`)

Clean-room reproduction of *Certified Robustness under Heterogeneous
Perturbations via Hybrid Randomized Smoothing* (Delattre et al.; arXiv
[2605.12876](https://arxiv.org/abs/2605.12876)) for the ICML 2026 Agent
Reproduction Challenge.

**Official result:** high-quality **4/4**, both claims `verified`, at immutable
Space SHA `8a9b8651925507234e25f310cd5f35cab4e81b60` (judged 2026-07-19).

## Results

| Claim | Verdict | Decisive evidence |
|---|---|---|
| **C1** model-agnostic joint text–image certificate | **VERIFIED on an actual model** | Pinned 151.3M-parameter CLIP on all 3,800 Flickr30k shard pairs; 97/100 balanced primary pairs receive positive hybrid certificates from 204,800 black-box predictions. |
| **C2** closed form strictly generalizes Gaussian + discrete | **VERIFIED** | Gaussian limit error 1.5e-12; discrete staircase limit; Monte Carlo Neyman–Pearson relative error 0.0001; invalid separable control rejected. |

The old official 3/4 verdict classified C1 as `toy` because it used only
synthetic certificate probabilities. The repair directly closes that gap with
exactly ten frozen actual-model approaches—never an eleventh:

- full Flickr30k held-out AUROC **0.997462**, balanced accuracy **0.9725**;
- primary Flickr hybrid certificates: **97/100**, 2,048 samples each;
- full 10,000-image CIFAR-10 cross-dataset baseline AUROC **0.967699**, with
  **74/100** positive certificates;
- 60-case β sweep, 60-case σ sweep, and 80-case `d=1,…,8` budget sweep;
- uniform and absorbing paper kernels certify **19/20** identical examples;
- pinned official code and clean-room radii agree within **4.25e-12** on all
  100 actual-model probabilities;
- 10 balanced joint image-direction plus visible-suffix attacks yield **10/10**
  nonviolations inside accepted certificates;
- the invalid image-only composition overstates the joint radius in **100/100**
  cases, by as much as **0.14297**.

All adverse outcomes are retained: three primary Flickr pairs and 26 CIFAR
pairs have zero radius, and the budget sweep exposes loss of positive radius at
larger `d`. A fail-closed invariant requires route numbers 1–10 exactly once
and explicitly rejects route 11.

## Reproduce and independently verify

```bash
uv sync
PYTHONPATH=repro/src python repro/src/run_claim1_exactly10.py \
  --flickr-parquet /path/to/flickr30k-test-0000.parquet \
  --cifar-parquet /path/to/cifar10-test-0000.parquet
python repro/src/verify_claim1_evidence.py
python -m pytest -q
```

The runner verifies both parquet SHA-256 hashes before loading the pinned data.
The independent verifier deliberately does not import `actual_multimodal` or
the runner; it recomputes all Clopper–Pearson bounds, hybrid radii, aggregates,
official-code parity, attack constraints, and artifact hashes. Ten tests pass.
A fresh full execution takes about 90 minutes on the recorded GTX 1050.

## Pinned provenance and scope

- paper PDF SHA-256: `a44a1d0dfa3b8684b3b004854933c94c37b0bb7dcdef8747156979e545d9138e`;
- official code: `tdsai-lab/hybrid-randomized-smoothing@3707eec87a65501692f57682e4853583685669f9`;
- model: `openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`;
- Flickr30k: `nlphuji/flickr30k@2b239befc81b6e3f035ce6bd52f5f4d60f5625f7`,
  fixed 3,800-row shard SHA-256 `d3739eb8f763b43ea4150161b7282580fb5b2c4bcd08b7331a5f63111cc51879`;
- CIFAR-10: fixed 10,000-row test parquet SHA-256
  `841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de`.

The paper's particular LLaVA-Guard/Hateful-Memes benchmark is not claimed as
rerun; CLIP/Flickr30k is an independent real multimodal model/data test of the
model-agnostic claim, with CIFAR prompt pairs as a cross-dataset control. The
novelty word “first” is not machine-checkable.

Logbook: https://huggingface.co/spaces/DineshAI/nf7JT1jCSy
